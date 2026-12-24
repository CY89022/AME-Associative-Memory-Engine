"""MVP-B orchestration. Remote requests never hold database transactions open."""

import json
import time
from dataclasses import asdict, dataclass
from uuid import uuid4

import numpy as np

from ame.algorithms import bm25, fuse, ranked, tokenize
from ame.associative_math import (
    address_candidates,
    calibrate_seeds,
    propagate,
    rank_associative,
    rank_graph_budget,
)
from ame.cues import decompose_query, model_cues
from ame.domain import ProviderError, ServiceError
from ame.graph import load_local_graph
from ame.retrieval import JOIN, pack, visible_sql
from ame.storage import dumps

VERSION = "mvp-b-v1"


@dataclass
class CandidateSet:
    fact_ids: list
    dense: dict
    lexical: dict
    base_scores: dict
    embeddings: dict
    union_count: int


def load_visible(repo, request):
    condition, params = visible_sql(request, proof_checks=False)
    rows = repo.rows(
        f"""SELECT f.*,n.canonical_text,n.status,n.version,s.project_id,s.source_app,
                         s.sent_at FROM {JOIN} WHERE {condition}""",
        **params,
    )
    proofs = {
        x["fact_id"]: x
        for x in repo.rows("""SELECT e.fact_id,
      min(e.start_pos) FILTER(WHERE e.role='SUPPORT') AS source_position,
      bool_and(s.deleted_at IS NULL AND s.text IS NOT NULL) AS valid,
      bool_or(e.role='SUPPORT') AS supported FROM evidence e
      JOIN source_message s ON s.id=e.source_id GROUP BY e.fact_id""")
    }
    events = {x["id"]: x for x in repo.rows("SELECT id,happened_from,happened_to FROM event")}
    facts = {}
    for row in rows:
        proof, event = proofs.get(row["id"]), events.get(row["event_id"])
        if proof and proof["valid"] and proof["supported"] and event:
            facts[row["id"]] = {**row, **event, "id": row["id"], "source_position": proof["source_position"]}
    entities = (
        repo.rows(
            """SELECT DISTINCT e.id,e.name,e.aliases FROM entity e
      JOIN fact_entity_mention m ON m.entity_id=e.id WHERE m.fact_id=ANY(CAST(:ids AS uuid[]))
      AND m.resolution='RESOLVED' AND NOT e.unresolved AND e.external_id IS NULL ORDER BY e.id""",
            ids=list(facts),
        )
        if facts
        else []
    )
    return facts, entities


def retrieve_candidates(repo, facts, cues, vectors, model_id):
    dense, lexical, per_ids, base = {}, {}, {}, {}
    r = repo
    if facts:
        binding = r.one("SELECT model_id FROM model_binding")
        if not binding or binding["model_id"] != model_id:
            raise ServiceError("embedding_model_mismatch", 409)
    r.execute("SET LOCAL hnsw.ef_search=100")
    r.execute("SET LOCAL hnsw.iterative_scan='strict_order'")
    corpus = {i: f["tokens"] for i, f in facts.items()}
    for cue in cues:
        args = {"ids": list(facts), "vec": dumps(vectors[cue.text]), "model": model_id}
        found = (
            r.rows(
                """SELECT id,1-(vector <=> CAST(:vec AS vector)) AS score FROM embedding
           WHERE id=ANY(CAST(:ids AS uuid[])) AND model_id=:model
           ORDER BY vector <=> CAST(:vec AS vector) LIMIT 50""",
                **args,
            )
            if facts
            else []
        )
        if len(found) < min(50, len(facts)):
            found = r.rows(
                """WITH visible AS MATERIALIZED(SELECT id,vector FROM embedding
               WHERE id=ANY(CAST(:ids AS uuid[])) AND model_id=:model)
               SELECT id,1-(vector <=> CAST(:vec AS vector)) AS score FROM visible
               ORDER BY vector <=> CAST(:vec AS vector),id LIMIT 50""",
                **args,
            )
        dense[cue.id] = {x["id"]: x["score"] for x in found}
        lexical[cue.id] = bm25(tokenize(cue.text), corpus)
        ids, scores = fuse(ranked(dense[cue.id]), ranked(lexical[cue.id]))
        per_ids[cue.id] = ids
        for i, value in scores.items():
            base[i] = base.get(i, 0.0) + cue.weight * value / sum(c.weight for c in cues)
    union_count = len(base)
    retained = dict.fromkeys(per_ids["full"][:100])
    for cue in cues[1:]:
        retained.update(dict.fromkeys(per_ids[cue.id][:20]))
    ordered = sorted(base, key=lambda i: (-base[i], str(i)))
    for i in ordered:
        if len(retained) >= 300:
            break
        retained[i] = None
    ids = sorted(retained, key=lambda i: (-base[i], str(i)))
    rows = (
        r.rows(
            "SELECT id,vector::text AS vector FROM embedding WHERE id=ANY(CAST(:ids AS uuid[])) AND model_id=:model",
            ids=ids,
            model=model_id,
        )
        if ids
        else []
    )
    embeddings = {x["id"]: json.loads(x["vector"]) for x in rows}
    if set(ids) != set(embeddings):
        raise ServiceError("candidate_embedding_missing", 409)
    return CandidateSet(ids, dense, lexical, base, embeddings, union_count)


def retrieve_associative(
    db, identity, provider, request, variant=None, *, hopfield_steps=3, ranking_policy="rrf"
):
    if ranking_policy not in ("rrf", "graph_budget"):
        raise ValueError("unknown ranking policy")
    start = time.perf_counter()
    timings = {
        "cue": 0.0,
        "cue_llm": 0.0,
        "embedding": 0.0,
        "candidates": 0.0,
        "hopfield": 0.0,
        "graph": 0.0,
        "propagation": 0.0,
        "ranking_evidence": 0.0,
    }
    degraded, vectors, remote_cues = [], {}, None
    if request.cue_mode == "llm" and db.settings.multi_cue_enabled:
        before = time.perf_counter()
        try:
            remote_cues = model_cues(request.query, provider.chat("cues-v1.txt", {"query": request.query}))
        except (ProviderError, ValueError, KeyError, TypeError):
            degraded.append("cue_llm_fallback")
        timings["cue_llm"] += (time.perf_counter() - before) * 1000
    variant = variant or ("I" if request.mode == "associative_hopfield" else "H")
    want_hopfield = variant in ("G", "I", "J") and db.settings.hopfield_enabled
    want_graph = variant in ("F", "H", "I", "J") and db.settings.graph_enabled
    if variant in ("G", "I", "J") and not want_hopfield:
        degraded.append("hopfield_disabled")
    if variant in ("F", "H", "I", "J") and not want_graph:
        degraded.append("graph_disabled")
    if not db.settings.multi_cue_enabled:
        degraded.append("multi_cue_disabled")
    retries, snapshots = 0, 0
    while retries < 3 and snapshots < 6:
        snapshots += 1
        missing = []
        with db.transaction(identity, repeatable=True) as repo:
            repo.execute("SET LOCAL plan_cache_mode='force_custom_plan'")
            epoch = repo.one("SELECT epoch FROM user_scope")
            before = time.perf_counter()
            facts, entities = load_visible(repo, request)
            cues = remote_cues or decompose_query(
                request.query,
                entities,
                {i: f["tokens"] for i, f in facts.items()},
                db.settings.multi_cue_enabled,
            )
            timings["cue"] += (time.perf_counter() - before) * 1000
            missing = [c.text for c in cues if c.text not in vectors]
            if not missing:
                before = time.perf_counter()
                candidates = retrieve_candidates(repo, facts, cues, vectors, db.settings.embedding_id)
                timings["candidates"] += (time.perf_counter() - before) * 1000
                ids = candidates.fact_ids
                hops, hp_scores = {}, {}
                before = time.perf_counter()
                if want_hopfield and ids:
                    try:
                        matrix = np.array([candidates.embeddings[i] for i in ids], dtype=np.float64)
                        for cue in cues:
                            result = address_candidates(
                                ids, matrix, vectors[cue.text], max_steps=hopfield_steps
                            )
                            hops[cue.id] = {
                                k: v for k, v in asdict(result).items() if k not in {"weights", "fact_ids"}
                            }
                            hp_scores[cue.id] = dict(zip(ids, map(float, result.weights), strict=True))
                    except ValueError:
                        hp_scores = {}
                        degraded.append("hopfield_numeric_fallback")
                seeds, _ = calibrate_seeds(ids, cues, candidates.dense, candidates.lexical, hp_scores or None)
                timings["hopfield"] += (time.perf_counter() - before) * 1000
                if not seeds:
                    degraded.append("no_valid_seeds")
                before = time.perf_counter()
                graph = (
                    load_local_graph(repo, facts, ids, seeds, depth=1 if variant == "F" else 3)
                    if want_graph and seeds
                    else None
                )
                timings["graph"] += (time.perf_counter() - before) * 1000
                energies, paths, summaries = {}, {}, []
                selected, scores = ids, candidates.base_scores
                before = time.perf_counter()
                if graph:
                    try:
                        propagated = propagate(
                            graph.fact_ids,
                            graph.edges,
                            seeds,
                            rounds=1 if variant == "F" else 3,
                            with_paths=True,
                        )
                        values = (
                            propagated.nonlinear_activation
                            if variant == "J"
                            else propagated.propagated_energy
                        )
                        energies = dict(zip(graph.fact_ids, map(float, values), strict=True))
                        paths, summaries = propagated.representative_paths, propagated.round_summaries
                    except ValueError:
                        degraded.append("propagation_numeric_fallback")
                timings["propagation"] += (time.perf_counter() - before) * 1000
                before = time.perf_counter()
                if energies:
                    selected, scores = rank_associative(ids, energies)
                    if ranking_policy == "graph_budget":
                        selected = rank_graph_budget(ids, energies, request.limit)
                elif variant == "G" and hp_scores:
                    h = {i: max(c.weight * hp_scores[c.id][i] for c in cues) for i in ids}
                    selected, scores = rank_associative(ids, h)
                evidence = []
                for i in selected[: request.limit]:
                    item = pack(
                        repo,
                        facts[i],
                        candidates.dense.get("full", {}).get(i),
                        candidates.lexical.get("full", {}).get(i),
                        candidates.base_scores.get(i),
                    )
                    item.update(association_score=energies.get(i), association_paths=paths.get(i, []))
                    if i not in candidates.base_scores:
                        item["retrieval_reason"] = "GRAPH_ASSOCIATION"
                    evidence.append(item)
                timings["ranking_evidence"] += (time.perf_counter() - before) * 1000
                diagnostics = {
                    "cues": [asdict(c) for c in cues],
                    "candidate_count": len(ids),
                    "candidate_union_count": candidates.union_count,
                    "seed_count": len(seeds),
                    "graph_nodes": len(graph.fact_ids) if graph else len(ids),
                    "graph_edges": len(graph.edges) if graph else 0,
                    "hopfield": hops,
                    "rounds": summaries,
                    "truncated_reasons": graph.truncated_reasons if graph else [],
                    "candidate_ids": ids,
                    "reachable_ids": reachable_facts(graph, seeds) if graph else list(seeds),
                    "seed_ids": list(seeds),
                }
        if missing:
            before = time.perf_counter()
            embedded = provider.embed(missing)
            if len(embedded) != len(missing):
                raise ProviderError("embedding_invalid_shape")
            vectors.update(zip(missing, embedded, strict=True))
            timings["embedding"] += (time.perf_counter() - before) * 1000
            continue
        with db.transaction(identity) as repo:
            current = repo.one("SELECT epoch FROM user_scope")
        if current == epoch:
            timings["total"] = (time.perf_counter() - start) * 1000
            timings["local_retrieval"] = timings["total"] - timings["embedding"] - timings["cue_llm"]
            response = {
                "trace_id": uuid4(),
                "algorithm_version": VERSION,
                "ranking_policy": ranking_policy,
                "hopfield_max_steps": hopfield_steps,
                "requested_mode": request.mode,
                "retrieval_mode": (
                    "associative_hopfield"
                    if graph and energies and hp_scores
                    else "associative"
                    if graph and energies
                    else "multi_cue_hopfield"
                    if hp_scores
                    else "multi_cue"
                ),
                "provider_mode": provider.settings.provider,
                "degraded_reason": sorted(set(degraded)) or None,
                "graph_truncated": bool(diagnostics["truncated_reasons"]),
                "evidence": evidence,
                "timings_ms": timings,
            }
            if request.explain:
                response["explanation"] = diagnostics
            return response
        retries += 1
    raise ServiceError("concurrent_memory_changes_retry", 409)


def reachable_facts(graph, seeds):
    reached = set(seeds)
    for _ in range(3):
        previous = set(reached)
        reached.update(e.dst_fact_id for e in graph.edges if e.src_fact_id in previous)
    return sorted(reached, key=str)
