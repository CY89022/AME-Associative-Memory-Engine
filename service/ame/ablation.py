"""Isolated evaluation controls sharing candidates, cue vectors and graph budgets."""

import hashlib
import time
from dataclasses import asdict

import numpy as np

from ame.associative import load_visible, reachable_facts, retrieve_candidates
from ame.associative_math import (
    address_candidates,
    calibrate_seeds,
    propagate,
    rank_associative,
    rank_graph_budget,
)
from ame.cues import decompose_query
from ame.domain import ServiceError
from ame.graph import load_local_graph
from ame.storage import dumps


def digest(value):
    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(x) for k, x in v.items()}
        if isinstance(v, (tuple, list)):
            return [plain(x) for x in v]
        return v

    return hashlib.sha256(dumps(plain(value)).encode()).hexdigest()


def direct_join_scores(base_ids, seeds, edges):
    """One join, no propagation recurrence. Ordinal scores only implement ordering."""
    sr, br = {i: r for r, i in enumerate(seeds)}, {i: r for r, i in enumerate(base_ids)}
    ordered = sorted(
        (e for e in edges if e.src_fact_id in sr),
        key=lambda e: (
            sr[e.src_fact_id],
            -e.raw_weight,
            br.get(e.dst_fact_id, float("inf")),
            str(e.dst_fact_id),
        ),
    )
    ids = list(dict.fromkeys(e.dst_fact_id for e in ordered))
    return {i: float(len(ids) - r) for r, i in enumerate(ids)}


def compute_controls(repo, facts, candidates, cues, vectors, limit=20):
    ids = candidates.fact_ids
    shared = digest(
        {
            "ids": ids,
            "cues": [asdict(c) for c in cues],
            "vectors": vectors,
            "embeddings": candidates.embeddings,
            "dense": candidates.dense,
            "lexical": candidates.lexical,
        }
    )
    matrix = np.asarray([candidates.embeddings[i] for i in ids], dtype=np.float64)
    hp, seeds, diagnostics = {}, {}, {}
    seeds["base"], _ = calibrate_seeds(ids, cues, candidates.dense, candidates.lexical)
    for steps in (0, 3):
        results = {c.id: address_candidates(ids, matrix, vectors[c.text], max_steps=steps) for c in cues}
        hp[steps] = {c.id: dict(zip(ids, results[c.id].weights, strict=True)) for c in cues}
        seeds[steps], _ = calibrate_seeds(ids, cues, candidates.dense, candidates.lexical, hp[steps])
        diagnostics[steps] = {
            c: {k: v for k, v in asdict(r).items() if k not in ("fact_ids", "weights")}
            for c, r in results.items()
        }
    # Fixed graph only: deterministic seed union (up to 60), same 500/5000/fanout caps.
    br = {i: r for r, i in enumerate(ids)}
    union = sorted(set(seeds[0]) | set(seeds[3]), key=lambda i: (br[i], str(i)))
    graphs = {
        "one": load_local_graph(repo, facts, ids, seeds["base"], depth=1),
        "base": load_local_graph(repo, facts, ids, seeds["base"]),
        0: load_local_graph(repo, facts, ids, seeds[0]),
        3: load_local_graph(repo, facts, ids, seeds[3]),
        "fixed": load_local_graph(repo, facts, ids, union),
    }
    propagated = {}
    for key, seed_key, rounds in (
        ("one", "base", 1),
        ("base", "base", 3),
        (0, 0, 3),
        (3, 3, 3),
        ("fixed0", 0, 3),
        ("fixed3", 3, 3),
    ):
        graph = graphs["fixed" if isinstance(key, str) and key.startswith("fixed") else key]
        propagated[key] = propagate(
            graph.fact_ids, graph.edges, seeds[seed_key], rounds=rounds, with_paths=False
        )
    h_scores = {i: max(c.weight * hp[3][c.id][i] for c in cues) for i in ids}
    definitions = {
        "E": (None, "base", None, "base"),
        "F": ("one", "base", "linear", "rrf"),
        "G": (None, 3, "hopfield", "rrf"),
        "H": ("base", "base", "linear", "rrf"),
        "I": (3, 3, "linear", "rrf"),
        "J": (3, 3, "nonlinear", "rrf"),
        "JOIN": ("one", "base", "direct", "graph_budget"),
        "ONE": ("one", "base", "linear", "graph_budget"),
        "SPREAD": ("base", "base", "linear", "graph_budget"),
        "HP0": (0, 0, "linear", "graph_budget"),
        "HP3": (3, 3, "linear", "graph_budget"),
        "FIXED0": ("fixed0", 0, "linear", "graph_budget"),
        "FIXED3": ("fixed3", 3, "linear", "graph_budget"),
    }
    output = {}
    for name, (graph_key, seed_key, feature, policy) in definitions.items():
        graph = (
            graphs["fixed" if isinstance(graph_key, str) and graph_key.startswith("fixed") else graph_key]
            if graph_key is not None
            else None
        )
        energy = {}
        if feature == "direct":
            energy = direct_join_scores(ids, seeds[seed_key], graph.edges)
        elif graph:
            result = propagated[graph_key]
            values = result.nonlinear_activation if feature == "nonlinear" else result.propagated_energy
            energy = dict(zip(graph.fact_ids, map(float, values), strict=True))
        elif feature == "hopfield":
            energy = h_scores
        selected = (
            (
                rank_graph_budget(ids, energy, limit)
                if policy == "graph_budget"
                else rank_associative(ids, energy)[0][:limit]
            )
            if energy
            else ids[:limit]
        )
        output[name] = {
            "selected_ids": selected,
            "candidate_ids": ids,
            "reachable_ids": reachable_facts(graph, seeds[seed_key]) if graph else list(seeds[seed_key]),
            "candidate_count": len(ids),
            "seed_count": len(seeds[seed_key]),
            "graph_nodes": len(graph.fact_ids) if graph else 0,
            "graph_edges": len(graph.edges) if graph else 0,
            "graph_truncated": bool(graph and graph.truncated_reasons),
            "truncated_reasons": graph.truncated_reasons if graph else [],
            "input_sha256": shared,
            "graph_sha256": digest({"ids": graph.fact_ids, "edges": [asdict(e) for e in graph.edges]})
            if graph
            else None,
            "ranking_policy": policy,
            "hopfield": diagnostics.get(seed_key),
        }
    assert output["FIXED0"]["graph_sha256"] == output["FIXED3"]["graph_sha256"]
    return output


def evaluate_controls(db, identity, provider, request):
    vectors = {}
    started, remote_ms = time.perf_counter(), 0.0
    for _ in range(6):
        with db.transaction(identity, repeatable=True) as repo:
            repo.execute("SET LOCAL plan_cache_mode='force_custom_plan'")
            epoch = repo.one("SELECT epoch FROM user_scope")
            facts, entities = load_visible(repo, request)
            cues = decompose_query(request.query, entities, {i: f["tokens"] for i, f in facts.items()})
            missing = [c.text for c in cues if c.text not in vectors]
            if not missing:
                candidates = retrieve_candidates(repo, facts, cues, vectors, db.settings.embedding_id)
                output = compute_controls(repo, facts, candidates, cues, vectors, request.limit)
        if missing:
            before = time.perf_counter()
            vectors.update(zip(missing, provider.embed(missing), strict=True))
            remote_ms += (time.perf_counter() - before) * 1000
            continue
        with db.transaction(identity) as repo:
            if repo.one("SELECT epoch FROM user_scope") != epoch:
                continue
        return output, {
            "shared_controls_ms": (time.perf_counter() - started) * 1000 - remote_ms,
            "embedding_ms": remote_ms,
            "visible_facts": len(facts),
        }
    raise ServiceError("concurrent_memory_changes_retry", 409)
