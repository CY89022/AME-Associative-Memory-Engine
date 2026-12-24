"""Pure retrieval-study functions. Labels never enter retrieval or graph construction."""

import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from types import SimpleNamespace

import numpy as np

from ame.algorithms import bm25, fuse, normalize_name, tokenize
from ame.associative_math import address_candidates, calibrate_seeds, rank_graph_budget

SEED = 20261118
BASELINES = ["DENSE", "BM25", "HYBRID", "ADJ", "JOIN", "POOL"]
GRAPH_METHODS = [f"{k}/{p}/{s}" for k in ("floor", "row", "leak")
                 for p in ("finite", "restart") for s in ("BASE", "HP0", "HP1", "HP3")]
METHODS = BASELINES + GRAPH_METHODS
KS = (5, 10, 20)


def plain(value):
    if isinstance(value, np.ndarray):
        return plain(value.tolist())
    if isinstance(value, np.generic):
        return plain(value.item())
    if isinstance(value, dict):
        return {str(k): plain(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [plain(v) for v in value]
    return value


def canonical(value):
    return json.dumps(plain(value), ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def digest(value):
    return hashlib.sha256(canonical(value).encode("utf-8")).hexdigest()


def order(scores):
    return sorted(scores, key=lambda i: (-scores[i], str(i)))


def prepare_data(raw):
    """Separate corpus/query input from official evaluation-only annotations."""
    if len({c["sample_id"] for c in raw}) != len(raw):
        raise ValueError("duplicate_conversation")
    ranked_convs = sorted(raw, key=lambda c: hashlib.sha256(f"{SEED}|{c['sample_id']}".encode()).hexdigest())
    corpus, queries, labels, excluded, splits = [], [], {}, [], {}
    for pos, conversation in enumerate(ranked_convs):
        cid, source = conversation["sample_id"], conversation["conversation"]
        split = "dev" if pos < 4 else "test"
        splits[cid] = split
        nodes, local = [], {}
        sessions = sorted((k for k, v in source.items() if k.startswith("session_") and isinstance(v, list)),
                          key=lambda k: int(k.split("_")[1]))
        for session in sessions:
            date = source.get(session + "_date_time", "")
            for index, turn in enumerate(source[session]):
                tid = turn["dia_id"]
                if tid in local:
                    raise ValueError("duplicate_turn")
                node = {"id": f"{cid}/{tid}", "conversation": cid, "session": session,
                        "position": index, "date": date, "speaker": turn["speaker"], "text": turn["text"],
                        "embedding_text": f"{date}\n{turn['speaker']}\n{turn['text']}",
                        "has_image": bool(turn.get("img_url"))}
                local[tid] = node
                nodes.append(node)
        groups = defaultdict(list)
        for index, q in enumerate(conversation["qa"]):
            qid = f"{cid}/q{index:04d}"
            evidence = q.get("evidence", [])
            if (q["category"] not in (1, 2, 4) or not evidence
                    or any(e not in local or local[e]["has_image"] for e in evidence)):
                excluded.append(qid)
                continue
            groups[q["category"]].append((qid, q))
        for values in groups.values():
            values.sort(key=lambda pair: hashlib.sha256(f"{SEED}|{pair[0]}".encode()).hexdigest())
        picked = []
        for category, count in [(1, 4), (4, 4), (2, 2)]:
            picked.extend(groups[category][:count])
        picked_ids = {i for i, _ in picked}
        for category in (4, 2, 1):
            for qid, q in groups[category]:
                if len(picked) < 10 and qid not in picked_ids:
                    picked.append((qid, q))
                    picked_ids.add(qid)
        for qid, q in sorted(picked):
            queries.append({"id": qid, "conversation": cid, "split": split, "query": q["question"]})
            labels[qid] = {"category": {1: "multi", 2: "temporal", 4: "single"}[q["category"]],
                           "evidence": sorted({local[e]["id"] for e in q["evidence"]}),
                           "answer": str(q["answer"])}
        corpus.append({"id": cid, "split": split, "speakers": [source["speaker_a"], source["speaker_b"]],
                       "nodes": nodes})
    return {"corpus": corpus, "queries": queries, "labels": labels,
            "sampling": {"splits": splits, "excluded": excluded, "count": len(queries),
                         "shortfall": 10 * len(raw) - len(queries)}}


def entity_batches(corpus):
    batches = []
    for conversation in corpus:
        batch, chars = [], 0
        for node in conversation["nodes"]:
            if batch and (len(batch) == 20 or chars + len(node["text"]) > 24000):
                batches.append({"conversation": conversation["id"], "nodes": batch})
                batch, chars = [], 0
            batch.append({k: node[k] for k in ("id", "text")})
            chars += len(node["text"])
        if batch:
            batches.append({"conversation": conversation["id"], "nodes": batch})
    return batches


def validate_entities(response, batch, excluded_names=()):
    rows = response.get("nodes")
    expected = {n["id"]: n["text"] for n in batch["nodes"]}
    if not isinstance(rows, list) or len(rows) != len(expected) or {r.get("id") for r in rows} != set(expected):
        raise ValueError("entity_response_node_coverage")
    output = {}
    for row in rows:
        text = expected[row["id"]]
        mentions = row.get("mentions")
        if not isinstance(mentions, list):
            raise ValueError("entity_mentions_missing")
        accepted = []
        for mention in mentions:
            quote = mention.get("quote")
            start, end = mention.get("start"), mention.get("end")
            if not isinstance(quote, str) or not quote.strip():
                raise ValueError("entity_empty_quote")
            # Participants are excluded by the frozen graph policy regardless of offsets.
            # Keep a trace of model output that was ignored, never create an entity for it.
            if normalize_name(quote) in {normalize_name(n) for n in excluded_names}:
                accepted.append({"quote": quote, "start": start, "end": end,
                                 "ignored": "conversation_participant", "offset_repaired": False})
                continue
            repaired = False
            if (not isinstance(start, int) or not isinstance(end, int) or start < 0
                    or end <= start or text[start:end] != quote):
                # Deterministic unique exact-span repair; no semantic substitution.
                if text.count(quote) != 1:
                    # Entity membership does not depend on choosing one occurrence.
                    # Keep every exact whole-mention span, retaining the rejected offsets.
                    pattern = (r"(?<!\w)" if quote[0].isalnum() else "") + re.escape(quote)
                    pattern += r"(?!\w)" if quote[-1].isalnum() else ""
                    occurrences = list(re.finditer(pattern, text))
                    if occurrences:
                        accepted.extend({"quote": quote, "start": m.start(), "end": m.end(),
                                         "offset_repaired": True, "repair_policy": "all_exact_whole_mentions",
                                         "model_start": start, "model_end": end} for m in occurrences)
                        continue
                    raise ValueError(f"entity_span_invalid_or_ambiguous: node={row['id']} quote={quote!r}; "
                                     "only quote literal substrings; do not infer the speaker's name")
                start, end, repaired = text.index(quote), text.index(quote) + len(quote), True
            accepted.append({"quote": quote, "start": start, "end": end, "offset_repaired": repaired})
        output[row["id"]] = accepted
    return output


def full_graph(conversation, mentions):
    nodes = conversation["nodes"]
    ids = {n["id"] for n in nodes}
    edges = {}

    def add(src, dst, weight, relation):
        if src == dst or src not in ids or dst not in ids:
            raise ValueError("invalid_edge")
        key = (src, dst)
        old = edges.get(key)
        if old is None or weight > old["weight"]:
            edges[key] = {"src": src, "dst": dst, "weight": weight, "relation": relation}

    previous = None
    for node in nodes:
        if previous and previous["session"] == node["session"]:
            add(previous["id"], node["id"], 1.0, "ADJACENT")
            add(node["id"], previous["id"], 1.0, "ADJACENT")
        previous = node
    ignored = {normalize_name(s) for s in conversation["speakers"]} | {
        "i", "me", "my", "mine", "you", "your", "yours", "he", "him", "his", "she", "her", "hers",
        "it", "its", "we", "us", "our", "ours", "they", "them", "their", "theirs", "someone", "everyone",
    }
    index = defaultdict(set)
    for node in nodes:
        if node["id"] not in mentions:
            raise ValueError("missing_entity_extraction_not_empty")
        for mention in mentions[node["id"]]:
            if mention.get("ignored"):
                continue
            name = normalize_name(mention["quote"])
            if name and name not in ignored:
                index[name].add(node["id"])
    for members in index.values():
        for src in sorted(members):
            for dst in sorted(members):
                if src != dst:
                    add(src, dst, 0.55, "SHARED_ENTITY")
    return sorted(edges.values(), key=lambda e: (e["src"], e["dst"]))


def bounded_graph(candidates, seeds, edges, depth=3, node_cap=500, edge_cap=5000, fanout=20):
    ranks = {i: p for p, i in enumerate(candidates)}
    def key(i):
        return (ranks.get(i, math.inf), i)
    outgoing = defaultdict(list)
    full_mass = defaultdict(float)
    for edge in edges:
        outgoing[edge["src"]].append(edge)
        full_mass[edge["src"]] += edge["weight"]
    for values in outgoing.values():
        values.sort(key=lambda e: (-e["weight"], *key(e["dst"])))
    ids, included, visited, retained, truncated = list(candidates), set(candidates), set(), [], set()
    frontier = sorted(set(seeds), key=key)
    for _ in range(depth):
        following = set()
        for src in frontier:
            if src in visited:
                continue
            visited.add(src)
            if len(outgoing[src]) > fanout:
                truncated.add("fanout")
            for edge in outgoing[src][:fanout]:
                if len(retained) >= edge_cap:
                    truncated.add("edge_cap")
                    continue
                dst = edge["dst"]
                if dst not in included:
                    if len(ids) >= node_cap:
                        truncated.add("node_cap")
                        continue
                    ids.append(dst)
                    included.add(dst)
                retained.append(edge)
                if dst not in visited:
                    following.add(dst)
        frontier = sorted(following, key=key)
    return {"node_ids": ids, "edges": retained, "full_row_sums": [full_mass[i] for i in ids],
            "truncated_reasons": sorted(truncated)}


def reachable(edges, seeds, depth=None):
    outgoing = defaultdict(set)
    for edge in edges:
        outgoing[edge["src"]].add(edge["dst"])
    seen, frontier = set(seeds), set(seeds)
    for _ in range(depth if depth is not None else len(outgoing) + 1):
        new = set().union(*(outgoing[i] for i in frontier)) if frontier else set()
        frontier = new - seen
        seen.update(new)
        if not frontier:
            break
    return sorted(seen)


def sparse_kernel(graph, kind):
    ids = graph["node_ids"]
    if len(set(ids)) != len(ids):
        raise ValueError("duplicate_graph_node")
    index = {node: i for i, node in enumerate(ids)}
    src = np.array([index[e["src"]] for e in graph["edges"]], dtype=np.int64)
    dst = np.array([index[e["dst"]] for e in graph["edges"]], dtype=np.int64)
    weights = np.array([e["weight"] for e in graph["edges"]], dtype=float)
    full = np.asarray(graph["full_row_sums"], dtype=float)
    retained = np.bincount(src, weights=weights, minlength=len(ids))
    if (full.shape != (len(ids),) or not np.isfinite(full).all() or (full < 0).any()
            or not np.isfinite(weights).all() or (weights < 0).any() or (retained > full + 1e-10).any()):
        raise ValueError("invalid_full_row_sums")
    denominator = {"row": full, "floor": np.maximum(1, full), "leak": 1 + full}[kind]
    values = np.divide(weights, denominator[src], out=np.zeros_like(weights), where=denominator[src] > 0)
    return src, dst, values


def spread(graph, seed, kernel="floor", mode="finite"):
    ids = graph["node_ids"]
    if set(seed) - set(ids):
        raise ValueError("seed_outside_graph")
    src, dst, values = sparse_kernel(graph, kernel)
    s = np.array([seed.get(i, 0) for i in ids], dtype=float)
    if not np.isfinite(s).all() or (s < 0).any():
        raise ValueError("invalid_seed")
    if mode not in {"finite", "restart"}:
        raise ValueError("invalid_mode")
    states, state = [s.copy()], s.copy()
    coefficient = 0.8 if mode == "finite" else 0.65
    for _ in range(3 if mode == "finite" else 1000):
        incoming = np.bincount(dst, weights=values * state[src], minlength=len(ids))
        updated = (0.5 * state if mode == "finite" else 0.35 * s) + coefficient * incoming
        states.append(updated.copy())
        delta = np.abs(updated - state).sum()
        state = updated
        if mode == "restart" and delta < 1e-12:
            break
    else:
        if mode == "restart":
            raise ValueError("restart_not_converged")
    total = np.sum(states, axis=0)
    scores = np.maximum(0, total - 1.875 * s) if mode == "finite" else state
    return {"scores": dict(zip(ids, scores, strict=True)), "states": np.array(states),
            "cumulative": total, "iterations": len(states) - 1,
            "stop_reason": "finite_complete" if mode == "finite" else "converged"}


def seed_variants(ids, embeddings, cues, vectors, dense, lexical):
    seeds, features = {}, {}
    seeds["BASE"], features["BASE"] = calibrate_seeds(ids, cues, dense, lexical)
    matrix = np.asarray([embeddings[i] for i in ids])
    diagnostics = {}
    for steps in (0, 1, 3):
        hp, diag = {}, {}
        for cue in cues:
            r = address_candidates(ids, matrix, vectors[cue.text], max_steps=steps)
            hp[cue.id] = dict(zip(ids, r.weights, strict=True))
            diag[cue.id] = {"weights": hp[cue.id], "iterations": r.iterations, "stop_reason": r.stop_reason,
                            "query_drift": r.query_drift, "entropy": r.entropy,
                            "ineligible_candidates": len(ids) - sum(v > 0 for v in dense[cue.id].values())}
        name = f"HP{steps}"
        seeds[name], features[name] = calibrate_seeds(ids, cues, dense, lexical, hp)
        diagnostics[name] = diag
    return plain({"seeds": seeds, "seed_features": features, "hopfield": diagnostics})


def query_snapshot(conversation, query, vectors, edges, *, token_corpus=None):
    if query["conversation"] != conversation["id"]:
        raise ValueError("cross_conversation_query")
    nodes = conversation["nodes"]
    ids = [n["id"] for n in nodes]
    q = np.asarray(vectors[query["query"]], dtype=float)
    matrix = np.asarray([vectors[n["embedding_text"]] for n in nodes], dtype=float).reshape((len(nodes), len(q)))
    if not np.isfinite(matrix).all() or not np.isfinite(q).all():
        raise ValueError("invalid_vectors")
    if not np.allclose(np.linalg.norm(matrix, axis=1), 1, atol=1e-6) or not np.isclose(np.linalg.norm(q), 1):
        raise ValueError("unnormalized_vectors")
    dense_all = dict(zip(ids, matrix @ q, strict=True))
    token_corpus = token_corpus or {n["id"]: dict(Counter(tokenize(n["embedding_text"]))) for n in nodes}
    lexical = bm25(tokenize(query["query"]), token_corpus)
    dense_ids, lexical_ids = order(dense_all)[:50], order(lexical)[:50]
    candidate_ids, _ = fuse(dense_ids, lexical_ids)
    embed_by_id = dict(zip(ids, matrix, strict=True))
    variants = seed_variants(candidate_ids, embed_by_id, [SimpleNamespace(id="full", text=query["query"], weight=1)],
                             {query["query"]: q}, {"full": {i: dense_all[i] for i in dense_ids}},
                             {"full": lexical})
    union = set().union(*(s.keys() for s in variants["seeds"].values()))
    graph = bounded_graph(candidate_ids, union, edges)
    return plain({"query": query, "candidate_ids": candidate_ids,
                  "candidate_embeddings": {i: embed_by_id[i] for i in candidate_ids}, "query_vector": q,
                  "dense": dense_all, "lexical": lexical, "graph": graph, **variants,
                  "full_reachable": {name: reachable(edges, seed, depth=3)
                                     for name, seed in variants["seeds"].items()}})


def study_readout(base, scores, limit):
    selected = list(base[:math.ceil(0.75 * limit)])
    budget = limit - math.ceil(0.75 * limit)
    for node in sorted((i for i, v in scores.items() if v > 1e-14), key=lambda i: (-scores[i], i)):
        if budget == 0:
            break
        if node not in selected:
            selected.append(node)
            budget -= 1
    for node in base:
        if len(selected) >= limit:
            break
        if node not in selected:
            selected.append(node)
    return selected[:limit]


def rank_runs(snapshot):
    """Return unlabeled outputs and reconstructible sparse propagation trajectories."""
    base, graph, seeds = snapshot["candidate_ids"], snapshot["graph"], snapshot["seeds"]
    graph_ids = set(graph["node_ids"])
    pool, _ = fuse(order({i: v for i, v in snapshot["dense"].items() if i in graph_ids}),
                   order({i: v for i, v in snapshot["lexical"].items() if i in graph_ids}))
    direct = {}
    seed_order = sorted(seeds["BASE"], key=lambda i: (-seeds["BASE"][i], i))
    br, sr = {i: p for p, i in enumerate(base)}, {i: p for p, i in enumerate(seed_order)}
    for name in ("ADJ", "JOIN"):
        edges = [e for e in graph["edges"] if e["src"] in sr
                 and (name == "JOIN" or e["relation"] == "ADJACENT")]
        edges.sort(key=lambda e: (sr[e["src"]], -e["weight"], br.get(e["dst"], math.inf), e["dst"]))
        ordered = list(dict.fromkeys(e["dst"] for e in edges))
        direct[name] = {i: float(len(ordered) - p) for p, i in enumerate(ordered)}
    outputs, trajectories = [], {}
    graph_hash, input_hash = digest(graph), digest(snapshot)
    basic = {"DENSE": order(snapshot["dense"]), "BM25": order(snapshot["lexical"]),
             "HYBRID": base, "POOL": pool}
    for name in METHODS:
        scores, state_key = {}, "BASE"
        if name in GRAPH_METHODS:
            kernel, mode, state_key = name.split("/")
            p = spread(graph, seeds[state_key], kernel, mode)
            scores = p["scores"]
            trajectories[name] = p["states"]
        elif name in direct:
            scores = direct[name]
        readout = rank_graph_budget if snapshot.get("legacy_readout") else study_readout
        selected = {str(k): (basic[name][:k] if name in basic else readout(base, scores, k)) for k in KS}
        outputs.append({"query_id": snapshot["query"]["id"], "conversation": snapshot["query"]["conversation"],
                        "split": snapshot["query"]["split"], "method": name, "selected": selected,
                        "scores": scores, "seed_variant": state_key,
                        "graph_sha256": graph_hash, "input_sha256": input_hash,
                        "reachable": reachable(graph["edges"], seeds[state_key],
                                               depth=3 if "/finite/" in name else None),
                        "iterations": p["iterations"] if name in GRAPH_METHODS else 0})
    return plain(outputs), trajectories


def evaluate_run(run, snapshot, label):
    gold = set(label["evidence"])
    candidate = set(snapshot["candidate_ids"])
    reach = set(run["reachable"])
    full = set(snapshot["full_reachable"][run["seed_variant"]])
    selected20 = set(run["selected"]["20"])
    metrics = {}
    for k, ids in run["selected"].items():
        got = set(ids)
        rank = next((r for r, node in enumerate(ids, 1) if node in gold), None)
        metrics[k] = {"recall": len(gold & got) / len(gold) if gold else None,
                      "complete": float(gold <= got) if gold else None,
                      "mrr": 1 / rank if rank else 0,
                      "annotated_precision": len(gold & got) / len(got) if gold and got else None,
                      "returned": len(ids)}
    tags = []
    if gold - candidate:
        tags.append("evidence_outside_initial_candidates")
    if gold - full:
        tags.append("evidence_outside_full_depth3_reach")
    if (gold & full) - reach:
        tags.append("evidence_lost_in_bounded_graph")
    if (gold & reach) - selected20:
        tags.append("reachable_evidence_not_selected")
    return {**run, "category": label["category"], "metrics": metrics,
            "diagnosis": {"tags": tags, "candidate_coverage": len(gold & candidate) / len(gold) if gold else None,
                          "reachable_coverage": len(gold & reach) / len(gold) if gold else None,
                          "new_evidence": sorted((gold & selected20) - candidate),
                          "reachable_unselected": sorted((gold & reach) - selected20),
                          "truncated": bool(snapshot["graph"]["truncated_reasons"])}}


def select_dev(rows):
    if not rows or any(r["split"] != "dev" for r in rows):
        raise ValueError("selection_requires_dev_only")

    def key(method):
        selected = [r for r in rows if r["method"] == method]
        multi = [r["metrics"]["20"]["complete"] for r in selected if r["category"] == "multi"]
        return (float(np.mean(multi)) if multi else -1, np.mean([r["metrics"]["20"]["recall"] for r in selected]),
                -METHODS.index(method))

    return {"baseline": max(BASELINES, key=key),
            "graph": max([m for m in GRAPH_METHODS if m.endswith("/BASE")], key=key),
            "dev_rows_sha256": digest(rows), "test_rows_at_freeze": 0}


def paired_summary(rows, left, right, metric="complete", category="multi"):
    indexed = {(r["query_id"], r["method"]): r for r in rows if r["split"] == "test"}
    groups = defaultdict(list)
    for (qid, method), a in indexed.items():
        if method != left or (category and a["category"] != category):
            continue
        b = indexed[(qid, right)]
        groups[a["conversation"]].append(a["metrics"]["20"][metric] - b["metrics"]["20"][metric])
    if not groups:
        return {"status": "no_eligible_pairs"}
    ids = sorted(groups)
    sums = np.array([sum(groups[i]) for i in ids])
    counts = np.array([len(groups[i]) for i in ids])
    rng = np.random.default_rng(SEED)
    samples = rng.integers(0, len(ids), size=(10000, len(ids)))
    draws = sums[samples].sum(axis=1) / counts[samples].sum(axis=1)
    leave = {i: float((sums.sum() - sums[p]) / (counts.sum() - counts[p]))
             for p, i in enumerate(ids) if counts.sum() > counts[p]}
    delta = float(sums.sum() / counts.sum())
    positive = sum(v > 0 for v in leave.values())
    negative = sum(v < 0 for v in leave.values())
    decision = "insufficient_evidence"
    if delta > 0 and len(ids) >= 6 and positive >= 5:
        decision = "expand_independent_validation"
    elif delta < 0 and len(ids) >= 6 and negative >= 5:
        decision = "pause_configuration"
    return {"left": left, "right": right, "metric": metric, "category": category,
            "delta": delta, "ci95": np.quantile(draws, [0.025, 0.975]).tolist(),
            "conversations": len(ids), "questions": int(counts.sum()),
            "per_conversation": {i: float(np.mean(groups[i])) for i in ids}, "leave_one_out": leave,
            "decision": decision, "bootstrap_unit": "conversation", "bootstrap_replicates": 10000}


def text_context(ids, nodes, limit=12000):
    pieces, included, used = [], [], 0
    for node_id in ids[:20]:
        node = nodes[node_id]
        piece = f"[{node_id}] {node['date']} {node['speaker']}\n{node['text']}\n"
        if used + len(piece) > limit:
            break
        pieces.append(piece)
        included.append(node_id)
        used += len(piece)
    return {"text": "".join(pieces), "included_ids": included, "characters": used}


def normalized_answer(value):
    return " ".join(unicodedata.normalize("NFKC", str(value)).casefold().split())
