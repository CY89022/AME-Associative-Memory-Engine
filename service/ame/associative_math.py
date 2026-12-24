"""Database-free MVP-B numerical algorithms. Node order is explicit and stable."""

import math
from dataclasses import dataclass, field

import numpy as np


@dataclass
class HopfieldResult:
    fact_ids: list
    weights: np.ndarray
    iterations: int
    entropy: float
    normalized_entropy: float
    query_drift: float
    stop_reason: str


@dataclass
class ProjectedEdge:
    src_fact_id: object
    dst_fact_id: object
    relation: str
    raw_weight: float
    transition_weight: float
    witnesses: list = field(default_factory=list)


@dataclass
class PropagationResult:
    linear_energy: np.ndarray
    propagated_energy: np.ndarray
    nonlinear_activation: np.ndarray
    round_summaries: list
    representative_paths: dict
    states: list


def _unit(v):
    v = np.asarray(v, dtype=np.float64)
    norm = np.linalg.norm(v)
    if not np.isfinite(v).all() or not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid_vector")
    return v / norm


def softmax(logits):
    z = np.asarray(logits, dtype=np.float64)
    if not np.isfinite(z).all():
        raise ValueError("nonfinite_logits")
    p = np.exp(z - z.max())
    return p / p.sum()


def address_candidates(fact_ids, matrix, query, beta=10.0, rho=0.7, max_steps=3, epsilon=1e-4, max_drift=0.2):
    if not fact_ids:
        return HopfieldResult([], np.array([]), 0, 0.0, 0.0, 0.0, "empty")
    x = np.asarray(matrix, dtype=np.float64)
    q0 = _unit(query)
    if x.shape != (len(fact_ids), len(q0)) or not np.isfinite(x).all():
        raise ValueError("invalid_matrix")
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=1e-6):
        raise ValueError("unnormalized_patterns")
    q, iterations, reason = q0.copy(), 0, "max_steps"
    for _ in range(max_steps):
        p = softmax(beta * (x @ q))
        try:
            next_q = _unit(rho * q0 + (1 - rho) * (x.T @ p))
        except ValueError:
            reason = "invalid_proposal"
            break
        if 1 - next_q @ q0 > max_drift:
            reason = "drift_guard"
            break
        iterations += 1
        converged = np.linalg.norm(next_q - q) < epsilon
        q = next_q
        if converged:
            reason = "converged"
            break
    p = softmax(beta * (x @ q))
    entropy = float(-np.sum(p * np.log(np.maximum(p, 1e-300))))
    return HopfieldResult(
        list(fact_ids),
        p,
        iterations,
        entropy,
        entropy / math.log(len(p)) if len(p) > 1 else 0.0,
        float(max(0, 1 - q @ q0)),
        reason,
    )


def calibrated(scores, eligible=None):
    ordered = sorted(
        (i for i in scores if eligible is None or i in eligible), key=lambda i: (-scores[i], str(i))
    )
    result, last, rank = {}, None, 0
    for position, i in enumerate(ordered, 1):
        if last is None or scores[i] != last:
            rank = position
        last = scores[i]
        result[i] = 1 / math.log2(1 + rank)
    return result


def calibrate_seeds(ids, cues, dense, lexical, hopfield=None):
    features = {i: [0.0, 0.0, 0.0] for i in ids}
    for cue in cues:
        c = cue.id
        positive = {i for i, value in dense[c].items() if value > 0}
        for column, values in enumerate(
            (
                calibrated(dense[c], positive),
                calibrated(lexical[c]),
                calibrated(hopfield[c], positive) if hopfield else {},
            )
        ):
            for i, score in values.items():
                if i in features:
                    features[i][column] = max(features[i][column], cue.weight * score)
    scores = {
        i: (
            0.3 * dense_score + 0.3 * lexical_score + 0.4 * h
            if hopfield
            else 0.5 * dense_score + 0.5 * lexical_score
        )
        for i, (dense_score, lexical_score, h) in features.items()
    }
    selected = sorted((i for i in ids if scores[i] >= 0.1), key=lambda i: (-scores[i], str(i)))[:30]
    total = sum(scores[i] for i in selected)
    return {i: scores[i] / total for i in selected}, features


def rank_associative(base_ids, energies, base_weight=0.8):
    graph_ids = sorted(
        (i for i, value in energies.items() if value > 1e-14), key=lambda i: (-energies[i], str(i))
    )
    br = {i: r for r, i in enumerate(base_ids, 1)}
    gr = {i: r for r, i in enumerate(graph_ids, 1)}
    scores = {
        i: (base_weight / (60 + br[i]) if i in br else 0.0)
        + ((1 - base_weight) / (60 + gr[i]) if i in gr else 0.0)
        for i in br.keys() | gr.keys()
    }
    ids = sorted(scores, key=lambda i: (-scores[i], br.get(i, math.inf), gr.get(i, math.inf), str(i)))
    return ids, scores


def rank_graph_budget(base_ids, energies, limit=20):
    """Experimental 75/25 result allocation; graph relevance never implies factual support."""
    seed_budget = math.ceil(0.75 * limit)
    selected = list(base_ids[:seed_budget])
    base_rank = {node: rank for rank, node in enumerate(base_ids)}
    graph_ids = sorted(
        (node for node, value in energies.items() if value > 1e-14),
        key=lambda node: (-energies[node], base_rank.get(node, math.inf), str(node)),
    )
    graph_count = 0
    for node in graph_ids:
        if graph_count >= limit - seed_budget:
            break
        if node not in selected:
            selected.append(node)
            graph_count += 1
    for node in base_ids:
        if len(selected) >= limit:
            break
        if node not in selected:
            selected.append(node)
    return selected


def explain_paths(ids, edges, seeds, rounds=3):
    """Top-three representative paths per node per time layer; not a full decomposition."""
    seed_rank = {i: r for r, i in enumerate(seeds)}
    paths = {
        i: [
            {
                "nodes": [i],
                "edges": [],
                "contribution": value,
                "self_retention_steps": 0,
                "seed_id": i,
                "cycle": False,
                "representative": True,
            }
        ]
        for i, value in seeds.items()
    }
    all_paths = {i: [] for i in ids}
    for _ in range(rounds):
        next_paths = {i: [] for i in ids}
        for node, entries in paths.items():
            for entry in entries:
                next_paths[node].append(
                    {
                        **entry,
                        "contribution": entry["contribution"] * 0.5,
                        "self_retention_steps": entry["self_retention_steps"] + 1,
                    }
                )
        for edge in edges:
            for entry in paths.get(edge.src_fact_id, []):
                next_paths[edge.dst_fact_id].append(
                    {
                        **entry,
                        "nodes": [*entry["nodes"], edge.dst_fact_id],
                        "edges": [
                            *entry["edges"],
                            {
                                "relation": edge.relation,
                                "witnesses": edge.witnesses,
                                "transition_weight": edge.transition_weight,
                            },
                        ],
                        "contribution": entry["contribution"] * 0.8 * edge.transition_weight,
                        "cycle": entry["cycle"] or edge.dst_fact_id in entry["nodes"],
                    }
                )
        for node, entries in next_paths.items():
            entries.sort(
                key=lambda p: (
                    -p["contribution"],
                    seed_rank[p["seed_id"]],
                    tuple(map(str, p["nodes"])),
                    p["self_retention_steps"],
                )
            )
            next_paths[node] = entries[:3]
            all_paths[node].extend(p for p in entries[:3] if p["edges"])
        paths = next_paths
    for node, entries in all_paths.items():
        entries.sort(key=lambda p: (-p["contribution"], seed_rank[p["seed_id"]], tuple(map(str, p["nodes"]))))
        all_paths[node] = entries[:3]
    return all_paths


def propagate(ids, edges, seeds, rounds=3, with_paths=True):
    index = {i: n for n, i in enumerate(ids)}
    a0 = np.array([seeds.get(i, 0.0) for i in ids], dtype=np.float64)
    if not np.isfinite(a0).all() or (a0 < 0).any():
        raise ValueError("invalid_seeds")
    src = np.array([index[e.src_fact_id] for e in edges], dtype=np.int64)
    dst = np.array([index[e.dst_fact_id] for e in edges], dtype=np.int64)
    weights = np.array([e.transition_weight for e in edges], dtype=np.float64)
    if not np.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("invalid_edges")
    row_mass = np.bincount(src, weights=weights, minlength=len(ids))
    if (row_mass > 1 + 1e-10).any():
        raise ValueError("transition_not_substochastic")

    def incoming(state):
        return np.bincount(dst, weights=weights * state[src], minlength=len(ids))

    linear, nonlinear, total = a0.copy(), a0.copy(), a0.copy()
    states, summaries = [linear.copy()], []
    floor = 1 / (1 + math.exp(2.5))
    for t in range(rounds):
        linear = 0.5 * linear + 0.8 * incoming(linear)
        total += linear
        u = 0.5 * nonlinear + 0.8 * incoming(nonlinear)
        top = np.sort(u)[-7:]
        inhibition = np.maximum(top[:, None] - u[None, :], 0).sum(axis=0) if len(ids) else u
        potential = np.maximum(0, u - 0.15 * inhibition)
        sigmoid = 1 / (1 + np.exp(-np.clip(5 * (potential - 0.5), -700, 700)))
        nonlinear = np.maximum(0, sigmoid - floor) / (1 - floor)
        if not np.isfinite(total).all() or linear.sum() > a0.sum() * 1.3 ** (t + 1) + 1e-9:
            raise ValueError("propagation_mass_violation")
        summaries.append(
            {"round": t + 1, "linear_mass": float(linear.sum()), "nonlinear_mass": float(nonlinear.sum())}
        )
        states.append(linear.copy())
    graph = np.maximum(0, total - sum(0.5**t for t in range(rounds + 1)) * a0)
    paths = explain_paths(ids, edges, seeds, rounds) if with_paths else {}
    return PropagationResult(total, graph, nonlinear, summaries, paths, states)
