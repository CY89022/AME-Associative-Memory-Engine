"""Offline, synthetic mechanism experiments. Never imported by the product path.

Run with ``python -m ame.math_experiments --output results/<new-directory>``.
All graph states are column vectors; K[i, j] denotes transmission from i to j.
"""

import argparse
import hashlib
import json
import math
import platform
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

VERSION = "ame-math-mechanisms-v1"
ATOL = 1e-10
RTOL = 1e-8


def _array(value, ndim, name):
    value = np.asarray(value, dtype=np.float64)
    if value.ndim != ndim or not np.isfinite(value).all():
        raise ValueError(f"invalid_{name}")
    return value


def _square(value, name):
    value = _array(value, 2, name)
    if value.shape[0] != value.shape[1] or (value < 0).any():
        raise ValueError(f"invalid_{name}")
    return value


def _ids(ids, n):
    if len(ids) != n or any(not isinstance(i, str) for i in ids) or len(set(ids)) != n:
        raise ValueError("invalid_node_ids")
    return list(ids)


def _integer(value, name, minimum=0):
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or value < minimum:
        raise ValueError(f"invalid_{name}")


def _number(value, name, lower=0, upper=math.inf, strict_lower=False):
    if not np.isfinite(value) or value > upper or value < lower or (strict_lower and value == lower):
        raise ValueError(f"invalid_{name}")


def build_kernel(weights, mode="floor", epsilon=0.0):
    """Return K, its row continuation mass, and untransmitted fraction.

    epsilon is solely a ROW sensitivity experiment, never the main definition.
    """
    w = _square(weights, "weights")
    _number(epsilon, "epsilon")
    if mode not in {"row", "floor", "leak"} or (mode != "row" and epsilon != 0):
        raise ValueError("invalid_kernel_mode")
    d = w.sum(axis=1)
    denominator = {"row": d + epsilon, "floor": np.maximum(1, d), "leak": 1 + d}[mode]
    if not np.isfinite(denominator).all():
        raise ValueError("nonfinite_row_sum")
    k = np.divide(w, denominator[:, None], out=np.zeros_like(w), where=denominator[:, None] > 0)
    c = k.sum(axis=1)
    return {"kernel": k, "continuation": c, "untransmitted": np.maximum(0, 1 - c)}


def _graph_inputs(kernel, seed, gates, node_ids):
    k = _square(kernel, "kernel")
    n = len(k)
    s = _array(seed, 1, "seed")
    g = np.ones(n) if gates is None else _array(gates, 1, "gates")
    if s.shape != (n,) or (s < 0).any():
        raise ValueError("invalid_seed")
    if g.shape != (n,) or (g < 0).any() or (g > 1).any():
        raise ValueError("invalid_gates")
    if (k.sum(axis=1) > 1 + ATOL).any():
        raise ValueError("kernel_not_substochastic")
    ids = _ids([str(i) for i in range(n)] if node_ids is None else node_ids, n)
    return k, s, g, ids


def _ranking(scores, ids, target=None):
    scores = np.asarray(scores)
    order = sorted(range(len(ids)), key=lambda i: (-scores[i], ids[i]))
    rank = next((r for r, i in enumerate(order, 1) if ids[i] == target), None)
    # Numerical ties are annotated, but sorting always uses actual score then ID.
    ties = [[ids[i], ids[j]] for pos, i in enumerate(order) for j in order[pos + 1:]
            if np.isclose(scores[i], scores[j], atol=ATOL, rtol=RTOL)]
    return {"order": [ids[i] for i in order], "scores": scores, "ties": ties,
            "target_rank": rank, "top1": int(rank == 1), "mrr": 1 / rank if rank else 0.0}


def simulate_propagation(kernel, seed, mode="finite", gates=None, node_ids=None,
                         rounds=3, tolerance=1e-12, max_steps=1000, target=None):
    k, s, g, ids = _graph_inputs(kernel, seed, gates, node_ids)
    _integer(rounds, "rounds")
    _integer(max_steps, "max_steps", 1)
    _number(tolerance, "tolerance", strict_lower=True)
    if mode not in {"finite", "restart"}:
        raise ValueError("invalid_propagation_mode")
    operator = k.T * g[None, :]
    states, flows, state = [s.copy()], [], s.copy()
    reason = "max_steps"
    for _ in range(rounds if mode == "finite" else max_steps):
        coefficient = 0.8 if mode == "finite" else 0.65
        # Full matrices: flow[i,j] is transmission i -> j before the next state.
        flow = coefficient * (g * state)[:, None] * k
        next_state = (0.5 * state if mode == "finite" else 0.35 * s) + flow.sum(axis=0)
        if not np.isfinite(next_state).all():
            raise ValueError("nonfinite_propagation")
        flows.append(flow)
        states.append(next_state.copy())
        delta = np.linalg.norm(next_state - state, ord=1)
        state = next_state
        if mode == "restart" and delta < tolerance:
            reason = "converged"
            break
    cumulative = np.sum(states, axis=0)
    if mode == "finite":
        reason = "finite_complete"
        transition = 0.5 * np.eye(len(s)) + 0.8 * operator
        oracle_states = np.array([np.linalg.matrix_power(transition, t) @ s for t in range(rounds + 1)])
        oracle = oracle_states[-1]
        rank_scores = np.maximum(0, cumulative - sum(0.5**t for t in range(rounds + 1)) * s)
    else:
        oracle_states = None
        oracle = np.linalg.solve(np.eye(len(s)) - 0.65 * operator, 0.35 * s)
        rank_scores = state
    return {"mode": mode, "states": np.array(states), "edge_flows": np.array(flows),
            "masses": np.array([x.sum() for x in states]), "final": state,
            "cumulative": cumulative, "rank_scores": rank_scores,
            "ranking": _ranking(rank_scores, ids, target), "iterations": len(flows),
            "stop_reason": reason, "oracle_final": oracle, "oracle_states": oracle_states,
            "oracle_max_error": float(np.max(np.abs(state - oracle), initial=0)),
            "effective_continuation": g * k.sum(axis=1)}


def simulate_independent_branches(kernel, seed, inhibition=0.15, rounds=3, node_ids=None):
    """Experimental copy of the current independent nonlinear branch formula."""
    _number(inhibition, "inhibition")
    k, s, _, ids = _graph_inputs(kernel, seed, None, node_ids)
    linear = simulate_propagation(k, s, rounds=rounds, node_ids=ids)
    state, states = s.copy(), [s.copy()]
    floor = 1 / (1 + math.exp(2.5))
    for _ in range(rounds):
        u = 0.5 * state + 0.8 * (k.T @ state)
        top = np.sort(u)[-7:]
        penalty = np.maximum(top[:, None] - u[None, :], 0).sum(axis=0)
        potential = np.maximum(0, u - inhibition * penalty)
        sigmoid = 1 / (1 + np.exp(-np.clip(5 * (potential - 0.5), -700, 700)))
        state = np.maximum(0, sigmoid - floor) / (1 - floor)
        states.append(state.copy())
    return {"linear": linear, "nonlinear_states": np.array(states), "inhibition": inhibition}


def _softmax(logits):
    if not np.isfinite(logits).all():
        raise ValueError("nonfinite_logits")
    if not len(logits):
        return np.array([], dtype=np.float64)
    e = np.exp(logits - logits.max())
    return e / e.sum()


def simulate_hopfield(matrix, query, node_ids, target=None, mode="standard", beta=10.0,
                      rho=0.7, steps=3, epsilon=None, max_drift=None):
    """Core experiments use no guards; optional guards exist only for compatibility."""
    x, q0 = _array(matrix, 2, "patterns"), _array(query, 1, "query")
    ids = _ids(node_ids, len(x))
    if x.shape[1] != len(q0) or not len(q0):
        raise ValueError("invalid_pattern_shape")
    if not np.allclose(np.linalg.norm(x, axis=1), 1, atol=ATOL, rtol=RTOL):
        raise ValueError("unnormalized_patterns")
    norm = np.linalg.norm(q0)
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("invalid_query")
    _number(beta, "beta", strict_lower=True)
    _number(rho, "rho", upper=1)
    _integer(steps, "steps")
    if mode not in {"standard", "normalized", "residual"}:
        raise ValueError("invalid_hopfield_mode")
    if epsilon is not None:
        _number(epsilon, "epsilon", strict_lower=True)
    if max_drift is not None:
        _number(max_drift, "max_drift", upper=2)
    q0 = q0 / norm
    q, trajectory, reason = q0.copy(), [], "max_steps"

    def snapshot(vector):
        logits = beta * (x @ vector)
        p = _softmax(logits)
        qnorm = float(np.linalg.norm(vector))
        degenerate = qnorm < 1e-12
        cosine = None if degenerate else float(np.clip(vector @ q0 / qnorm, -1, 1))
        energy = None
        if len(logits) and mode == "standard":
            zmax = float(logits.max())
            energy = -(zmax + math.log(float(np.exp(logits - zmax).sum()))) / beta + 0.5 * qnorm**2
        return {"q": vector.copy(), "norm": qnorm, "logits": logits, "p": p,
                "entropy": float(-np.sum(p * np.log(np.maximum(p, 1e-300)))),
                "angular_drift_degrees": None if cosine is None else math.degrees(math.acos(cosine)),
                "cosine_drift": None if cosine is None else 1 - cosine,
                "degenerate": degenerate, "energy": energy, "ranking": _ranking(p, ids, target)}

    trajectory.append(snapshot(q))
    if not len(ids):
        reason = "empty"
    else:
        for _ in range(steps):
            proposal = x.T @ trajectory[-1]["p"]
            if mode == "residual":
                proposal = rho * q0 + (1 - rho) * proposal
            if mode != "standard":
                length = np.linalg.norm(proposal)
                if length < 1e-12:
                    reason = "undefined_direction"
                    break
                proposal /= length
            if max_drift is not None and 1 - proposal @ q0 > max_drift:
                reason = "drift_guard"
                break
            converged = epsilon is not None and np.linalg.norm(proposal - q) < epsilon
            q = proposal
            trajectory.append(snapshot(q))
            if converged:
                reason = "converged"
                break
    return {"trajectory": trajectory, "final": trajectory[-1], "iterations": len(trajectory) - 1,
            "stop_reason": reason, "cosine_baseline": _ranking(x @ q0, ids, target),
            "initial_softmax_baseline": trajectory[0]["ranking"]}


def _plain(value):
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError("nonfinite_serialization")
    return value


def _json(value):
    return json.dumps(_plain(value), ensure_ascii=False, sort_keys=True, allow_nan=False, separators=(",", ":"))


def _digest(data):
    return hashlib.sha256(data).hexdigest()


def make_inputs(suite="all"):
    """Freeze every numeric fixture/config; replay does not reconstruct fixtures."""
    if suite not in {"all", "weights", "gates", "hopfield"}:
        raise ValueError("invalid_suite")
    cases = []

    def add(case_id, kind, **values):
        cases.append({"id": case_id, "kind": kind, **values})

    if suite in {"all", "weights"}:
        graphs = {
            "A1": (["A", "B"], [(0, 1, 0.01)]),
            "A2": (["A", "B", "C"], [(0, 1, 0.8), (0, 2, 0.2)]),
            "A3": (["A", "B", "C"], [(0, 1, 0.8), (0, 2, 0.8)]),
            "A4": (["A", "B", "C"], [(0, 1, 0.8), (1, 2, 0.6)]),
            "A5": (["A", "B"], [(0, 1, 0.8), (1, 0, 0.6)]),
            "A6": (["A", "B", "C"], [(0, 1, 0.8)]),
        }
        for fixture, (ids, edges) in graphs.items():
            w = np.zeros((len(ids), len(ids)))
            for i, j, weight in edges:
                w[i, j] = weight
            variants = {"baseline": w.copy()}
            for label, factor in [("row_half", 0.5), ("row_tenth", 0.1)]:
                variants[label] = w.copy()
                variants[label][0] *= factor
            variants["edge_plus"] = w.copy()
            variants["edge_plus"][0, 1] = min(1, w[0, 1] + 0.1)
            variants["edge_half"] = w.copy()
            variants["edge_half"][0, 1] *= 0.5
            if fixture == "A1":
                variants["edge_99"] = w.copy()
                variants["edge_99"][0, 1] = 0.99
            if fixture == "A3":
                variants["row_75"] = w.copy()
                variants["row_75"][0] *= 0.75
            for variant, changed in variants.items():
                for kernel in ("row", "floor", "leak"):
                    for mode in ("finite", "restart"):
                        add(f"{fixture}/{variant}/{kernel}/{mode}", "weights", fixture=fixture,
                            variant=variant, node_ids=ids, weights=changed, baseline_weights=w,
                            seed=np.eye(len(ids))[0], target="B", kernel=kernel, mode=mode)
        for variant, edge in [("baseline", 0.01), ("row_half", 0.005)]:
            add(f"Aepsilon/{variant}/row/finite", "weights", fixture="Aepsilon", variant=variant,
                node_ids=["A", "B"], weights=[[0, edge], [0, 0]], baseline_weights=[[0, 0.01], [0, 0]],
                seed=[1, 0], target="B", kernel="row", epsilon=1e-12, mode="finite")
        add("Alegacy", "legacy", node_ids=["A", "B", "C", "D"],
            weights=[[0, 0.8, 0, 0], [0, 0, 0.6, 0], [0, 0, 0, 0], [0, 0, 0, 0]],
            seed=[0.9, 0.3, 0.2, 0.05])
    if suite in {"all", "gates"}:
        ids = ["A", "B", "C", "D", "E"]
        w = np.zeros((5, 5))
        w[0, 1], w[0, 3], w[1, 2], w[3, 4] = 0.5, 0.5, 1, 1
        for kernel in ("row", "floor", "leak"):
            for inhibition in (0, 0.15, 0.5):
                add(f"B1/{kernel}/{inhibition}", "independent", node_ids=ids, weights=w,
                    seed=[1, 0, 0, 0, 0], kernel=kernel, inhibition=inhibition)
            for gate in (1, 0.2, 0):
                for mode in ("finite", "restart"):
                    add(f"B2/{kernel}/{mode}/{gate}", "gates", fixture="B2", node_ids=ids,
                        weights=w, seed=[1, 0, 0, 0, 0], gates=[1, 1, 1, gate, 1],
                        gate_value=gate, kernel=kernel, mode=mode, target="E")
            for label, seed, gates in [("closed", [1, 0, 0, 0, 0], [0] * 5),
                                       ("zero", [0] * 5, [1] * 5)]:
                for mode in ("finite", "restart"):
                    add(f"Bboundary/{label}/{kernel}/{mode}", "gates", fixture=label, node_ids=ids,
                        weights=w, seed=seed, gates=gates, kernel=kernel, mode=mode, target="E")
        for mode in ("finite", "restart"):
            for gate in (0, 0.2, 1):
                add(f"Bcycle/{mode}/{gate}", "gates", fixture="cycle", node_ids=["A", "B"],
                    weights=[[0, 1], [1, 0]], seed=[1, 0], gates=[1, gate], kernel="row", mode=mode)
    if suite in {"all", "hopfield"}:
        fixtures = {
            "C1": [20, -10, 24, 28], "C2": [0, 20, 22, 24], "C3": [0] + [24] * 8,
            "C4": [-20, 20], "C5": [0, 0], "C6": [-20, 20], "C7": [0, 180],
            "C8single": [20], "C8empty": [],
        }
        for fixture, angles in fixtures.items():
            radians = np.deg2rad(angles)
            x = np.column_stack((np.cos(radians), np.sin(radians)))
            q0 = [1, 0]
            if fixture == "C7":
                x, q0 = np.array([[1, 0], [-1, 0]]), [0, 1]
            ids = [f"n{i:02}" for i in range(len(x))]
            target = "absent" if fixture in {"C6", "C8empty"} else (None if fixture == "C4" else "n00")
            common = dict(fixture=fixture, angles=angles, matrix=x, query=q0, node_ids=ids, target=target)
            for beta in (2, 4, 10):
                for steps in (0, 1, 3):
                    for mode, rho in [("standard", 0), ("normalized", 0), ("residual", 0.3),
                                      ("residual", 0.7)]:
                        add(f"{fixture}/{beta}/{steps}/{mode}/{rho}", "hopfield", **common,
                            beta=beta, steps=steps, mode=mode, rho=rho)
            add(f"compat/{fixture}", "compatibility", **common, beta=10, rho=0.7, steps=3,
                mode="residual", epsilon=1e-4, max_drift=0.2)
        add("compat/undefined", "compatibility", matrix=[[1, 0], [-1, 0]], query=[0, 1],
            node_ids=["A", "B"], target=None, beta=10, rho=0, steps=3, mode="residual",
            epsilon=1e-4, max_drift=0.2)
        add("compat/drift", "compatibility", matrix=[[0, 1]], query=[1, 0], node_ids=["A"],
            target="A", beta=10, rho=0, steps=3, mode="residual", epsilon=1e-4, max_drift=0.01)
    return _plain({"schema_version": 1, "experiment_version": VERSION, "suite": suite,
                   "precision": "float64", "atol": ATOL, "rtol": RTOL,
                   "finite": {"rounds": 3, "retention": 0.5, "transmission": 0.8},
                   "restart": {"restart": 0.35, "transmission": 0.65,
                               "tolerance": 1e-12, "max_steps": 1000}, "cases": cases})


def run_case(case):
    """Execute saved numeric inputs. Product imports are local compatibility oracles only."""
    kind = case["kind"]
    if kind in {"hopfield", "compatibility"}:
        matrix = np.asarray(case["matrix"], dtype=np.float64)
        if matrix.shape == (0,):
            matrix = matrix.reshape((0, len(case["query"])))
        args = {key: case[key] for key in ("query", "node_ids", "target", "mode", "beta", "rho", "steps")}
        if kind == "compatibility":
            args.update(epsilon=case["epsilon"], max_drift=case["max_drift"])
        result = simulate_hopfield(matrix, **args)
        if kind == "compatibility":
            from ame.associative_math import address_candidates

            old = address_candidates(case["node_ids"], matrix, case["query"], beta=case["beta"],
                                     rho=case["rho"], max_steps=case["steps"], epsilon=case["epsilon"],
                                     max_drift=case["max_drift"])
            result["current"] = {"weights": old.weights, "iterations": old.iterations,
                                 "stop_reason": old.stop_reason}
    elif kind == "legacy":
        from ame.associative_math import ProjectedEdge, propagate

        w = np.asarray(case["weights"])
        ids = case["node_ids"]
        edges = [ProjectedEdge(ids[i], ids[j], "fixture", w[i, j], w[i, j])
                 for i, j in zip(*np.nonzero(w), strict=True)]
        old = propagate(ids, edges, dict(zip(ids, case["seed"], strict=True)), with_paths=False)
        result = {"raw": simulate_propagation(w, case["seed"], node_ids=ids),
                  "row": simulate_propagation(build_kernel(w, "row")["kernel"], case["seed"], node_ids=ids),
                  "current_states": old.states, "current_cumulative": old.linear_energy,
                  "current_rank_scores": old.propagated_energy,
                  "current_nonlinear": old.nonlinear_activation,
                  "reference_nonlinear": simulate_independent_branches(w, case["seed"], node_ids=ids)}
    elif kind in {"weights", "gates", "independent"}:
        kernel = build_kernel(case["weights"], case["kernel"], case.get("epsilon", 0))
        if kind == "independent":
            result = {**kernel, **simulate_independent_branches(kernel["kernel"], case["seed"],
                      inhibition=case["inhibition"], node_ids=case["node_ids"])}
        else:
            result = {**kernel, **simulate_propagation(kernel["kernel"], case["seed"], mode=case["mode"],
                      gates=case.get("gates"), node_ids=case["node_ids"], target=case.get("target"))}
        if kind == "weights":
            before = build_kernel(case["baseline_weights"], case["kernel"], case.get("epsilon", 0))
            result["baseline_kernel"] = before
            result["delta_kernel_entrywise_l1"] = float(np.abs(kernel["kernel"] - before["kernel"]).sum())
            baseline = simulate_propagation(before["kernel"], case["seed"], mode=case["mode"],
                                            node_ids=case["node_ids"], target=case.get("target"))
            result["comparison"] = {
                "final_delta": result["final"] - baseline["final"],
                "cumulative_delta": result["cumulative"] - baseline["cumulative"],
                "rank_scores_delta": result["rank_scores"] - baseline["rank_scores"],
                "order_changed": result["ranking"]["order"] != baseline["ranking"]["order"],
                "target_rank_before": baseline["ranking"]["target_rank"],
                "target_rank_after": result["ranking"]["target_rank"],
            }
    else:
        raise ValueError("invalid_case_kind")
    return _plain({"id": case["id"], "input": case, "result": result})


def evaluate_checks(runs):
    """Assertions are named and retain actual/expected values for independent review."""
    checks = []
    by_id = {r["id"]: r for r in runs}

    def close(name, actual, expected, atol=ATOL, rtol=RTOL):
        a, e = np.asarray(actual, dtype=float), np.asarray(expected, dtype=float)
        same_shape = a.shape == e.shape
        error = float(np.max(np.abs(a - e), initial=0)) if same_shape else None
        checks.append({"name": name, "actual": actual, "expected": expected,
                       "max_abs_error": error, "atol": atol, "rtol": rtol,
                       "passed": bool(same_shape and np.allclose(a, e, atol=atol, rtol=rtol))})

    def truth(name, actual):
        checks.append({"name": name, "actual": bool(actual), "expected": True, "passed": bool(actual)})

    def graph_checks(name, result, seed, k, gates=None):
        s, k = np.asarray(seed), np.asarray(k)
        gates = np.ones(len(s)) if gates is None else np.asarray(gates)
        states = np.asarray(result["states"])
        truth(name + "/nonnegative", (states >= 0).all())
        close(name + "/independent_oracle", result["final"], result["oracle_final"])
        if result["mode"] == "finite":
            close(name + "/matrix_powers", states, result["oracle_states"])
            bound = s.sum() * 1.3 ** np.arange(len(states))
            truth(name + "/finite_mass_bound", (states.sum(axis=1) <= bound + ATOL).all())
            close(name + "/ranking_seed_removal", result["rank_scores"],
                  np.maximum(0, states.sum(axis=0) - sum(0.5**t for t in range(len(states))) * s))
        else:
            truth(name + "/converged", result["stop_reason"] == "converged")
            truth(name + "/l1_contraction", np.max(0.65 * gates * k.sum(axis=1), initial=0) <= 0.65 + ATOL)
            close(name + "/fixed_point_residual", states[-1], 0.35 * s + 0.65 * k.T @ (gates * states[-1]))
            truth(name + "/restart_mass_bound", (states.sum(axis=1) <= s.sum() + ATOL).all())
        # Independent reachability closure of the effective directed graph.
        reachable = s > 0
        for _ in range(len(s)):
            reachable |= ((k * gates[:, None])[reachable] > 0).any(axis=0)
        close(name + "/unreachable_zero", states[:, ~reachable], np.zeros_like(states[:, ~reachable]))
        flows = np.asarray(result["edge_flows"])
        factor = 0.8 if result["mode"] == "finite" else 0.65
        for t, flow in enumerate(flows):
            close(name + f"/flow/{t}", flow, factor * (gates * states[t])[:, None] * k)

    for run in runs:
        name, c, r = run["id"], run["input"], run["result"]
        kind = c["kind"]
        if kind in {"weights", "gates", "independent"}:
            w, k = np.asarray(c["weights"]), np.asarray(r["kernel"])
            close(name + "/row_accounting", np.asarray(r["continuation"]) + r["untransmitted"],
                  np.ones(len(w)))
            truth(name + "/substochastic", (k.sum(axis=1) <= 1 + ATOL).all())
            close(name + "/zero_rows", k[w.sum(axis=1) == 0], np.zeros_like(k[w.sum(axis=1) == 0]))
            linear = r["linear"] if kind == "independent" else r
            graph_checks(name, linear, c["seed"], k, c.get("gates"))
            if kind == "weights":
                baseline = r["baseline_kernel"]
                variant, kernel = c["variant"], c["kernel"]
                scaling = variant in {"row_half", "row_tenth", "row_75"}
                if kernel == "row" and not c.get("epsilon") and (scaling or c["fixture"] == "A1"):
                    close(name + "/row_scale_invariance", k, baseline["kernel"])
                    close(name + "/state_invariance", r["comparison"]["final_delta"], np.zeros(len(k)))
                if kernel == "floor" and c["fixture"] == "A3" and variant == "row_75":
                    close(name + "/floor_above_one_invariance", k, baseline["kernel"])
                if kernel == "floor" and c["fixture"] == "A1" and variant == "edge_99":
                    close(name + "/floor_preserves_weak_absolute_weight", k[0, 1], 0.99)
                if kernel == "leak" and scaling:
                    truth(name + "/leak_decay_reduces_continuation", r["continuation"][0] < baseline["continuation"][0])
                if c["fixture"] == "Aepsilon" and variant == "row_half":
                    truth(name + "/epsilon_breaks_exact_invariance", r["delta_kernel_entrywise_l1"] > 0)
            if kind == "gates" and c["fixture"] in {"zero", "closed"}:
                s = np.asarray(c["seed"])
                expected = s * (0.5**3 if c["mode"] == "finite" else 0.35)
                close(name + "/boundary_final", r["final"], expected)
        elif kind in {"hopfield", "compatibility"}:
            traj = r["trajectory"]
            n = len(c["node_ids"])
            for t, snap in enumerate(traj):
                close(name + f"/p_sum/{t}", sum(snap["p"]), 1 if n else 0)
                truth(name + f"/p_nonnegative/{t}", all(p >= 0 for p in snap["p"]))
                if c["mode"] != "standard":
                    close(name + f"/unit_query/{t}", snap["norm"], 1)
            if n and c["mode"] == "standard":
                energies = np.array([t["energy"] for t in traj])
                truth(name + "/standard_energy_nonincrease", (np.diff(energies) <= ATOL).all())
            if c["target"] not in c["node_ids"]:
                truth(name + "/target_absent", r["final"]["ranking"]["target_rank"] is None
                      and r["final"]["ranking"]["top1"] == 0 and r["final"]["ranking"]["mrr"] == 0)
            if kind == "compatibility":
                old = r["current"]
                close(name + "/current_weights", r["final"]["p"], old["weights"])
                close(name + "/current_iterations", r["iterations"], old["iterations"])
                expected = "invalid_proposal" if r["stop_reason"] == "undefined_direction" else r["stop_reason"]
                truth(name + "/current_stop_reason", expected == old["stop_reason"])
            elif not c["steps"]:
                close(name + "/zero_steps", r["iterations"], 0)
                close(name + "/zero_steps_baseline", r["final"]["p"], traj[0]["p"])
            if c.get("fixture") == "C7" and c["steps"] and kind == "hopfield":
                if c["mode"] == "standard":
                    truth(name + "/standard_zero_allowed", r["final"]["degenerate"]
                          and r["final"]["angular_drift_degrees"] is None)
                elif c["mode"] == "normalized":
                    truth(name + "/undefined_direction", r["stop_reason"] == "undefined_direction"
                          and r["iterations"] == 0)
        elif kind == "legacy":
            raw, row = np.array(r["raw"]["states"]), np.array(r["row"]["states"])
            close(name + "/original_report_numbers", [raw[1, 1], raw[1, 2], raw[2, 2]], [0.726, 0.244, 0.47048])
            close(name + "/strict_row_numbers", [row[1, 1], row[1, 2], row[2, 2]], [0.87, 0.34, 0.866])
            close(name + "/current_states", raw, r["current_states"])
            close(name + "/current_cumulative", r["raw"]["cumulative"], r["current_cumulative"])
            close(name + "/current_rank_scores", r["raw"]["rank_scores"], r["current_rank_scores"])
            close(name + "/current_nonlinear", r["reference_nonlinear"]["nonlinear_states"][-1], r["current_nonlinear"])

    for kernel in ("row", "floor", "leak"):
        base_id = f"B1/{kernel}/0"
        if base_id in by_id:
            base = by_id[base_id]["result"]
            for strength in (0.15, 0.5):
                other = by_id[f"B1/{kernel}/{strength}"]["result"]
                for key in ("states", "cumulative", "rank_scores"):
                    close(f"B1/{kernel}/{strength}/linear_{key}_unchanged", other["linear"][key], base["linear"][key])
                truth(f"B1/{kernel}/{strength}/nonlinear_changes",
                      not np.allclose(other["nonlinear_states"], base["nonlinear_states"], atol=ATOL, rtol=RTOL))
        for mode in ("finite", "restart"):
            base_id = f"B2/{kernel}/{mode}/1"
            if base_id not in by_id:
                continue
            base = by_id[base_id]["result"]
            for gate in (0.2, 0):
                other = by_id[f"B2/{kernel}/{mode}/{gate}"]["result"]
                for metric in ("final", "cumulative", "rank_scores"):
                    # Restart cumulative is iteration-dependent diagnostic only.
                    if mode == "restart" and metric == "cumulative":
                        continue
                    close(f"B2/{kernel}/{mode}/{gate}/{metric}_E", other[metric][4], gate * base[metric][4])
                    close(f"B2/{kernel}/{mode}/{gate}/{metric}_C", other[metric][2], base[metric][2])
                # Compare aligned steps; restart may terminate at different times.
                for t in range(min(len(other["edge_flows"]), len(base["edge_flows"]))):
                    a, b = np.array(other["edge_flows"][t]), np.array(base["edge_flows"][t])
                    close(f"B2/{kernel}/{mode}/{gate}/incoming_D/{t}", a[:, 3], b[:, 3])
                    close(f"B2/{kernel}/{mode}/{gate}/outgoing_D/{t}", a[3], gate * b[3])
    if any(r["input"]["kind"] == "weights" for r in runs):
        leak = build_kernel([[0, 0.4, 0.1], [0, 0, 0], [0, 0, 0]], "leak")
        close("report_erratum/halved_leak_distribution",
              [leak["kernel"][0, 1], leak["kernel"][0, 2], leak["untransmitted"][0]],
              [4 / 15, 1 / 15, 2 / 3])
    return _plain(checks)


def _report(runs, checks, status):
    failed = [c for c in checks if not c["passed"]]
    lines = ["# AME 数学机制实验报告", "", f"状态：{status}；配置数：{len(runs)}；"
             f"检查：{len(checks) - len(failed)}/{len(checks)} 通过。", "",
             "这些结果只验证公式和指定合成输入的行为，不证明语义检索优势、论文创新性或产品收益。",
             "所有配置保存在 inputs.json；runs.jsonl 保存完整轨迹、边流量和排序；checks.json 保存判据与误差。",
             "重启传播的 cumulative 仅为迭代过程诊断，随停止时刻变化；比较采用稳态 final。", ""]
    if status != "passed":
        lines += ["实验未完整通过，不应据此作最终机制结论。详情见 diagnostics.json 和失败检查。", ""]
        lines += [f"- {c['name']}" for c in failed]
        return "\n".join(lines)
    weights = [r for r in runs if r["input"]["kind"] == "weights"]
    if weights:
        lines += ["## A：边权变换", "",
                  "严格 ROW 对整行正比例缩放不变；单出边从 0.01 增强到 0.99 也不会改变 K。"
                  "因此，不能同时把 ROW 当作纯相对转移概率，又声称统一衰减必然削弱传播。",
                  "FLOOR 在行和低于 1 时保留绝对强度，高于 1 时归一化；A3 的 0.75 倍缩放仍在阈值上方，K 不变。",
                  "LEAK 的衰减会降低继续传递比例，但这只是规定的强度语义，尚未证明它符合真实记忆遗忘。",
                  "加 epsilon=1e-12 的 ROW 不具严格缩放不变性；它作为敏感性实验单独记录。", "",
                  "| 核 | 非基线配置 | 排序分数变化 | 完整顺序变化 | 分数变化但顺序不变 |",
                  "|---|---:|---:|---:|---:|"]
        for kernel in ("row", "floor", "leak"):
            group = [r for r in weights if r["input"]["kernel"] == kernel
                     and r["input"]["variant"] != "baseline" and not r["input"].get("epsilon")]
            changed = [r for r in group if not np.allclose(r["result"]["comparison"]["rank_scores_delta"], 0,
                                                           atol=ATOL, rtol=RTOL)]
            orders = sum(r["result"]["comparison"]["order_changed"] for r in group)
            unchanged = sum(not r["result"]["comparison"]["order_changed"] for r in changed)
            lines.append(f"| {kernel.upper()} | {len(group)} | {len(changed)} | {orders} | {unchanged} |")
        lines += ["", "排序含零分节点并按实际分数、ID 决胜；浮点近似平局另行标注，不能把平局打破当作语义收益。",
                  "原报告示例的 0.726、0.244、0.47048 来自未作严格行归一化的边权；"
                  "严格 ROW 对应 0.87、0.34、0.866。两个公式不能混用。",
                  "新报告算术勘误：出边 [0.8,0.2] 在 b=1 的 LEAK 下为 [0.4,0.1]，泄漏 0.5；"
                  "减半后应为 [0.2666666667,0.0666666667]，泄漏 0.6666666667，"
                  "不是 [0.286,0.071,0.643]。", ""]
    if any(r["input"]["kind"] == "gates" for r in runs):
        lines += ["## B：抑制与传播耦合", "",
                  "当前独立分支结构中，抑制系数 0、0.15、0.5 改变非线性激活，但线性轨迹、累计量与排序分数不变。"
                  "若报告把该抑制解释为已经影响线性传播，论证需要修正。",
                  "固定源节点门控 KᵀDa 能影响后续传递：在指定 DAG 中，g_D=0.2 时 E 为全开值的 20%，"
                  "C 不变，D 入流不变。这个结论依赖该图结构，不能推广为任意有环图的简单比例。",
                  "所有门关闭时，有限轮仍保留 0.5^t s，重启稳态为 0.35s。"
                  "有限轮允许质量暂时增长；重启对固定门控在 L1 范数下收缩，动态门控尚未验证。", ""]
    hop = [r for r in runs if r["input"]["kind"] == "hopfield"]
    if hop:
        lines += ["## C：Hopfield 更新", "",
                  "以下为所有 beta×步数×更新变体的分组汇总，计数只描述这组构造，不是基准胜率。"
                  "C4 对称例仅检查行为；近似平局仍应查阅轨迹。", "",
                  "| 输入 | 配置数 | Top1 优于初始 softmax | 劣于初始 softmax | 未定义方向 |",
                  "|---|---:|---:|---:|---:|"]
        for fixture in sorted({r["input"]["fixture"] for r in hop}):
            group = [r for r in hop if r["input"]["fixture"] == fixture]
            improvements = sum(r["result"]["final"]["ranking"]["top1"] >
                               r["result"]["initial_softmax_baseline"]["top1"] for r in group)
            regressions = sum(r["result"]["final"]["ranking"]["top1"] <
                              r["result"]["initial_softmax_baseline"]["top1"] for r in group)
            undefined = sum(r["result"]["stop_reason"] == "undefined_direction" for r in group)
            lines.append(f"| {fixture} | {len(group)} | {improvements} | {regressions} | {undefined} |")
        lines += ["", "标准更新检查指定能量函数单调不增；NORMALIZED 与 RESIDUAL 没有套用这项保证。"
                  "能量下降不等于目标语义正确。C1/C2 同时提供可能改善和可能退化的构造，"
                  "残差强度会影响两者；重复候选可能改变群体吸引。",
                  "C7 的标准更新允许 q=0，此时方向/角度为 null；归一化更新停止于 undefined_direction。"
                  "候选缺失时目标 rank=null、Top1/MRR=0。",
                  "新报告只给相似度的例子不足以恢复完整向量几何；本实验使用明确二维向量的新构造，"
                  "不声称复现其未给出的向量。兼容性实验另外启用现有产品的收敛与漂移保护。", ""]
    lines += ["## 下一步研究边界", "",
              "先依据任务明确边权代表相对概率还是绝对强度，再选择核与遗忘规则。"
              "固定门控有效只证明可耦合，仍需研究门控信号来源及动态稳定性。",
              "真实语义收益、重复候选的合理处理、检索预算公平性及延迟/成本仍需后续独立数据实验；"
              "本阶段未调用数据库、模型或真实 embedding，未更改产品算法。", ""]
    if failed:
        lines += ["## 失败检查", ""] + [f"- {c['name']}" for c in failed]
    return "\n".join(lines)


def _validate_document(inputs):
    if inputs.get("schema_version") != 1 or inputs.get("experiment_version") != VERSION:
        raise ValueError("unsupported_input_version")
    # Constants are declared and checked; edited replay headers cannot silently be ignored.
    expected = {"precision": "float64", "atol": ATOL, "rtol": RTOL,
                "finite": {"rounds": 3, "retention": 0.5, "transmission": 0.8},
                "restart": {"restart": 0.35, "transmission": 0.65, "tolerance": 1e-12, "max_steps": 1000}}
    if any(inputs.get(key) != value for key, value in expected.items()):
        raise ValueError("unsupported_experiment_constants")
    cases = inputs.get("cases")
    if not isinstance(cases, list) or not cases:
        raise ValueError("missing_cases")
    _ids([c["id"] for c in cases], len(cases))


def run_experiments(output, suite="all", replay=None):
    """Write a fresh run directory, retaining partial artifacts on unexpected failure."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    start = datetime.now(timezone.utc).isoformat()
    runs, checks, diagnostic, inputs = [], [], None, None
    status = "failed"
    try:
        inputs = json.loads(Path(replay).read_text(encoding="utf-8")) if replay else make_inputs(suite)
        (output / "inputs.json").write_text(_json(inputs) + "\n", encoding="utf-8")
        _validate_document(inputs)
        with (output / "runs.jsonl").open("w", encoding="utf-8", newline="\n") as stream:
            for case in inputs["cases"]:
                run = run_case(case)
                stream.write(_json(run) + "\n")
                stream.flush()
                runs.append(run)
        checks = evaluate_checks(runs)
        status = "passed" if all(c["passed"] for c in checks) else "failed"
    except Exception as error:
        diagnostic = {"type": type(error).__name__, "message": str(error),
                      "completed_runs": len(runs), "traceback": traceback.format_exc()}
    if diagnostic is not None or status == "failed":
        diagnostic = diagnostic or {"type": "CheckFailure", "failed_checks": [c["name"] for c in checks if not c["passed"]]}
        (output / "diagnostics.json").write_text(_json(diagnostic) + "\n", encoding="utf-8")
    (output / "runs.jsonl").touch(exist_ok=True)
    (output / "checks.json").write_text(_json(checks) + "\n", encoding="utf-8")
    (output / "report.md").write_text(_report(runs, checks, status), encoding="utf-8")
    root = Path(__file__).resolve().parent.parent
    sources = [Path(__file__), root / "ame/associative_math.py", root / "ame/graph.py",
               root / "docs/ame-math-spec-v2.md"]
    manifest = {"experiment_version": VERSION, "status": status, "started_utc": start,
                "finished_utc": datetime.now(timezone.utc).isoformat(), "python": platform.python_version(),
                "numpy": np.__version__, "platform": platform.platform(), "run_count": len(runs),
                "check_count": len(checks), "failed_check_count": sum(not c["passed"] for c in checks),
                "source_hashes": {str(p.relative_to(root)).replace("\\", "/"): _digest(p.read_bytes())
                                  for p in sources if p.exists()},
                "artifact_hashes": {p.name: _digest(p.read_bytes()) for p in sorted(output.iterdir()) if p.is_file()},
                "replay": replay is not None}
    (output / "manifest.json").write_text(_json(manifest) + "\n", encoding="utf-8")
    return manifest


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--suite", choices=["all", "weights", "gates", "hopfield"], default=None)
    source.add_argument("--replay", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        manifest = run_experiments(args.output, suite=args.suite or "all", replay=args.replay)
    except FileExistsError:
        print(f"Refusing existing output directory: {args.output}", file=sys.stderr)
        return 2
    print(f"{manifest['status']}: {manifest['run_count']} runs, {manifest['check_count']} checks; {args.output}")
    return 0 if manifest["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
