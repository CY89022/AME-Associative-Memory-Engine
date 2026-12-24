import numpy as np
import pytest

from ame.associative_math import (
    ProjectedEdge,
    address_candidates,
    propagate,
    rank_associative,
    rank_graph_budget,
)
from ame.cues import decompose_query, model_cues
from ame.providers import validate_extraction


def edge(a, b, w):
    return ProjectedEdge(a, b, "TEST", w, w)


def test_report_example_and_dense_reference():
    ids = list("ABCD")
    edges = [edge("A", "B", 0.8), edge("B", "C", 0.6)]
    seeds = dict(zip(ids, [0.9, 0.3, 0.2, 0.05], strict=True))
    result = propagate(ids, edges, seeds)
    assert result.states[1][1] == pytest.approx(0.726)
    assert result.states[1][2] == pytest.approx(0.244)
    assert result.states[2][2] == pytest.approx(0.47048)
    matrix = np.eye(4) * 0.5
    matrix[1, 0] = 0.8 * 0.8
    matrix[2, 1] = 0.8 * 0.6
    state = np.array(list(seeds.values()))
    total = state.copy()
    for _ in range(3):
        state = matrix @ state
        total += state
    np.testing.assert_allclose(total, result.linear_energy)
    assert result.propagated_energy[3] == pytest.approx(0)
    reordered = propagate(ids[::-1], edges, seeds)
    np.testing.assert_allclose(reordered.linear_energy[::-1], total)


def test_zero_disconnected_cycle_and_weak_edge():
    result = propagate(["a", "b", "c"], [edge("a", "b", 0.1)], {"a": 1})
    assert result.states[1][1] == pytest.approx(0.08)
    assert result.linear_energy[2] == 0
    assert result.nonlinear_activation[2] == 0
    cycle = propagate(["a", "b"], [edge("a", "b", 1), edge("b", "a", 1)], {"a": 1})
    assert cycle.linear_energy.sum() == pytest.approx(6.187)
    assert any(p["cycle"] for entries in cycle.representative_paths.values() for p in entries)
    with pytest.raises(ValueError):
        propagate(["a", "b"], [edge("a", "b", 2)], {"a": 1})


def test_hopfield_monotonic_softmax_and_boundaries():
    matrix = np.array([[1.0, 0], [0.6, 0.8], [0, 1], [-1, 0]])
    result = address_candidates(list("abcd"), matrix, [1, 0], max_steps=0)
    assert np.argsort(-result.weights).tolist() == np.argsort(-(matrix @ [1, 0])).tolist()
    result = address_candidates(list("abcd"), matrix, [1, 0])
    assert result.query_drift <= 0.2
    assert result.weights.sum() == pytest.approx(1)
    assert address_candidates([], [], [1, 0]).stop_reason == "empty"
    assert address_candidates(["a"], [[1, 0]], [1, 0]).weights[0] == 1
    equal = address_candidates(["a", "b"], [[1, 0], [1, 0]], [0, 1])
    np.testing.assert_allclose(equal.weights, [0.5, 0.5])
    drift = address_candidates(["a"], [[0, 1]], [1, 0], rho=0, max_drift=0.01)
    assert drift.stop_reason == "drift_guard" and drift.iterations == 0
    with pytest.raises(ValueError):
        address_candidates(["a"], [[float("nan"), 0]], [1, 0])


def test_cues_are_spans_and_diagnostics_are_safe():
    query = "我没有在青禾水果店买苹果"
    entities = [
        {"id": "a", "name": "青禾水果店", "aliases": []},
        {"id": "b", "name": "水果店", "aliases": []},
    ]
    cues = decompose_query(query, entities, {"f": {"苹果": 1}})
    assert cues[0].text == query
    assert len(cues) <= 4 and cues[1].text == "青禾水果店"
    for cue in cues:
        a, b = cue.query_spans[0]
        assert query[a:b] == cue.text
    with pytest.raises(ValueError):
        model_cues(query, {"cues": [{"text": "香蕉", "start": 0, "end": 2}]})
    _, errors = validate_extraction({"private raw secret": "also private"})
    assert "private" not in str(errors)
    assert any("<unknown>" in e["field_path"] for e in errors)


def test_formula_limits_graph_only_promotion():
    # This is an explicit limitation of the specified .8/.2 RRF, not an invented quality gain.
    base = [str(i) for i in range(300)]
    ids, _ = rank_associative(base, {"graph-only": 1})
    assert "graph-only" not in ids[:20]
    allocated = rank_graph_budget(base, {"graph-only": 1})
    assert "graph-only" in allocated and len(allocated) == 20
    assert allocated[:15] == base[:15]
    assert rank_graph_budget(base, {}) == base[:20]
    assert rank_graph_budget([], {"only": 0.5}) == ["only"]


def test_graph_quota_does_not_expand_when_base_pool_is_small():
    base = ["base-a", "base-b"]
    selected = rank_graph_budget(base, {f"graph-{i:02}": 1 for i in range(40)})
    assert selected[:2] == base
    assert len(selected) == 7  # two available base results plus at most five graph slots
    assert len(rank_graph_budget([], {"graph-only": 1}, limit=1)) == 0
