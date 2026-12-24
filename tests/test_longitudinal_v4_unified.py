import json
import re

import pytest

from ame import longitudinal_v4_llm as qa
from ame import longitudinal_v4_unified as u


def test_guard():
    for event, args in [("socket.connect", ()), ("open", ("dir/.env.cloud",)), ("subprocess.Popen", ())]:
        with pytest.raises(PermissionError):
            u.guard(event, args)


def test_expiry_and_historical_move():
    s = u.WindowedAbelianState(2, sign_only=False)
    s.add("a", 0, 0, 0.25)
    s.add("b", 0, 1, 0.5)
    s.move("a", 1, 2)
    assert s.raw_sum(1, 2) == u.Q_SCALE // 4
    ops = s.remove("a", 3)
    assert ops == dict(lookup_steps=1, evicted_expired=1, active_subtractions=0)
    assert s.raw_sum(1, 3) == 0 and s.raw_sum(0, 3) == u.Q_SCALE // 2
    assert s.remove("b", 3)["active_subtractions"] == 1
    assert not s.totals(4)


def test_index_ties_and_skips():
    rows = [u.Record(0, True, i, 7, 0) for i in range(3)] + [u.Record(0, False, 0, 8, 1)]
    eng = u.IndexedDisambiguator(rows)
    assert eng.bindings == {3: 2}
    for i in (2, 1, 0):
        stats = eng.retract(i)
        assert stats["checks_including_tombstones"] == min(4 - i, 3)
        assert stats["checks_live"] == int(i > 0)
        assert (eng.bindings, eng.sums) == u.genesis(rows, set(range(i, 3)))[:2]


def test_three_steps_and_cost():
    for i in range(4):
        r = u.eval_ambiguity_stream(i)
        assert len({s["removed"] for s in r["steps"]}) == 3
        for s in r["steps"]:
            assert all(s[m]["joint"] and not s[m]["error"] for m in ("indexed", "window_scan"))
            assert s["indexed"]["positions"] <= s["window_scan"]["positions"]
            assert not s["filter"]["positions"]


def test_real_graph_and_records():
    bank, _ = u.load_vector_cache(u.DEFAULT_CACHE)
    bp = u.all_blueprints()[0]
    rep, flt, probes = u.instantiate_cluster(bp, bank)
    assert len(rep.audit) == 3
    for audit in rep.audit:
        assert audit["initial"] not in rep.ids
        assert audit["repaired"] in rep.links[audit["ticket"]]
        assert audit["repaired"] not in flt.links[audit["ticket"]]
    for p in probes:
        r = u.evaluate_probe(rep, flt, p, bank[u.digest_str(p.text)], 0.65)
        assert len(r["rrf_top3_categories"]) == 3
        assert all(r["entry_" + k + "_rank"] >= 1 for k in ("rrf", "dense", "bm25"))
        assert all(re.fullmatch("[0-9a-f]{16}", i) for i in r["records"])
        assert ("original" in r["question"]) == (r["temporal"] == "original")
        assert r["answer"].startswith("lim")


def test_horizon_and_noise():
    h = u.eval_long_horizon_stress()
    assert h["first_overflow_day"] == 20296 and h["bitwise_exact"] and h["weight_exact"]
    n = u.noise_stats(u.all_blueprints())
    assert n["shifted"] == 48 and n["recent_n"] == 648


def test_scoring_denominators():
    def run(complete, raw):
        return qa.score(dict(complete=complete, target="lim0"), raw, dict(records=[dict(doc_id="ab")]))

    good = json.dumps(dict(status="SUPPORTED", answer="lim0", cited_fact_ids=["ab", "bad"]))
    bad = good.replace("lim0", "lim1")
    abstain = json.dumps(dict(status="INSUFFICIENT", answer=None, cited_fact_ids=[]))
    assert qa.metrics([run(True, good)])["rule_fmr"]["rate"] is None
    assert qa.metrics([run(False, abstain)])["invalid_item"]["rate"] is None
    m = qa.metrics([run(True, good), run(False, bad), run(False, abstain), run(False, "?"), run(False, good)])
    assert m["accuracy"]["rate"] == 0.4 and m["precision"]["rate"] == 2 / 3
    assert m["abstention"]["rate"] == m["rule_fmr"]["rate"] == 0.25
    assert m["unsupported"]["rate"] == 0.5 and m["parse_error"]["rate"] == 0.2
    assert m["invalid_case"]["num"] == 3 and m["invalid_item"]["den"] == 6
    assert m["human_fmr"] is None


def test_identity_and_schema():
    assert qa.identity("p", {"a": 1, "b": 2}) == qa.identity("p", {"b": 2, "a": 1})
    assert qa.identity("q", {}) != qa.identity("p", {})
    assert not qa.parse_answer(
        '{"answer":null,"status":"INSUFFICIENT","status":"SUPPORTED","cited_fact_ids":[]}'
    )
    assert not qa.parse_answer('{"answer":"","status":"SUPPORTED","cited_fact_ids":[]}')
