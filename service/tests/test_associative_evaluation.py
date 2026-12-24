from collections import Counter
from concurrent.futures import ThreadPoolExecutor

from ame.associative_evaluation import bootstrap_story_delta, generate_dataset_v2, metrics
from ame.budget import RequestBudget
from ame.domain import ExtractionResult, ProviderError


def test_dataset_has_grouped_splits_qualifiers_and_stable_labels():
    data = generate_dataset_v2()
    assert data == generate_dataset_v2()
    assert len(data["messages"]) == 1000 and len(data["queries"]) == 300
    assert Counter(q["category"] for q in data["queries"]) == {
        "direct": 60,
        "two_hop": 60,
        "three_hop": 40,
        "temporal": 40,
        "unknown": 60,
        "filter": 40,
    }
    splits, apps, labels = {}, {}, set()
    for message in data["messages"]:
        splits.setdefault(message["story"], set()).add(message["split"])
        apps.setdefault(message["user"], set()).add(message["app"])
        labels.update(message["fact_labels"])
        ExtractionResult.model_validate(
            {
                "decision": "KEEP" if message["gold_facts"] else "SKIP",
                "reason_code": "TEST",
                "facts": __import__("json").loads(
                    __import__("json")
                    .dumps(message["gold_facts"])
                    .replace("CURRENT", "00000000-0000-0000-0000-000000000001")
                ),
            }
        )
    assert all(len(v) == 1 for v in splits.values())
    assert all(v == {"chat", "work-agent"} for v in apps.values()) and len(apps) == 4
    for query in data["queries"]:
        assert set(query["required_fact_ids"]) <= labels
    assert sum(m["split"] == "dev" for m in data["messages"]) == 400


def test_budget_is_durable_and_atomic(tmp_path):
    path = tmp_path / "budget.sqlite"
    budget = RequestBudget(path, "run", 10)

    def reserve(_):
        try:
            RequestBudget(path, "run", 10).reserve()
            return True
        except ProviderError:
            return False

    with ThreadPoolExecutor(max_workers=4) as pool:
        assert sum(pool.map(reserve, range(30))) == 10
    assert budget.used == 10


def test_paired_bootstrap_and_unknown_metrics():
    rows = [
        {"story": str(s), "query_id": str(s), "variant": v, "complete": x}
        for s in range(10)
        for v, x in (("I", 1.0), ("H", 0.0))
    ]
    assert bootstrap_story_delta(rows, "I", "H")["ci95"] == [1.0, 1.0]
    assert metrics([], [], ["a"])["recall"] is None


def test_dataset_slot_correction_preserves_approved_smoke_fixture():
    import json
    from pathlib import Path

    from scripts.cloud_mvp_b import smoke_dataset

    updated = generate_dataset_v2()
    assert updated["version"] == "synthetic-v2.1"
    assert all("要求使用的对象" in q["query"] for q in updated["queries"] if q["category"] == "three_hop")
    fixture = Path(__file__).parent / "fixtures" / "mvp-b-cloud-request-plan.json"
    approved = json.loads(fixture.read_text(encoding="utf-8"))
    assert approved["dataset"]["sha256"] == smoke_dataset()["sha256"]
