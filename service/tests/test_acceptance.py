import json
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pytest

from ame.ablation import direct_join_scores
from ame.answers import AnswerSelection, select_claim
from ame.associative_math import ProjectedEdge, propagate, rank_graph_budget
from ame.budget import EvaluationProvider
from ame.config import Settings
from ame.dataset_v22 import generate, validate
from ame.domain import ExtractionResult, ProviderError
from ame.ingestion import prepare_facts


def candidate(text, **overrides):
    source = {
        "id": uuid4(),
        "text": text,
        "role": "user",
        "deleted_at": None,
        "sent_at": datetime.now(timezone.utc),
    }
    fact = {
        "subject": {"name": "我", "kind": "PERSON"},
        "predicate": "purchased",
        "object_literal": "苹果",
        "source_spans": [{"source_id": source["id"], "start": 0, "end": len(text), "quote": text}],
        **overrides,
    }
    extraction = ExtractionResult.model_validate({"decision": "KEEP", "reason_code": "TEST", "facts": [fact]})
    return source, extraction


@pytest.mark.parametrize(
    "text,overrides,error,expected",
    [
        (case["text"], case["candidate"], case["expected_error"], case["expected_facts"])
        for case in json.loads(Path("tests/fixtures/acceptance-cases.json").read_text(encoding="utf-8"))
        if case["category"] == "extraction"
    ],
)
def test_contract_pairs(text, overrides, error, expected):
    source, extraction = candidate(text, **overrides)
    accepted, rejected = prepare_facts(source, [], extraction)
    assert rejected == ([error] if error else [])
    assert bool(accepted) == (error is None)
    if accepted:
        actual = accepted[0].model_dump()
        for key, value in expected[0].items():
            if isinstance(value, dict):
                assert all(actual[key][k] == v for k, v in value.items())
            else:
                assert actual[key] == value
        assert accepted[0].polarity == extraction.facts[0].polarity
        assert accepted[0].modality == extraction.facts[0].modality
        assert accepted[0].speaker == extraction.facts[0].speaker
        assert accepted[0].time_expression == extraction.facts[0].time_expression


def answer_fixture():
    a, b, c, f1, f2 = map(str, [uuid4() for _ in range(5)])

    def item(fid, subject, obj, predicate, name, object_name):
        return {
            "fact": {
                "id": fid,
                "subject_entity_id": subject,
                "object_entity_id": obj,
                "subject_name": name,
                "object_name": object_name,
                "predicate": predicate,
                "polarity": "POSITIVE",
                "modality": "ASSERTED",
                "status": "ACTIVE",
            },
            "provenance_status": "VALID",
            "conflict_status": "CLEAR",
            "source_spans": [{"quote": "synthetic", "role": "SUPPORT"}],
        }

    evidence = [
        item(f1, a, b, "requires", "任务甲", "对象乙"),
        item(f2, b, c, "acceptance_location", "对象乙", "地点丙"),
    ]
    selection = AnswerSelection(
        answer_status="SUPPORTED",
        target_subject=b,
        target_predicate="acceptance_location",
        terminal_fact_id=f2,
        supporting_fact_ids=[f1, f2],
        relation_chain=[f1, f2],
    )
    return selection, evidence


def test_answer_chain_preserves_terminal_subject_and_reported_qualifier():
    selection, evidence = answer_fixture()
    evidence[0]["fact"].update(modality="REPORTED", speaker_name="陈明")
    claim = select_claim(selection, evidence)
    assert "对象乙的验收地点是地点丙" in claim["text"] and "据陈明陈述" in claim["text"]
    assert "任务甲的验收地点" not in claim["text"]
    assert [s["fact_id"] for s in claim["relation_steps"]] == selection.relation_chain
    assert [s["is_terminal"] for s in claim["relation_steps"]] == [False, True]
    assert claim["relation_steps"][0]["object_entity_id"] == claim["relation_steps"][1]["subject_entity_id"]


@pytest.mark.parametrize(
    "failure",
    [
        "subject",
        "predicate",
        "id",
        "duplicate",
        "bridge",
        "negative_bridge",
        "planned_bridge",
        "disputed",
        "deleted",
        "provenance",
        "unresolved",
        "missing_polarity",
        "missing_speaker",
    ],
)
def test_answer_chain_rejections(failure):
    selection, evidence = answer_fixture()
    if failure == "subject":
        selection.target_subject = evidence[0]["fact"]["subject_entity_id"]
    if failure == "predicate":
        selection.target_predicate = "purchased"
    if failure == "id":
        selection.supporting_fact_ids[0] = "missing"
    if failure == "duplicate":
        selection.relation_chain.insert(0, selection.relation_chain[0])
    if failure == "bridge":
        evidence[0]["fact"]["object_entity_id"] = str(uuid4())
    if failure == "negative_bridge":
        evidence[0]["fact"]["polarity"] = "NEGATIVE"
    if failure == "planned_bridge":
        evidence[0]["fact"]["modality"] = "PLANNED"
    if failure == "disputed":
        evidence[0]["conflict_status"] = "DISPUTED"
    if failure == "deleted":
        evidence[0]["fact"]["status"] = "TOMBSTONED"
    if failure == "provenance":
        evidence[0]["source_spans"] = []
    if failure == "unresolved":
        evidence[0]["fact"]["unresolved"] = True
    if failure == "missing_polarity":
        evidence[0]["fact"].pop("polarity")
    if failure == "missing_speaker":
        evidence[0]["fact"]["modality"] = "REPORTED"
    with pytest.raises(ValueError):
        select_claim(selection, evidence)


def test_answer_direct_plan_negative_and_time():
    selection, evidence = answer_fixture()
    selection.relation_chain = selection.supporting_fact_ids = [selection.terminal_fact_id]
    evidence[-1]["fact"].update(polarity="NEGATIVE", modality="PLANNED", time_expression="明天")
    text = select_claim(selection, evidence)["text"]
    assert all(x in text for x in ("否定主张", "计划", "明天"))


def test_negative_answer_preserves_source_scope_and_requires_support():
    selection, evidence = answer_fixture()
    selection.relation_chain = selection.supporting_fact_ids = [selection.terminal_fact_id]
    evidence[-1]["fact"].update(polarity="NEGATIVE")
    evidence[-1]["source_spans"] = [
        {"role": "SUPPORT", "quote": "昨天对象乙没有在地点丙验收。"},
        {"role": "CONTEXT", "quote": "无关内容"},
    ]
    text = select_claim(selection, evidence)["text"]
    assert "昨天对象乙没有在地点丙验收。" in text
    assert "无关内容" not in text and "对象乙的验收地点是" not in text
    evidence[-1]["source_spans"][0]["role"] = "CONTEXT"
    with pytest.raises(ValueError, match="negative_support_scope_missing"):
        select_claim(selection, evidence)


def test_graph_only_recovery_and_direct_join_is_one_hop():
    base = [f"b{i:02}" for i in range(30)]
    edges = [
        ProjectedEdge(base[0], "bridge", "SHARED_ENTITY", 0.55, 0.55),
        ProjectedEdge("bridge", "target", "SHARED_ENTITY", 0.55, 0.55),
    ]
    direct = direct_join_scores(base, {base[0]: 1}, edges)
    assert set(direct) == {"bridge"}
    ids = base + ["bridge", "target", "disconnected"]
    output = propagate(ids, edges, {base[0]: 1})
    energy = dict(zip(ids, output.propagated_energy, strict=True))
    selected = rank_graph_budget(base, energy)
    assert "target" in selected and "bridge" in selected and len(selected) == 20
    assert energy["disconnected"] == 0
    without_bridge = propagate(base + ["target"], [], {base[0]: 1})
    assert without_bridge.propagated_energy[-1] == 0


def test_v22_typed_gold_and_visible_budget():
    data = generate()
    assert data == generate() and len(data["messages"]) == 1000 and len(data["queries"]) == 300
    assert min(validate(data)["current_facts_per_user"].values()) >= 100
    assert all(f["predicate"] != "decision" for m in data["messages"] for f in m["gold_facts"])


@pytest.mark.parametrize("mutation", ["time", "scope", "label", "split", "span", "chain"])
def test_dataset_validation_rejects_broken_gold(mutation):
    data = generate()
    if mutation == "time":
        next(q for q in data["queries"] if q["category"] == "temporal")["as_of"] = "2026-11-07T12:00:00+00:00"
    if mutation == "scope":
        next(q for q in data["queries"] if q["main_retrieval"])["user"] = 99
    if mutation == "label":
        data["queries"][0]["acceptable_supporting_fact_ids"].append("missing")
    if mutation == "split":
        data["queries"][0]["split"] = "invalid"
    if mutation == "span":
        data["messages"][0]["gold_facts"][0]["source_spans"][0]["end"] += 1
    if mutation == "chain":
        next(q for q in data["queries"] if q["category"] == "three_hop")["expected_relation_chain"].reverse()
    with pytest.raises(AssertionError):
        validate(data)


@pytest.mark.integration
def test_pronoun_requires_one_grounded_antecedent(integration):
    from ame.domain import Mention
    from ame.entities import resolve_entity

    db, scope, *_ = integration
    source = {"role": "user", "project_id": "p", "conversation_id": "c"}
    with db.transaction(scope) as repo:
        chen, _ = resolve_entity(repo, Mention(name="陈明", kind="PERSON"), source)
        resolve_entity(repo, Mention(name="李华", kind="PERSON"), source)
        pronoun = Mention(name="他", kind="PERSON", antecedent="陈明")
        assert resolve_entity(repo, pronoun, source, ["陈明到场。"]) == (chen, False)
        for context in (["陈明和李华到场。"], [], ["李华到场。"]):
            resolved, unresolved = resolve_entity(repo, pronoun, source, context)
            assert unresolved and resolved != chen


@pytest.mark.integration
@pytest.mark.parametrize("ambiguous", [False, True])
def test_resolved_entity_text_precedes_embedding_and_uses_full_context(integration, ambiguous):
    from ame.domain import Mention, MessageRequest
    from ame.entities import resolve_entity
    from ame.ingestion import submit_message
    from ame.providers import Provider
    from ame.worker import Worker

    db, scope, *_ = integration
    prior_text = "陈明和李华都在场。" if ambiguous else "陈明在场。"
    prior = submit_message(
        db,
        scope,
        MessageRequest(
            external_message_id="prior",
            conversation_id="c",
            project_id="p",
            role="user",
            text=prior_text,
            sent_at=datetime.now(timezone.utc),
        ),
    )
    with db.transaction(scope) as repo:
        repo.execute("UPDATE job SET status='SUCCEEDED' WHERE id=:id", id=prior["job_id"])
        for name in ("陈明", "李华"):
            resolve_entity(repo, Mention(name=name, kind="PERSON"), {"role": "user", "project_id": "p"})

    class Fixed(Provider):
        embedded = []

        def extract(self, current, context):
            _, result = candidate(
                current["text"], subject={"name": "他", "kind": "PERSON", "antecedent": "陈明"}
            )
            result.facts[0].source_spans[0].source_id = current["id"]
            from ame.domain import Span

            # A model cannot conceal the second person by citing only the first name.
            result.facts[0].source_spans.append(
                Span(source_id=prior["source_id"], start=0, end=2, quote="陈明", role="CONTEXT")
            )
            return result

        def embed(self, texts):
            self.embedded.extend(texts)
            return super().embed(texts)

    current = submit_message(
        db,
        scope,
        MessageRequest(
            external_message_id="current",
            conversation_id="c",
            project_id="p",
            role="user",
            text="他购买了苹果。",
            sent_at=datetime.now(timezone.utc),
        ),
    )
    provider = Fixed(db.settings)
    Worker(db, provider).run_once(scope)
    with db.transaction(scope) as repo:
        stored = repo.one(
            "SELECT n.canonical_text,f.unresolved FROM memory_node n JOIN atomic_fact f USING(id) WHERE n.source_id=:id",
            id=current["source_id"],
        )
    assert stored["unresolved"] is ambiguous
    assert stored["canonical_text"] == provider.embedded[0]
    assert ("主体=他" if ambiguous else "主体=陈明") in provider.embedded[0]


def test_performance_resume_cannot_mix_configuration():
    from scripts.acceptance_performance import validate_resume

    profile = {"samples": 200, "warmup": 20, "embedding_id": "frozen"}
    report = {
        "input_profile": profile,
        "samples": 200,
        "warmup": 20,
        "measurements": {"one": {"rows": [{}] * 200}},
    }
    validate_resume(report, profile)
    with pytest.raises(ValueError, match="input/config mismatch"):
        validate_resume(report, {**profile, "embedding_id": "changed"})
    report["measurements"]["one"]["rows"].pop()
    with pytest.raises(ValueError, match="incomplete performance"):
        validate_resume(report, profile)


def test_ablation_requires_frozen_interpreter_hash_order(monkeypatch):
    from scripts.acceptance_benchmark import replay_environment

    monkeypatch.delenv("PYTHONHASHSEED", raising=False)
    with pytest.raises(ValueError, match="PYTHONHASHSEED=0"):
        replay_environment()
    monkeypatch.setenv("PYTHONHASHSEED", "0")
    assert replay_environment()["python_hash_seed"] == "0"


@pytest.mark.integration
def test_interrupted_evaluation_resumes_only_unfinished_answers(integration, tmp_path, monkeypatch):
    from ame.ablation import digest
    from ame.associative_evaluation import run_associative_benchmark

    db, *_ = integration
    data = generate()
    data["messages"] = data["messages"][:1]
    query = next(q for q in data["queries"] if q["category"] == "direct")
    data["queries"] = [{**query, "id": "q1"}, {**query, "id": "q2", "query": "第二个问题"}]
    data["sha256"] = digest({k: v for k, v in data.items() if k != "sha256"})
    calls = []

    def answer(self, question, evidence):
        calls.append(question)
        if len(calls) == 2:
            raise ProviderError("simulated_timeout", transient=True)
        return {"text": "固定响应", "claims": [], "mode": "offline"}

    monkeypatch.setattr(EvaluationProvider, "answer", answer)
    output = tmp_path / "interrupted.json"
    first = run_associative_benchmark(
        db.settings, data, output, lanes=("gold",), variants=("I",), answers=True
    )
    assert first["status"] == "stopped" and len(calls) == 2
    second = run_associative_benchmark(
        db.settings, data, output, lanes=("gold",), variants=("I",), answers=True, resume=True
    )
    assert second["status"] == "complete" and len(calls) == 3
    assert len(second["lanes"]["gold"]["rows"]) == 2
    assert len(second["lanes"]["gold"]["answers_for_review"]) == 2
    changed = db.settings.model_copy(update={"llm_model": "different-model"})
    with pytest.raises(ValueError, match="resume dataset/model mismatch"):
        run_associative_benchmark(
            changed, data, output, lanes=("gold",), variants=("I",), answers=True, resume=True
        )


def test_entity_object_labels_do_not_match_literal_or_other_entity():
    from ame.associative_evaluation import fingerprint

    base = {"predicate": "requires", "subject": {"name": "任务甲"}}
    entity = {**base, "object_entity": {"name": "设备乙", "kind": "CONCEPT"}}
    assert fingerprint(entity) != fingerprint({**base, "object_literal": "设备乙"})
    assert fingerprint(entity) != fingerprint({**base, "object_entity": {"name": "设备丙"}})


def test_server_self_anchor_precedes_contract_type_check():
    source, extraction = candidate("我购买了苹果。", subject={"name": "我"})
    accepted, rejected = prepare_facts(source, [], extraction)
    assert not rejected and accepted[0].subject.kind == "PERSON"


def test_assistant_skip_remains_skip_but_cannot_support_invented_fact():
    source, extraction = candidate("你购买了火龙果。")
    source["role"] = "assistant"
    assert prepare_facts(source, [], extraction) == ([], ["assistant_not_personal_evidence"])
    skipped = ExtractionResult(decision="SKIP", reason_code="CONTEXT_ONLY_OR_EMPTY")
    assert prepare_facts(source, [], skipped) == ([], [])


def test_cache_only_cannot_fetch_missing_vectors(tmp_path, monkeypatch):
    settings = Settings(provider="offline", _env_file=None)
    writer = EvaluationProvider(settings, tmp_path / "cache.sqlite")
    expected = writer.embed(["present"])
    p = EvaluationProvider(settings, tmp_path / "cache.sqlite", cache_only=True)
    assert p.embed(["present"]) == expected
    with pytest.raises(ProviderError, match="embedding_cache_miss"):
        p.embed(["missing"])
    with pytest.raises(ProviderError, match="cache_only_no_requests"):
        p._post("x", "x", "x", {})


@pytest.mark.integration
def test_contract_worker_rejects_all_with_explicit_reason(integration):
    from ame.domain import MessageRequest
    from ame.ingestion import submit_message
    from ame.providers import Provider
    from ame.worker import Worker

    db, scope, *_ = integration
    source, extraction = candidate("任务要求使用灯塔。", predicate="task_status", object_literal="使用灯塔")

    class Fixed(Provider):
        def extract(self, current, context):
            extraction.facts[0].source_spans[0].source_id = current["id"]
            return extraction

    result = submit_message(
        db,
        scope,
        MessageRequest(
            external_message_id="rejected",
            conversation_id="c",
            text=source["text"],
            role="user",
            sent_at=source["sent_at"],
        ),
    )
    Worker(db, Fixed(db.settings)).run_once(scope)
    with db.transaction(scope) as repo:
        job = repo.one("SELECT * FROM job WHERE id=:id", id=result["job_id"])
    assert job["result"]["decision"] == "REJECTED"
    assert job["result"]["reason_code"] == "ALL_CANDIDATES_REJECTED"


@pytest.mark.integration
def test_shared_inputs_fixed_graph_and_legacy_parity(integration):
    from test_associative_integration import FixtureProvider, submit

    from ame.ablation import evaluate_controls
    from ame.associative import retrieve_associative
    from ame.domain import RecallRequest
    from ame.worker import Worker

    db, a, b, *_ = integration
    p = FixtureProvider(db.settings)
    w = Worker(db, p)
    submit(db, a, w, "锚点连接桥梁甲")
    submit(db, a, w, "桥梁甲通向桥梁乙")
    submit(db, a, w, "桥梁乙找到终点")
    request = RecallRequest(query="锚点", mode="associative_hopfield", project_id="p", explain=True)
    controls, _ = evaluate_controls(db, a, p, request)
    assert len({r["input_sha256"] for r in controls.values()}) == 1
    assert controls["FIXED0"]["graph_sha256"] == controls["FIXED3"]["graph_sha256"]
    for key in "EFGHIJ":
        old = retrieve_associative(db, a, p, request, variant=key)
        assert controls[key]["selected_ids"] == [e["fact"]["id"] for e in old["evidence"]]
    other, _ = evaluate_controls(db, b, p, request)
    assert all(not r["selected_ids"] for r in other.values())


@pytest.mark.integration
def test_retracted_bridge_no_longer_propagates(integration):
    from test_associative_integration import FixtureProvider, submit

    from ame.associative import load_visible
    from ame.domain import MessageRequest, RecallRequest
    from ame.graph import load_local_graph
    from ame.ingestion import submit_message
    from ame.worker import Worker

    db, scope, *_ = integration
    provider = FixtureProvider(db.settings)
    worker = Worker(db, provider)
    _, first = submit(db, scope, worker, "锚点连接桥梁甲")
    _, bridge = submit(db, scope, worker, "桥梁甲通向桥梁乙")
    _, last = submit(db, scope, worker, "桥梁乙找到终点")
    request = RecallRequest(query="锚点", project_id="p")
    with db.transaction(scope) as repo:
        facts, _ = load_visible(repo, request)
        graph = load_local_graph(repo, facts, [first], {first: 1})
        assert last in graph.fact_ids
    submit_message(
        db,
        scope,
        MessageRequest(
            external_message_id="retract-bridge",
            conversation_id="c",
            project_id="p",
            role="user",
            text="纠正为独立桥梁丙。",
            sent_at=datetime.now(timezone.utc),
        ),
        correction={
            "target_id": str(bridge),
            "expected_version": 1,
            "kind": "RETRACTION",
            "effective_at": datetime.now(timezone.utc).isoformat(),
        },
    )
    worker.run_once(scope)
    with db.transaction(scope) as repo:
        facts, _ = load_visible(repo, request)
        assert bridge not in facts and last in facts
        graph = load_local_graph(repo, facts, [first], {first: 1})
        assert graph.fact_ids == [first] and graph.edges == []
