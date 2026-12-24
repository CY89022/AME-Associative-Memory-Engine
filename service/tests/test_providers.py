from uuid import uuid4

import httpx
import pytest

from ame.config import Settings
from ame.domain import ProviderError
from ame.providers import Provider


def cloud():
    return Provider(
        Settings(
            provider="cloud",
            llm_base_url="https://example.invalid/v1",
            llm_api_key="test",
            llm_model="test",
            embed_base_url="https://example.invalid/v1",
            embed_api_key="test",
            embed_model="test",
            embedding_dimensions=2,
            _env_file=None,
        )
    )


def test_schema_repair_once(monkeypatch):
    p = cloud()
    calls = []

    def chat(prompt, payload):
        calls.append(prompt)
        return (
            {"bad": "shape"}
            if len(calls) == 1
            else {"decision": "SKIP", "reason_code": "GREETING", "facts": []}
        )

    monkeypatch.setattr(p, "chat", chat)
    assert p.extract({"text": "你好"}, []).decision == "SKIP"
    assert len(calls) == 2
    monkeypatch.setattr(p, "chat", lambda *args: {"bad": "shape"})
    with pytest.raises(ProviderError, match="extraction_schema_invalid"):
        p.extract({"text": "你好"}, [])


def test_embedding_validation(monkeypatch):
    p = cloud()
    monkeypatch.setattr(p, "_post", lambda *args: {"data": [{"index": 0, "embedding": [3, 4]}]})
    assert p.embed(["x"]) == [[0.6, 0.8]]
    monkeypatch.setattr(p, "_post", lambda *args: {"data": [{"index": 1, "embedding": [3, 4]}]})
    with pytest.raises(ProviderError):
        p.embed(["x"])


def test_embedding_respects_configured_provider_batch_limit(monkeypatch):
    p = cloud()
    p.settings.embedding_batch_size = 25
    sizes = []

    def post(base, key, route, payload):
        sizes.append(len(payload["input"]))
        return {"data": [{"index": i, "embedding": [3, 4]} for i in range(len(payload["input"]))]}

    monkeypatch.setattr(p, "_post", post)
    assert len(p.embed([str(i) for i in range(51)])) == 51
    assert sizes == [25, 25, 1]


@pytest.mark.parametrize("index_field", ["text_index", "index"])
def test_dashscope_embedding_protocol(monkeypatch, index_field):
    p = cloud()
    p.settings.embed_protocol = "dashscope"
    calls = []

    def post(base, key, route, payload):
        calls.append((route, payload))
        return {
            "output": {
                "embeddings": [{index_field: 1, "embedding": [0, 2]}, {index_field: 0, "embedding": [3, 4]}]
            }
        }

    monkeypatch.setattr(p, "_post", post)
    assert p.embed(["a", "b"]) == [[0.6, 0.8], [0.0, 1.0]]
    assert calls[0][0] == "services/embeddings/text-embedding/text-embedding"
    assert calls[0][1]["input"] == {"texts": ["a", "b"]}
    monkeypatch.setattr(p, "_post", lambda *args: {"output": {"embeddings": []}})
    with pytest.raises(ProviderError, match="embedding_invalid_shape"):
        p.embed(["a"])


def test_retry_after_and_budget(monkeypatch):
    p = cloud()
    monkeypatch.setattr(
        httpx, "post", lambda *args, **kwargs: httpx.Response(429, headers={"Retry-After": "7"})
    )
    with pytest.raises(ProviderError) as error:
        p._post("https://example.invalid", "test", "embeddings", {})
    assert error.value.transient and error.value.retry_after == 7
    p.call_limit = 1
    with pytest.raises(ProviderError, match="call_budget_exhausted"):
        p._post("https://example.invalid", "test", "embeddings", {})


@pytest.mark.parametrize(
    "verification",
    [
        {"answers_query": True, "verdicts": [{"index": 0, "status": "INSUFFICIENT"}]},
        {"answers_query": False, "verdicts": [{"index": 0, "status": "SUPPORTED"}]},
        {"answers_query": "true", "verdicts": [{"index": 0, "status": "SUPPORTED"}]},
        {"answers_query": True, "verdicts": [{"index": 0, "status": "invented"}]},
        None,
        [],
        {
            "answers_query": True,
            "reason_code": "QUERY_SCOPE_MISMATCH",
            "verdicts": [{"index": 0, "status": "SUPPORTED"}],
        },
    ],
)
def test_answer_requires_valid_supported_relevant_verdict(monkeypatch, verification):
    from test_acceptance import answer_fixture

    p = cloud()
    selection, evidence = answer_fixture()
    calls = []

    def chat(prompt, payload):
        calls.append(prompt)
        if prompt.startswith("answer"):
            return selection.model_dump()
        return verification

    monkeypatch.setattr(p, "chat", chat)
    assert p.answer("任务要求的对象在哪里验收", evidence)["claims"] == []
    assert len(calls) == 2


def test_answer_accepts_only_single_supported_relevant_claim(monkeypatch):
    from test_acceptance import answer_fixture

    p = cloud()
    selection, evidence = answer_fixture()

    def chat(prompt, payload):
        if prompt.startswith("answer"):
            return selection.model_dump()
        return {"answers_query": True, "verdicts": [{"index": 0, "status": "SUPPORTED"}]}

    monkeypatch.setattr(p, "chat", chat)
    assert "对象乙的验收地点是地点丙" in p.answer("所要求对象在哪里验收", evidence)["text"]
    for verdicts in (
        [],
        [{"index": 0, "status": "SUPPORTED"}] * 2,
        [{"index": 0, "status": "SUPPORTED"}, {"index": 1, "status": "SUPPORTED"}],
    ):
        monkeypatch.setattr(
            p,
            "chat",
            lambda prompt, payload: (
                selection.model_dump()
                if prompt.startswith("answer")
                else {"answers_query": True, "verdicts": verdicts}
            ),
        )
        assert p.answer("所要求对象在哪里验收", evidence)["claims"] == []


def test_verification_retains_query_rejection_reason(monkeypatch):
    from test_acceptance import answer_fixture

    p = cloud()
    selection, evidence = answer_fixture()
    monkeypatch.setattr(
        p,
        "chat",
        lambda prompt, payload: (
            selection.model_dump()
            if prompt.startswith("answer")
            else {
                "answers_query": False,
                "reason_code": "QUERY_TARGET_MISMATCH",
                "verdicts": [{"index": 0, "status": "INSUFFICIENT"}],
            }
        ),
    )
    result = p.answer("任务本身在哪验收", evidence)
    assert not result["claims"]
    assert result["rejection_reason"] == "QUERY_TARGET_MISMATCH"


def test_purchase_scope_guard_runs_before_model_verification(monkeypatch):
    from test_acceptance import answer_fixture

    p = cloud()
    selection, evidence = answer_fixture()
    selection.relation_chain = selection.supporting_fact_ids = [selection.terminal_fact_id]
    selection.target_predicate = "purchased"
    evidence[-1]["fact"].update(predicate="purchased", polarity="NEGATIVE")
    evidence[-1]["source_spans"] = [{"role": "SUPPORT", "quote": "我没有在城北买苹果。"}]
    calls = []

    def chat(prompt, payload):
        calls.append(prompt)
        assert prompt.startswith("answer")
        return selection.model_dump()

    monkeypatch.setattr(p, "chat", chat)
    answer = p.answer("我过去在城南买过苹果吗？", evidence)
    assert answer["rejection_reason"] == "purchase_query_scope_mismatch"
    assert not answer["claims"] and len(calls) == 1


def test_answer_subject_ids_are_enumerated_and_format_repair_is_bounded(monkeypatch):
    from test_acceptance import answer_fixture

    p = cloud()
    selection, evidence = answer_fixture()
    wrong = selection.model_dump()
    wrong["target_subject"] = evidence[-1]["fact"]["subject_name"]
    calls = []

    def chat(prompt, payload):
        calls.append(prompt)
        if prompt.startswith("verify"):
            return {"answers_query": True, "verdicts": [{"index": 0, "status": "SUPPORTED"}]}
        assert selection.target_subject in payload["selection_schema"]["properties"]["target_subject"]["enum"]
        assert (
            wrong["target_subject"] not in payload["selection_schema"]["properties"]["target_subject"]["enum"]
        )
        if len(calls) == 1:
            return wrong
        assert payload["validation_errors"]["code"] == "target_slot_mismatch"
        return selection.model_dump()

    monkeypatch.setattr(p, "chat", chat)
    assert p.answer("任务要求的对象在哪里验收", evidence)["claims"]
    assert len(calls) == 3
    calls.clear()

    def always_wrong(prompt, payload):
        calls.append(prompt)
        return wrong

    monkeypatch.setattr(p, "chat", always_wrong)
    result = p.answer("任务要求的对象在哪里验收", evidence)
    assert not result["claims"] and result["rejection_reason"] == "target_slot_mismatch"
    assert len(calls) == 2


def test_object_exclusivity_diagnostic_names_the_safe_rule():
    from ame.providers import validate_extraction

    _, errors = validate_extraction(
        {
            "decision": "KEEP",
            "reason_code": "TEST",
            "facts": [
                {
                    "subject": {"name": "我"},
                    "predicate": "likes",
                    "object_literal": "苹果",
                    "object_entity": {"name": "苹果"},
                    "source_spans": [{"source_id": str(uuid4()), "start": 0, "end": 2, "quote": "苹果"}],
                }
            ],
        }
    )
    assert errors[0]["rule"] == "exactly_one_object_required"


@pytest.mark.parametrize("modality", ["ASSERTED", "PLANNED", "REPORTED", "HYPOTHETICAL"])
@pytest.mark.parametrize("role", ["user", "assistant", "tool", None])
def test_null_speaker_normalization_is_source_and_modality_scoped(modality, role):
    from ame.providers import validate_extraction

    raw = {
        "decision": "KEEP",
        "reason_code": "TEST",
        "facts": [
            {
                "subject": {"name": "我"},
                "predicate": "likes",
                "object_literal": "苹果",
                "modality": modality,
                "speaker": None,
                "source_spans": [{"source_id": str(uuid4()), "start": 0, "end": 2, "quote": "苹果"}],
            }
        ],
    }
    result, errors = validate_extraction(raw, {"role": role})
    expected = role == "user" and modality in ("ASSERTED", "PLANNED")
    assert bool(result) == expected
    assert bool(errors) != expected
    assert raw["facts"][0]["speaker"] is None
    if result:
        assert result.facts[0].speaker.name == "我"
    raw["facts"][0].pop("speaker")
    if modality == "REPORTED":
        assert validate_extraction(raw, {"role": role})[0] is None
    raw["facts"][0]["speaker"] = {"name": "陈明", "kind": "PERSON"}
    assert validate_extraction(raw, {"role": role})[0].facts[0].speaker.name == "陈明"


def test_diagnostics_and_answer_do_not_expose_paths(monkeypatch):
    p = cloud()
    monkeypatch.setattr(p, "chat", lambda *args: {"secret-original-text": "hidden"})
    with pytest.raises(ProviderError) as error:
        p.extract({"text": "secret-original-text"}, [])
    assert len(error.value.diagnostics) == 2
    assert "secret" not in str(error.value.diagnostics)
    payloads = []

    def chat(prompt, payload):
        payloads.append(payload)
        return {"claims": []}

    monkeypatch.setattr(p, "chat", chat)
    p.answer(
        "q",
        [
            {
                "fact": {"id": "f"},
                "association_score": 0.9,
                "association_paths": [{"nodes": ["a", "b"]}],
                "rrf_score": 0.5,
            }
        ],
    )
    assert "association" not in str(payloads) and "rrf_score" not in str(payloads)
