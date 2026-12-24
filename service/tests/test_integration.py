from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.exc import IntegrityError, ProgrammingError

from ame.api import create_app
from ame.deletion import delete_source
from ame.domain import Mention, MessageRequest, ProviderError, RecallRequest, ServiceError
from ame.entities import resolve_entity
from ame.ingestion import submit_message
from ame.providers import Provider
from ame.retrieval import get_memory, retrieve
from ame.worker import Worker

pytestmark = pytest.mark.integration


def message(text="我在水果店买了香蕉。", **kw):
    return MessageRequest(
        external_message_id=str(uuid4()),
        conversation_id="test",
        role="user",
        text=text,
        sent_at=datetime(2026, 11, 10, tzinfo=timezone.utc),
        **kw,
    )


def ingest(db, scope, worker, body):
    result = submit_message(db, scope, body)
    assert worker.run_once(scope)
    with db.transaction(scope) as r:
        job = r.one("SELECT * FROM job WHERE id=:id", id=result["job_id"])
    assert job["status"] == "SUCCEEDED", job["error_code"]
    return result, job["result"]["fact_ids"]


def test_full_flow_isolation_deletion(integration):
    db, a, b, other, p, w = integration
    body = message()
    result, ids = ingest(db, a, w, body)
    assert len(ids) == 2
    assert submit_message(db, a, body)["source_id"] == result["source_id"]
    with pytest.raises(ServiceError, match="idempotency_conflict"):
        submit_message(db, a, body.model_copy(update={"text": "不同"}))
    for scope in (b, other):
        assert retrieve(db, scope, p, RecallRequest(query="香蕉"))["evidence"] == []
        with pytest.raises(ServiceError):
            get_memory(db, scope, UUID(ids[0]))
        with db.transaction(scope) as r:
            assert r.rows("SELECT * FROM memory_node WHERE id=:id", id=UUID(ids[0])) == []
            with pytest.raises(IntegrityError):
                r.insert(
                    "memory_edge",
                    {"id": uuid4(), "src_id": UUID(ids[0]), "dst_id": UUID(ids[1]), "relation": "BAD"},
                )
    found = retrieve(db, a, p, RecallRequest(query="水果店 香蕉"))
    assert len(found["evidence"]) == 2
    assert all(e["provenance_status"] == "VALID" for e in found["evidence"])
    deleted = delete_source(db, a, result["source_id"])
    assert deleted["tombstoned"] == 3
    assert retrieve(db, a, p, RecallRequest(query="香蕉"))["evidence"] == []
    assert w.run_once(a)
    with db.transaction(a) as r:
        assert r.one("SELECT text,status FROM source_message WHERE id=:id", id=result["source_id"]) == {
            "text": None,
            "status": "PURGED",
        }
        assert r.rows("SELECT * FROM embedding") == []
        assert r.rows("SELECT * FROM evidence") == []
    assert delete_source(db, a, result["source_id"])["tombstoned"] == 0


def test_state_change_and_retraction(integration):
    db, a, _, _, p, w = integration
    original, ids = ingest(db, a, w, message("我的回答风格是详细。"))
    target = UUID(ids[0])
    correction = {
        "target_id": str(target),
        "expected_version": 1,
        "kind": "STATE_CHANGE",
        "effective_at": "2026-11-15T00:00:00+00:00",
    }
    corrected, new_ids = ingest_correction(db, a, w, message("我的回答风格是简洁。"), correction)
    now = retrieve(
        db, a, p, RecallRequest(query="回答风格", as_of=datetime(2026, 11, 16, tzinfo=timezone.utc))
    )
    old = retrieve(
        db, a, p, RecallRequest(query="回答风格", as_of=datetime(2026, 11, 12, tzinfo=timezone.utc))
    )
    assert [e["fact"]["object_literal"] for e in now["evidence"]] == ["简洁"]
    assert [e["fact"]["object_literal"] for e in old["evidence"]] == ["详细"]
    assert get_memory(db, a, target)["fact"]["version"] == 2
    delete_source(db, a, corrected["source_id"])
    assert w.run_once(a)
    restored = retrieve(db, a, p, RecallRequest(query="回答风格"))
    assert [e["fact"]["object_literal"] for e in restored["evidence"]] == ["详细"]
    correction.update(kind="RETRACTION", expected_version=2)
    ingest_correction(db, a, w, message("我的回答风格是简明。"), correction)
    old = retrieve(
        db, a, p, RecallRequest(query="回答风格", as_of=datetime(2026, 11, 12, tzinfo=timezone.utc))
    )
    assert all(e["fact"]["id"] != target for e in old["evidence"])


def ingest_correction(db, scope, w, body, correction):
    result = submit_message(db, scope, body, correction)
    assert w.run_once(scope)
    with db.transaction(scope) as r:
        job = r.one("SELECT * FROM job WHERE id=:id", id=result["job_id"])
    assert job["status"] == "SUCCEEDED", job
    return result, job["result"]["fact_ids"]


def test_conflict_and_shared_work(integration):
    db, a, _, _, p, w = integration
    ingest(db, a, w, message("我的回答风格是详细。"))
    work = a.model_copy(update={"source_app": "work"})
    ingest(db, work, w, message("我的回答风格是简洁。"))
    result = retrieve(db, a, p, RecallRequest(query="回答风格"))
    assert len(result["evidence"]) == 2
    assert all(e["conflict_status"] == "DISPUTED" for e in result["evidence"])
    filtered = retrieve(db, a, p, RecallRequest(query="回答风格", source_app="work"))
    assert len(filtered["evidence"]) == 1


def test_api_contract(integration):
    db, a, b, _, p, w = integration
    settings = db.settings.model_copy(update={"api_keys": {"a": a, "b": b}})
    with TestClient(create_app(settings, p)) as client:
        assert client.get("/ready").status_code == 200
        assert client.post("/v1/recall", json={"query": "x"}).status_code == 401
        data = message().model_dump(mode="json")
        data["text"] = "x" * 12001
        assert client.post("/v1/messages", json=data, headers={"X-API-Key": "a"}).status_code == 413
        data["text"] = "我喜欢苹果。"
        response = client.post("/v1/messages", json=data, headers={"X-API-Key": "a"})
        assert response.status_code == 202
        job = response.json()["job_id"]
        assert client.get("/v1/jobs/" + job, headers={"X-API-Key": "b"}).status_code == 404
        assert w.run_once(a)
        assert client.get("/v1/jobs/" + job, headers={"X-API-Key": "a"}).json()["status"] == "SUCCEEDED"
        data["tenant_id"] = str(uuid4())
        assert client.post("/v1/messages", json=data, headers={"X-API-Key": "a"}).status_code == 422


def test_assistant_and_invalid_output(integration):
    db, a, _, _, p, w = integration
    _, ids = ingest(db, a, w, message().model_copy(update={"role": "assistant"}))
    assert ids == []

    class Broken(Provider):
        def extract(self, *args):
            raise ProviderError("extraction_schema_invalid")

    result = submit_message(db, a, message())
    assert Worker(db, Broken(db.settings)).run_once(a)
    with db.transaction(a) as r:
        assert r.one("SELECT status FROM job WHERE id=:id", id=result["job_id"])["status"] == "FAILED"
    assert retrieve(db, a, p, RecallRequest(query="香蕉"))["evidence"] == []


def test_recover_checkpoint_and_single_claim(integration):
    db, a, _, _, p, w = integration
    result = submit_message(db, a, message())
    claimed = w.claim(a)
    assert claimed and w.claim(a) is None
    with db.transaction(a) as r:
        r.execute("UPDATE job SET lease_until=now()-interval '1 second' WHERE id=:id", id=result["job_id"])
    assert w.run_once(a)
    with db.transaction(a) as r:
        assert r.one("SELECT count(*) AS n FROM atomic_fact")["n"] == 2
        assert r.one("SELECT attempts FROM job WHERE id=:id", id=result["job_id"])["attempts"] == 2


def test_deletion_during_embedding(integration):
    db, a, _, _, p, w = integration
    result = submit_message(db, a, message())

    class Deleting(Provider):
        def embed(self, texts):
            delete_source(db, a, result["source_id"])
            return super().embed(texts)

    Worker(db, Deleting(db.settings)).run_once(a)
    assert retrieve(db, a, p, RecallRequest(query="香蕉"))["evidence"] == []
    assert w.run_once(a)


def test_concurrent_idempotency(integration):
    db, a, _, _, p, w = integration
    body = message()
    with ThreadPoolExecutor(max_workers=4) as pool:
        values = list(pool.map(lambda _: submit_message(db, a, body), range(4)))
    assert len({v["source_id"] for v in values}) == 1
    with db.transaction(a) as r:
        assert r.one("SELECT count(*) AS n FROM job")["n"] == 1


def test_entities_and_constraints(integration):
    db, a, _, _, p, w = integration
    source = {"role": "user", "project_id": None, "conversation_id": "test"}
    with db.transaction(a) as r:
        apple, _ = resolve_entity(r, Mention(name="苹果", kind="CONCEPT"), source)
        company, _ = resolve_entity(r, Mention(name="苹果", kind="ORG"), source)
        assert apple != company
        _, unknown = resolve_entity(r, Mention(name="他", kind="PERSON"), source)
        assert unknown
        for _ in range(2):
            r.insert(
                "entity",
                {
                    "id": uuid4(),
                    "name": "张三",
                    "normalized": "张三",
                    "kind": "PERSON",
                    "scope_key": "conversation:test",
                },
            )
        _, ambiguous = resolve_entity(r, Mention(name="张三", kind="PERSON"), source)
        assert ambiguous
    result, ids = ingest(db, a, w, message())
    with pytest.raises(IntegrityError), db.transaction(a) as r:
        r.execute("UPDATE memory_edge SET learned_weight=0.1")


def test_context_dependency_and_independent_source(integration):
    from ame.algorithms import canonical
    from ame.domain import ExtractionResult
    from ame.ingestion import activate, load_input, prepare_facts

    db, a, _, _, p, w = integration
    prior, _ = ingest(db, a, w, message("我喜欢香蕉。"))
    current = submit_message(db, a, message("他买了苹果。"))
    with db.transaction(a) as r:
        source, context = load_input(r, current["source_id"])
    fact = {
        "subject": {"name": "他", "kind": "PERSON", "antecedent": "用户"},
        "predicate": "purchased",
        "object_literal": "苹果",
        "source_spans": [
            {"source_id": str(source["id"]), "start": 0, "end": 6, "quote": "他买了苹果。"},
            {
                "source_id": str(prior["source_id"]),
                "start": 0,
                "end": 6,
                "quote": "我喜欢香蕉。",
                "role": "CONTEXT",
            },
        ],
    }
    candidates, _ = prepare_facts(
        source,
        context,
        ExtractionResult.model_validate({"decision": "KEEP", "reason_code": "TEST", "facts": [fact]}),
    )
    with db.transaction(a) as r:
        ids = activate(
            r, source, candidates, p.embed([canonical(x) for x in candidates]), db.settings.embedding_id
        )
        r.execute("UPDATE job SET status='SUCCEEDED' WHERE id=:id", id=current["job_id"])
    independent, independent_ids = ingest(db, a, w, message("我喜欢苹果。"))
    delete_source(db, a, prior["source_id"])
    with pytest.raises(ServiceError):
        get_memory(db, a, UUID(ids[0]))
    assert get_memory(db, a, UUID(independent_ids[0]))
    assert w.run_once(a)
    with db.transaction(a) as r:
        assert r.one("SELECT count(*) AS n FROM evidence WHERE fact_id=:id", id=UUID(ids[0]))["n"] == 0


def test_retry_and_resume_after_embedding_failure(integration):
    db, a, _, _, p, w = integration

    class Flaky(Provider):
        extracts = 0
        embeddings = 0

        def extract(self, *args):
            self.extracts += 1
            return super().extract(*args)

        def embed(self, texts):
            self.embeddings += 1
            if self.embeddings == 1:
                raise ProviderError("temporary", True, 0)
            return super().embed(texts)

    provider = Flaky(db.settings)
    worker = Worker(db, provider)
    result = submit_message(db, a, message())
    assert worker.run_once(a)
    assert worker.run_once(a)
    assert provider.extracts == 1 and provider.embeddings == 2
    with db.transaction(a) as r:
        assert r.one("SELECT status FROM job WHERE id=:id", id=result["job_id"])["status"] == "SUCCEEDED"


def test_missing_evidence_and_rls_insert(integration):
    db, a, b, _, p, w = integration
    source, _ = ingest(db, a, w, message("谢谢。"))
    with pytest.raises(IntegrityError), db.transaction(a) as r:
        r.insert(
            "memory_node",
            {
                "id": uuid4(),
                "source_id": source["source_id"],
                "node_type": "FACT",
                "canonical_text": "unsupported",
                "status": "ACTIVE",
            },
        )
    with pytest.raises(ProgrammingError), db.transaction(a) as r:
        r.insert(
            "source_message",
            {
                "id": uuid4(),
                "subject_id": b.subject_id,
                "source_app": "chat",
                "external_message_id": "bad",
                "conversation_id": "bad",
                "role": "user",
                "text": "bad",
                "payload_hash": "bad",
                "sent_at": datetime.now(timezone.utc),
            },
        )
