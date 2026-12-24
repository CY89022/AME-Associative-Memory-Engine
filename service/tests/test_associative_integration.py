from datetime import datetime, timezone
from uuid import UUID, uuid4

import pytest
from sqlalchemy.exc import IntegrityError

from ame.associative import load_visible
from ame.deletion import delete_source
from ame.domain import ExtractionResult, MessageRequest, RecallRequest
from ame.graph import load_local_graph
from ame.ingestion import submit_message
from ame.mentions import backfill_batch
from ame.providers import Provider
from ame.retrieval import retrieve
from ame.worker import Worker

pytestmark = pytest.mark.integration


class FixtureProvider(Provider):
    def extract(self, source, context):
        text = source["text"]
        mentions = []
        for name in ("桥梁甲", "桥梁乙", "桥梁丙"):
            if name in text:
                start = text.index(name)
                mentions.append(
                    {
                        "entity": {"name": name, "kind": "CONCEPT"},
                        "source_id": str(source["id"]),
                        "start": start,
                        "end": start + len(name),
                        "quote": name,
                        "role": "RELATED",
                    }
                )
        return ExtractionResult.model_validate(
            {
                "decision": "KEEP",
                "reason_code": "FIXTURE",
                "facts": [
                    {
                        "subject": {"name": "我", "kind": "PERSON"},
                        "predicate": "decision",
                        "object_literal": text,
                        "source_spans": [
                            {"source_id": str(source["id"]), "start": 0, "end": len(text), "quote": text}
                        ],
                        "entity_mentions": mentions,
                    }
                ],
            }
        )


def submit(db, scope, worker, text, project="p"):
    accepted = submit_message(
        db,
        scope,
        MessageRequest(
            external_message_id=str(uuid4()),
            conversation_id="c",
            project_id=project,
            role="user",
            text=text,
            sent_at=datetime.now(timezone.utc),
        ),
    )
    worker.run_once(scope)
    with db.transaction(scope) as repo:
        job = repo.one("SELECT * FROM job WHERE id=:id", id=accepted["job_id"])
    assert job["status"] == "SUCCEEDED", job
    return accepted, UUID(job["result"]["fact_ids"][0])


def test_graph_path_isolation_and_bridge_deletion(integration):
    db, a, b, _, _, _ = integration
    p = FixtureProvider(db.settings)
    w = Worker(db, p)
    s1, f1 = submit(db, a, w, "锚点连接桥梁甲")
    s2, f2 = submit(db, a, w, "桥梁甲通向桥梁乙")
    s3, f3 = submit(db, a, w, "桥梁乙找到终点")
    submit(db, a, w, "桥梁甲另一个项目", project="other")
    request = RecallRequest(query="锚点", mode="associative_hopfield", project_id="p", explain=True)
    result = retrieve(db, a, p, request)
    assert result["explanation"]["graph_edges"] == 4
    assert len(result["evidence"]) == 3
    assert any(e["association_paths"] for e in result["evidence"])
    assert retrieve(db, b, p, request)["evidence"] == []
    with db.transaction(a, repeatable=True) as repo:
        facts, _ = load_visible(repo, request)
        graph = load_local_graph(repo, facts, [f1], {f1: 1})
        assert set(graph.fact_ids) == {f1, f2, f3}
        assert all(e.raw_weight == 0.55 for e in graph.edges)
        assert any(e.src_fact_id == f2 and e.dst_fact_id == f3 for e in graph.edges)
    delete_source(db, a, s2["source_id"])
    with db.transaction(a, repeatable=True) as repo:
        facts, _ = load_visible(repo, request)
        graph = load_local_graph(repo, facts, [f1], {f1: 1})
        assert graph.fact_ids == [f1] and graph.edges == []
        assert f3 in facts  # independent source survives the loss of its association bridge
    after = retrieve(db, a, p, request)
    assert all(e["fact"]["id"] != f2 for e in after["evidence"])
    assert all(not e["association_paths"] for e in after["evidence"])
    assert w.run_once(a)
    with db.transaction(a) as repo:
        assert not repo.rows("SELECT * FROM fact_entity_mention WHERE fact_id=:f", f=f2)
        assert repo.one("SELECT text FROM source_message WHERE id=:id", id=s3["source_id"])["text"]
    first = backfill_batch(db, a, 2)
    assert first["processed"] == 2
    while not backfill_batch(db, a, 2)["complete"]:
        pass
    with db.transaction(a) as repo:
        before = repo.one("SELECT count(*) n FROM fact_entity_mention")["n"]
    backfill_batch(db, a)
    with db.transaction(a) as repo:
        assert before == repo.one("SELECT count(*) n FROM fact_entity_mention")["n"]


def test_graph_caps_denominator_and_mention_constraint(integration):
    db, a, _, _, _, _ = integration
    p = FixtureProvider(db.settings)
    w = Worker(db, p)
    ids = [submit(db, a, w, f"桥梁甲节点{i}")[1] for i in range(8)]
    request = RecallRequest(query="桥梁甲", project_id="p")
    with db.transaction(a) as repo:
        facts, _ = load_visible(repo, request)
        graph = load_local_graph(repo, facts, [ids[0]], {ids[0]: 1}, fanout=2, node_cap=3, edge_cap=2)
        assert len(graph.fact_ids) <= 3 and len(graph.edges) <= 2
        assert "fanout" in graph.truncated_reasons
        assert graph.edges[0].transition_weight == pytest.approx(1 / 7)
        mention = repo.one("SELECT * FROM fact_entity_mention LIMIT 1")
    with pytest.raises(IntegrityError), db.transaction(a) as repo:
        repo.execute("UPDATE fact_entity_mention SET end_pos=99999 WHERE id=:id", id=mention["id"])


def test_epoch_change_recomputes_and_reuses_embeddings(integration, monkeypatch):
    from ame.storage import Repository

    db, a, _, _, _, _ = integration
    p = FixtureProvider(db.settings)
    w = Worker(db, p)
    source, _ = submit(db, a, w, "桥梁甲锚点")
    calls = []
    original_embed = p.embed
    monkeypatch.setattr(p, "embed", lambda texts: calls.append(texts) or original_embed(texts))
    original_rows = Repository.rows
    deleted = []

    def rows(repo, sql, **params):
        values = original_rows(repo, sql, **params)
        if "s.source_app,s.conversation_id" in sql and not deleted:
            deleted.append(True)
            delete_source(db, a, source["source_id"])
        return values

    monkeypatch.setattr(Repository, "rows", rows)
    result = retrieve(db, a, p, RecallRequest(query="锚点", mode="associative", explain=True))
    assert result["evidence"] == []
    assert len(calls) == 1


def test_flags_and_safe_job_diagnostics(integration, monkeypatch):
    from fastapi.testclient import TestClient

    from ame.api import create_app

    db, a, _, _, _, _ = integration
    provider = FixtureProvider(db.settings)
    submit(db, a, Worker(db, provider), "桥梁甲事实")
    monkeypatch.setattr(db.settings, "hopfield_enabled", False)
    result = retrieve(db, a, provider, RecallRequest(query="桥梁甲", mode="associative_hopfield"))
    assert result["retrieval_mode"] == "associative"
    assert "hopfield_disabled" in result["degraded_reason"]
    settings = db.settings.model_copy(update={"api_keys": {"test": a}})
    with TestClient(create_app(settings, provider)) as client:
        response = client.post(
            "/v1/recall",
            headers={"X-API-Key": "test"},
            json={"query": "桥梁甲", "mode": "associative_hopfield", "explain": True},
        )
        assert response.status_code == 200
        assert response.json()["explanation"]["candidate_count"] == 1
