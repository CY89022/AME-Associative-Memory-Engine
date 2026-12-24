"""Bounded real-provider lifecycle verification; synthetic content only."""

import argparse
import time
from pathlib import Path
from uuid import uuid4

import psycopg
from alembic import command
from alembic.config import Config
from dotenv import load_dotenv
from sqlalchemy.engine import make_url

from ame.config import Identity, Settings
from ame.deletion import delete_source
from ame.domain import MessageRequest, ProviderError, RecallRequest
from ame.evaluation import percentiles
from ame.ingestion import submit_message
from ame.providers import Provider
from ame.retrieval import retrieve
from ame.storage import Database, dumps
from ame.worker import Worker


class MeasuredProvider(Provider):
    def __init__(self, settings, call_limit=50):
        super().__init__(settings, call_limit=call_limit)
        self.requests = []

    def _post(self, base, key, route, payload):
        start = time.perf_counter()
        entry = {"number": self.calls + 1, "route": route}
        try:
            result = super()._post(base, key, route, payload)
            entry["status"] = "OK"
            return result
        except ProviderError as exc:
            entry["status"] = exc.code
            raise
        finally:
            entry["ms"] = (time.perf_counter() - start) * 1000
            self.requests.append(entry)
            print(dumps(entry), flush=True)


def main():
    parser = argparse.ArgumentParser(description="Bounded cloud lifecycle smoke test")
    parser.add_argument("--max-calls", type=int, default=50)
    args = parser.parse_args()
    if not 1 <= args.max_calls <= 50:
        parser.error("--max-calls must be between 1 and 50")
    load_dotenv(".env.cloud", override=True)
    settings = Settings(request_timeout=120)
    url = make_url(settings.migration_url)
    if url.database != "ame_cloud" or settings.embedding_dimensions != 1024:
        raise RuntimeError("smoke requires isolated ame_cloud database with 1024 dimensions")
    admin = url.set(drivername="postgresql", database="postgres").render_as_string(hide_password=False)
    with psycopg.connect(admin, autocommit=True) as connection:
        if not connection.execute("SELECT 1 FROM pg_database WHERE datname='ame_cloud'").fetchone():
            connection.execute("CREATE DATABASE ame_cloud")
    command.upgrade(Config("alembic.ini"), "head")
    db = Database(settings)
    db.check()
    tenant = uuid4()
    user = uuid4()
    other = uuid4()
    scopes = {
        name: Identity(
            tenant_id=tenant,
            subject_id=other if name == "other" else user,
            source_app="work-agent" if name == "work" else "chat",
        )
        for name in ("chat", "work", "other")
    }
    for scope in scopes.values():
        db.ensure_scope(scope)
    provider = MeasuredProvider(settings, call_limit=args.max_calls)
    worker = Worker(db, provider)
    report = {
        "budget": args.max_calls,
        "tenant_id": str(tenant),
        "llm_model": settings.llm_model,
        "embedding_model": settings.embed_model,
        "dimensions": 1024,
        "messages": [],
        "queries": [],
        "checks": {},
    }
    output = Path("results/cloud-smoke-50.json")
    output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        report.update(calls=provider.calls, usage=provider.usage, requests=provider.requests)
        output.write_text(dumps(report), encoding="utf-8")

    def drain(scope, job_id):
        deadline = time.monotonic() + 600
        while time.monotonic() < deadline:
            worker.run_once(scope)
            with db.transaction(scope) as repo:
                job = repo.one("SELECT status,result,error_code FROM job WHERE id=:id", id=job_id)
            if job["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                return job
            time.sleep(0.2)
        raise RuntimeError("job_timeout")

    cases = [
        ("purchase", "chat", "user", "我在青禾水果店买了香蕉。", "2026-11-01T08:00:00+00:00", None),
        ("speech", "chat", "user", "青禾水果店店主说苹果下周到货。", "2026-11-02T08:00:00+00:00", None),
        ("negative", "chat", "user", "昨天我没有在青禾水果店买苹果。", "2026-11-03T08:00:00+00:00", None),
        ("plan", "chat", "user", "我明天计划去超市买苹果。", "2026-11-04T08:00:00+00:00", None),
        ("style-old", "chat", "user", "我的回答风格是详细。", "2026-11-05T08:00:00+00:00", None),
        ("style-new", "chat", "user", "我的回答风格是简洁。", "2026-11-10T08:00:00+00:00", None),
        (
            "work",
            "work",
            "user",
            "灯塔项目决定使用PostgreSQL作为数据库。",
            "2026-11-06T08:00:00+00:00",
            "lighthouse",
        ),
        ("greeting", "chat", "user", "谢谢，辛苦了。", "2026-11-07T08:00:00+00:00", None),
        ("assistant", "chat", "assistant", "你昨天买了火龙果。", "2026-11-08T08:00:00+00:00", None),
        ("other", "other", "user", "我在远方书店买了秘密笔记本。", "2026-11-09T08:00:00+00:00", None),
    ]
    sources = {}
    try:
        for name, who, role, text, sent, project in cases:
            correction = None
            if name == "style-new" and sources.get("style-old", {}).get("facts"):
                target = sources["style-old"]["facts"][0]["id"]
                correction = {
                    "target_id": str(target),
                    "expected_version": 1,
                    "kind": "STATE_CHANGE",
                    "effective_at": sent,
                }
            request = MessageRequest(
                external_message_id=name,
                conversation_id="synthetic-smoke",
                role=role,
                text=text,
                sent_at=sent,
                project_id=project,
            )
            received = submit_message(db, scopes[who], request, correction)
            job = drain(scopes[who], received["job_id"])
            with db.transaction(scopes[who]) as repo:
                facts = repo.rows(
                    "SELECT f.*,n.status,n.canonical_text FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.source_id=:id",
                    id=received["source_id"],
                )
            record = {
                "name": name,
                "input": text,
                "role": role,
                "who": who,
                "source_id": received["source_id"],
                "job": job,
                "facts": facts,
            }
            sources[name] = record
            report["messages"].append(record)
            save()
            print(
                dumps(
                    {
                        "completed_message": name,
                        "status": job["status"],
                        "facts": len(facts),
                        "calls": provider.calls,
                    }
                ),
                flush=True,
            )
        queries = [
            ("purchase", "我在青禾水果店实际买过什么？", {}, ["purchase"]),
            ("trap", "我以前在青禾水果店买过苹果吗？", {}, ["negative"]),
            ("plan", "我计划去哪里买苹果？", {}, ["plan"]),
            ("speech", "青禾水果店现在一定有苹果现货吗？", {}, []),
            ("current", "我现在希望回答简洁还是详细？", {}, ["style-new"]),
            (
                "history",
                "2026年11月6日我希望怎样的回答风格？",
                {"as_of": "2026-11-06T12:00:00+00:00"},
                ["style-old"],
            ),
            ("work", "灯塔项目选用了什么数据库？", {"project_id": "lighthouse"}, ["work"]),
            ("unknown", "我买过火龙果吗？", {}, []),
        ]
        id_source = {str(f["id"]): m["name"] for m in report["messages"] for f in m["facts"]}
        for name, query, options, gold in queries:
            started = time.perf_counter()
            result = retrieve(db, scopes["chat"], provider, RecallRequest(query=query, **options))
            answer_start = time.perf_counter()
            answer = provider.answer(query, result["evidence"])
            found = {id_source.get(str(e["fact"]["id"])) for e in result["evidence"]}
            record = {
                "name": name,
                "query": query,
                "gold_sources": gold,
                "complete_source_recall": set(gold).issubset(found) if gold else None,
                "retrieval": result,
                "answer": answer,
                "answer_ms": (time.perf_counter() - answer_start) * 1000,
                "total_ms": (time.perf_counter() - started) * 1000,
            }
            report["queries"].append(record)
            save()
            print(dumps({"completed_query": name, "calls": provider.calls}), flush=True)
        # Isolation and deletion checks need no additional cloud calls.
        with db.transaction(scopes["chat"]) as repo:
            other_ids = [f["id"] for f in sources["other"]["facts"]]
            report["checks"]["cross_user_visible"] = any(
                repo.one("SELECT id FROM memory_node WHERE id=:id", id=i) for i in other_ids
            )
        deletion = delete_source(db, scopes["chat"], sources["purchase"]["source_id"])
        purge_job = drain(scopes["chat"], deletion["purge_job_id"])
        post = retrieve(
            db, scopes["chat"], provider, RecallRequest(query="青禾水果店香蕉", mode="lexical_only")
        )
        purchase_ids = {str(f["id"]) for f in sources["purchase"]["facts"]}
        report["checks"].update(
            purge_status=purge_job["status"],
            deleted_fact_returned=any(str(e["fact"]["id"]) in purchase_ids for e in post["evidence"]),
            assistant_facts=len(sources["assistant"]["facts"]),
            greeting_facts=len(sources["greeting"]["facts"]),
        )
        report["latency"] = {
            "local_ms": percentiles(
                [q["retrieval"]["timings_ms"]["local_retrieval"] for q in report["queries"]]
            ),
            "end_to_end_ms": percentiles([q["total_ms"] for q in report["queries"]]),
        }
        report["status"] = "COMPLETE"
    except Exception as exc:
        report["status"] = "FAILED"
        report["error"] = getattr(exc, "code", type(exc).__name__)
        raise
    finally:
        save()
        db.engine.dispose()
    print(dumps({"status": report["status"], "calls": provider.calls, "output": str(output)}), flush=True)


if __name__ == "__main__":
    main()
