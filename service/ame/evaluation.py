"""Seeded benchmark, independent gold labels, explicit offline/cloud reporting."""

import json
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from ame.algorithms import dictionary_hash
from ame.config import Identity
from ame.domain import ExtractionResult, MessageRequest, RecallRequest
from ame.ingestion import submit_message
from ame.providers import Provider
from ame.retrieval import retrieve
from ame.storage import Database, dumps
from ame.worker import Worker


def generate_dataset(seed=20261116):
    rng = random.Random(seed)
    messages, queries = [], []
    for i in range(200):
        split = "dev" if i % 5 == 0 else "test"
        project = f"story-{i:03d}"
        user = i % 2
        app = "chat" if i % 2 == 0 else "work-agent"
        place = f"商店{i:03d}"
        item = rng.choice(["香蕉", "橙子", "梨", "键盘", "笔记本"])
        examples = [
            (f"我在{place}买了{item}。", [("purchased", item, "EVENT"), ("visited", place, "EVENT")], "user"),
            ("我的回答风格是详细。", [("preferred_response_style", "详细", "STATE")], "user"),
            ("我的回答风格是简洁。", [("preferred_response_style", "简洁", "STATE")], "user"),
            ("你在水果店买过苹果。", [], "assistant"),
            (f"任务报告{i:03d}的状态是进行中。", [("task_status", "进行中", "STATE")], "user"),
        ]
        for j, (text, labels, role) in enumerate(examples):
            mid = f"{project}-{j}"
            sent = f"2026-11-{10 + j:02d}T08:00:00+00:00"
            facts = []
            for predicate, obj, kind in labels:
                subject = (
                    {"name": f"报告{i:03d}", "kind": "TASK"}
                    if predicate == "task_status"
                    else {"name": "我", "kind": "PERSON"}
                )
                facts.append(
                    {
                        "subject": subject,
                        "predicate": predicate,
                        "object_literal": obj,
                        "fact_kind": kind,
                        "event_key": "main",
                        "source_spans": [
                            {"source_id": "CURRENT", "start": 0, "end": len(text), "quote": text}
                        ],
                    }
                )
            messages.append(
                {
                    "id": mid,
                    "story": project,
                    "split": split,
                    "user": user,
                    "app": app,
                    "project_id": project,
                    "conversation_id": project,
                    "role": role,
                    "text": text,
                    "sent_at": sent,
                    "gold_facts": facts,
                    "correction_of": f"{project}-1" if j == 2 else None,
                }
            )
        if i < 100:
            category = "direct"
            query = f"{place}购买了什么？" if i % 2 else f"我在{place}买了什么？"
            gold = [f"{project}-0:purchased", f"{project}-0:visited"]
            as_of = None
        elif i < 140:
            category = "temporal"
            query = "我的回答风格是什么？"
            before = i % 2 == 0
            as_of = "2026-11-11T12:00:00+00:00" if before else "2026-11-15T00:00:00+00:00"
            gold = [f"{project}-{1 if before else 2}:preferred_response_style"]
        elif i < 180:
            category = "unknown"
            query = "我以前在水果店买过苹果吗？"
            gold = []
            as_of = None
        else:
            category = "filter"
            query = f"任务报告{i:03d}现在是什么状态？"
            gold = [f"{project}-4:task_status"]
            as_of = None
        queries.append(
            {
                "id": project,
                "story": project,
                "split": split,
                "user": user,
                "category": category,
                "query": query,
                "project_id": project if category != "direct" else None,
                "as_of": as_of,
                "gold": gold,
            }
        )
    return {"version": "synthetic-v1", "seed": seed, "messages": messages, "queries": queries}


class GoldProvider(Provider):
    def __init__(self, settings, dataset, delegate):
        super().__init__(settings)
        self.records = {m["id"]: m for m in dataset["messages"]}
        self.delegate = delegate

    def extract(self, source, context):
        record = self.records[source["external_message_id"]]
        facts = json.loads(json.dumps(record["gold_facts"]).replace("CURRENT", str(source["id"])))
        return ExtractionResult.model_validate(
            {"decision": "KEEP" if facts else "SKIP", "reason_code": "GOLD_LABELS", "facts": facts}
        )

    def embed(self, texts):
        return self.delegate.embed(texts)


def recall_metrics(gold, selected):
    if not gold:
        return None, None
    expected = set(gold)
    hits = expected.intersection(selected)
    return len(hits) / len(expected), float(expected.issubset(selected))


def percentiles(values):
    return {f"p{q}": float(np.percentile(values, q)) if values else None for q in (50, 95)}


def run_benchmark(settings, dataset, output, call_limit=None, lanes=("gold", "automatic"), answers=False):
    if settings.provider == "cloud" and call_limit is None:
        raise ValueError("cloud benchmark requires --max-calls")
    db = Database(settings)
    db.check()
    delegate = Provider(settings, call_limit)
    report = {
        "dataset": dataset["version"],
        "seed": dataset["seed"],
        "provider_mode": settings.provider,
        "model_id": settings.embedding_id,
        "dictionary_sha256": dictionary_hash(),
        "machine": platform.platform(),
        "cloud_effectiveness_verified": settings.provider == "cloud",
        "lanes": {},
        "query_failures": [],
    }
    for lane in lanes:
        tenant = uuid4()
        users = {i: uuid4() for i in (0, 1)}
        scopes = {}
        for i in users:
            for app in ("chat", "work-agent"):
                scope = Identity(tenant_id=tenant, subject_id=users[i], source_app=app)
                db.ensure_scope(scope)
                scopes[i, app] = scope
        provider = GoldProvider(settings, dataset, delegate) if lane == "gold" else delegate
        worker = Worker(db, provider)
        ids_to_labels, source_facts = {}, {}
        extraction_tp = extraction_fp = extraction_fn = 0
        decisions = []
        ingestion_failures = []
        for m in dataset["messages"]:
            scope = scopes[m["user"], m["app"]]
            body = MessageRequest(
                external_message_id=m["id"],
                conversation_id=m["conversation_id"],
                role=m["role"],
                text=m["text"],
                sent_at=m["sent_at"],
                project_id=m["project_id"],
            )
            correction = None
            if m.get("correction_of"):
                prior = source_facts.get(m["correction_of"], [])
                if len(prior) == 1:
                    correction = {
                        "target_id": str(prior[0]),
                        "expected_version": 1,
                        "kind": "STATE_CHANGE",
                        "effective_at": m["sent_at"],
                    }
            accepted = submit_message(db, scope, body, correction)
            while True:
                worker.run_once(scope)
                with db.transaction(scope) as r:
                    job = r.one(
                        "SELECT status,result,error_code FROM job WHERE id=:id", id=accepted["job_id"]
                    )
                if job["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                    break
                time.sleep(0.1)
            if job["status"] != "SUCCEEDED":
                ingestion_failures.append({"message_id": m["id"], "error": job["error_code"]})
                if job["error_code"] == "call_budget_exhausted":
                    raise ValueError("call budget exhausted; increase explicit budget or use offline mode")
            with db.transaction(scope) as r:
                rows = r.rows(
                    "SELECT f.id,f.predicate,f.object_literal,f.polarity,f.modality FROM atomic_fact f JOIN memory_node n USING(id) WHERE n.source_id=:id",
                    id=accepted["source_id"],
                )
            source_facts[m["id"]] = [x["id"] for x in rows]
            for f in rows:
                ids_to_labels[f["id"]] = f"{m['id']}:{f['predicate']}"
            expected = Counter(
                (f["predicate"], f["object_literal"], "POSITIVE", "ASSERTED") for f in m["gold_facts"]
            )
            actual = Counter(
                (f["predicate"], f["object_literal"], f["polarity"], f["modality"]) for f in rows
            )
            extraction_tp += sum((expected & actual).values())
            extraction_fp += sum((actual - expected).values())
            extraction_fn += sum((expected - actual).values())
            decisions.append((bool(expected), bool(actual)))
        stats = {}
        for mode in ("dense_only", "lexical_only", "hybrid_no_context", "hybrid"):
            groups = defaultdict(
                lambda: {"recall": [], "complete": [], "embedding": [], "local": [], "total": []}
            )
            answer_records = []
            for q in dataset["queries"]:
                scope = scopes[q["user"], "chat"]
                request = RecallRequest(
                    query=q["query"], project_id=q["project_id"], as_of=q["as_of"], mode=mode
                )
                result = retrieve(db, scope, delegate, request)
                selected = [ids_to_labels.get(e["fact"]["id"]) for e in result["evidence"]]
                recall, complete = recall_metrics(q["gold"], selected)
                for key in (q["split"], q["split"] + ":" + q["category"]):
                    g = groups[key]
                    if recall is not None:
                        g["recall"].append(recall)
                        g["complete"].append(complete)
                    for name, keytime in (
                        ("embedding", "embedding"),
                        ("local", "local_retrieval"),
                        ("total", "total"),
                    ):
                        g[name].append(result["timings_ms"].get(keytime, 0))
                if recall is not None and recall < 1:
                    report["query_failures"].append(
                        {
                            "lane": lane,
                            "mode": mode,
                            "query_id": q["id"],
                            "gold": q["gold"],
                            "retrieved": selected,
                        }
                    )
                if answers and mode == "hybrid":
                    t = time.perf_counter()
                    answer = delegate.answer(q["query"], result["evidence"])
                    answer_records.append(
                        {
                            "query_id": q["id"],
                            "split": q["split"],
                            "category": q["category"],
                            "answer": answer,
                            "answer_ms": (time.perf_counter() - t) * 1000,
                        }
                    )
            stats[mode] = {
                key: {
                    "recall_at_20": float(np.mean(g["recall"])) if g["recall"] else None,
                    "complete_recall_at_20": float(np.mean(g["complete"])) if g["complete"] else None,
                    "answerable_queries": len(g["recall"]),
                    "embedding_ms": percentiles(g["embedding"]),
                    "local_ms": percentiles(g["local"]),
                    "total_ms": percentiles(g["total"]),
                }
                for key, g in groups.items()
            }
            if answer_records:
                stats[mode]["answers_for_independent_review"] = answer_records
        tp = sum(g and p for g, p in decisions)
        report["lanes"][lane] = {
            "tenant_id": str(tenant),
            "ingestion_failures": ingestion_failures,
            "extraction_precision": extraction_tp / (extraction_tp + extraction_fp)
            if extraction_tp + extraction_fp
            else None,
            "extraction_recall": extraction_tp / (extraction_tp + extraction_fn)
            if extraction_tp + extraction_fn
            else None,
            "selection_precision": tp / sum(p for _, p in decisions)
            if any(p for _, p in decisions)
            else None,
            "selection_recall": tp / sum(g for g, _ in decisions) if any(g for g, _ in decisions) else None,
            "retrieval": stats,
            "fmr": None,
            "fmr_status": "requires independent answer annotation; no invented score",
        }
    report["calls"], report["usage"] = delegate.calls, delegate.usage
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    Path(output).write_text(dumps(report), encoding="utf-8")
    return report
