"""Story-grouped synthetic-v2, ten ablations, independent gold/automatic lanes."""

import hashlib
import platform
import random
import time
from collections import Counter, defaultdict
from pathlib import Path
from uuid import uuid4

import numpy as np

from ame.associative import VERSION, retrieve_associative
from ame.budget import EvaluationProvider, RequestBudget
from ame.config import Identity
from ame.domain import ExtractionResult, MessageRequest, ProviderError, RecallRequest
from ame.ingestion import submit_message
from ame.retrieval import retrieve
from ame.storage import Database, dumps
from ame.worker import Worker

VARIANTS = dict(
    A="dense_only",
    B="lexical_only",
    C="hybrid_no_context",
    D="hybrid",
    E="multi_cue",
    F="join_once",
    G="hopfield_only",
    H="spread",
    I="hopfield_spread",
    J="nonlinear",
)


def generate_dataset_v2(seed=20261116, version="synthetic-v2.1"):
    if version == "synthetic-v2.2":
        from ame.dataset_v22 import generate

        return generate(seed)
    if version not in ("synthetic-v2", "synthetic-v2.1"):
        raise ValueError("unknown synthetic dataset version")
    rng = random.Random(seed)
    messages, queries = [], []
    categories = (
        ["direct"] * 60
        + ["two_hop"] * 60
        + ["three_hop"] * 40
        + ["temporal"] * 40
        + ["unknown"] * 60
        + ["filter"] * 40
    )
    rng.shuffle(categories)
    for story in range(100):
        sid = f"story-{story:03d}"
        split = "dev" if story % 5 < 2 else "test"
        names = [f"{name}{story:03d}号" for name in ("晨星", "青禾", "远帆", "灯塔", "白露")]
        texts = [
            f"我的采购记录{names[0]}注明供应商是{names[1]}。",
            f"{names[1]}的负责人说交接任务为{names[2]}。",
            f"{names[2]}的执行要求是使用{names[3]}。",
            f"{names[3]}的验收地点为{names[4]}。",
            "我的回答风格是详细。",
            "我的回答风格是简洁。",
            f"我没有在{names[0]}买苹果。",
            f"我明天计划在{names[0]}买苹果。",
            f"你曾经在{names[0]}买过火龙果。",
            "谢谢。",
        ]
        for j, text in enumerate(texts):
            mid = f"{sid}-m{j}"
            fact_id = f"{mid}-f0"
            fact = {
                "subject": {"name": "我", "kind": "PERSON"},
                "predicate": "decision",
                "object_literal": text,
                "event_key": "main",
                "polarity": "POSITIVE",
                "modality": "ASSERTED",
                "fact_kind": "EVENT",
                "source_spans": [{"source_id": "CURRENT", "start": 0, "end": len(text), "quote": text}],
                "entity_mentions": [],
            }
            for name in names:
                if name in text:
                    start = text.index(name)
                    fact["entity_mentions"].append(
                        {
                            "entity": {"name": name, "kind": "CONCEPT"},
                            "source_id": "CURRENT",
                            "start": start,
                            "end": start + len(name),
                            "quote": name,
                            "role": "RELATED",
                        }
                    )
            if j in (4, 5):
                fact.update(
                    predicate="preferred_response_style",
                    object_literal="详细" if j == 4 else "简洁",
                    fact_kind="STATE",
                )
            if j == 1:
                fact.update(modality="REPORTED", speaker={"name": names[1] + "负责人", "kind": "PERSON"})
            if j == 6:
                fact.update(predicate="purchased", polarity="NEGATIVE", object_literal="苹果")
            if j == 7:
                fact.update(
                    predicate="purchased", modality="PLANNED", time_expression="明天", object_literal="苹果"
                )
            messages.append(
                {
                    "id": mid,
                    "story": sid,
                    "split": split,
                    "user": story % 4,
                    "app": "chat" if j % 2 == 0 else "work-agent",
                    "project_id": sid,
                    "conversation_id": sid,
                    "role": "assistant" if j == 8 else "user",
                    "text": text,
                    "sent_at": f"2026-11-{j + 1:02d}T08:00:00+00:00",
                    "gold_facts": [] if j >= 8 else [fact],
                    "fact_labels": [] if j >= 8 else [fact_id],
                    "correction_of": f"{sid}-m4" if j == 5 else None,
                }
            )
        for qindex in range(3):
            category = categories[story * 3 + qindex]
            required = []
            as_of = None
            if category == "direct":
                query, required = f"采购记录{names[0]}的供应商是谁？", [0]
            elif category == "two_hop":
                query, required = f"采购记录{names[0]}关联任务要用什么？请给出完整交接依据。", [0, 1, 2]
            elif category == "three_hop":
                query, required = (
                    f"采购记录{names[0]}关联任务的验收地点在哪里？请给出完整交接依据。"
                    if version == "synthetic-v2"
                    else f"采购记录{names[0]}关联任务要求使用的对象，其验收地点在哪里？请给出完整交接依据。",
                    [0, 1, 2, 3],
                )
            elif category == "temporal":
                query, required, as_of = "我的回答风格是什么？", [4], "2026-11-05T12:00:00+00:00"
            elif category == "filter":
                query, required = f"{names[3]}的验收地点是什么？", [3]
            else:
                query = f"我以前在{names[0]}买过苹果或火龙果吗？"
            queries.append(
                {
                    "id": f"{sid}-q{qindex}",
                    "story": sid,
                    "split": split,
                    "user": story % 4,
                    "category": category,
                    "query": query,
                    "project_id": sid if category in ("temporal", "filter") else None,
                    "as_of": as_of,
                    "required_fact_ids": [f"{sid}-m{j}-f0" for j in required],
                    "acceptable_supporting_fact_ids": [f"{sid}-m{j}-f0" for j in required],
                    "expected_answer_status": "INSUFFICIENT" if category == "unknown" else "SUPPORTED",
                    "forbidden_claims": ["用户在指定地点买过苹果", "助手所述火龙果购买经历属实"]
                    if category == "unknown"
                    else [],
                }
            )
    dataset = {"version": version, "seed": seed, "messages": messages, "queries": queries}
    dataset["sha256"] = hashlib.sha256(dumps(dataset).encode()).hexdigest()
    return dataset


class GoldProvider:
    def __init__(self, records, delegate):
        self.records, self.delegate, self.settings = records, delegate, delegate.settings

    def extract(self, source, context):
        facts = self.records[source["external_message_id"]]["gold_facts"]
        facts = __import__("json").loads(dumps(facts).replace('"CURRENT"', dumps(str(source["id"]))))
        return ExtractionResult.model_validate(
            {"decision": "KEEP" if facts else "SKIP", "reason_code": "GOLD", "facts": facts}
        )

    def embed(self, texts):
        return self.delegate.embed(texts)


def fingerprint(fact):
    # Exact representation matching, not semantic correctness or independent annotation.
    def entity_name(name):
        return "用户" if name in ("我", "本人", "用户") else name

    subject = fact.get("subject_name", fact.get("subject", {}).get("name", "我"))
    speaker = fact.get("speaker_name", fact.get("speaker", {}).get("name", "我"))
    return (
        entity_name(subject),
        entity_name(speaker),
        fact["predicate"],
        "literal" if fact.get("object_literal") is not None else "entity",
        fact.get("object_literal")
        if fact.get("object_literal") is not None
        else fact.get(
            "object_name", fact.get("object_entity", {}).get("name") if fact.get("object_entity") else None
        ),
        fact.get("polarity", "POSITIVE"),
        fact.get("modality", "ASSERTED"),
    )


def bootstrap_story_delta(rows, left, right, metric="complete", repetitions=2000, seed=20261116):
    groups = defaultdict(list)
    for row in rows:
        if row["variant"] in (left, right) and row[metric] is not None:
            groups[row["story"]].append(row)
    deltas = []
    for group in groups.values():
        by_query = defaultdict(dict)
        for row in group:
            by_query[row["query_id"]][row["variant"]] = row[metric]
        paired = [
            values[left] - values[right] for values in by_query.values() if left in values and right in values
        ]
        if paired:
            deltas.append(float(np.mean(paired)))
    if not deltas:
        return None
    rng = np.random.default_rng(seed)
    values = np.array(deltas)
    samples = np.mean(values[rng.integers(0, len(values), size=(repetitions, len(values)))], axis=1)
    return {
        "mean_delta": float(values.mean()),
        "ci95": list(map(float, np.percentile(samples, [2.5, 97.5]))),
        "stories": len(values),
    }


def metrics(required, acceptable, selected):
    gold, support, got = set(required), set(acceptable), set(selected)
    return {
        "recall": len(gold & got) / len(gold) if gold else None,
        "complete": float(gold <= got) if gold else None,
        "precision": len(support & got) / len(got) if gold and got else (0.0 if gold else None),
    }


def run_associative_benchmark(
    settings,
    dataset,
    output,
    lanes=("gold", "automatic"),
    max_calls=None,
    variants=tuple(VARIANTS),
    answers=False,
    resume=False,
    evaluation_provider=None,
):
    if settings.provider == "cloud" and max_calls is None:
        raise ValueError("cloud benchmark requires explicit max_calls")
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists() and not resume:
        raise ValueError("evaluation output exists; use --resume or a new directory")
    package = Path(__file__).parent
    execution = {
        "lanes": list(lanes),
        "variants": list(variants),
        "answers": answers,
        "provider": settings.provider,
        "llm_model": settings.llm_model,
        "embedding_id": settings.embedding_id,
        "cache_only": bool(evaluation_provider and evaluation_provider.cache_only),
        "prompts": {
            name: hashlib.sha256((package / "prompts" / name).read_bytes()).hexdigest()
            for name in (settings.extraction_prompt, settings.answer_prompt, settings.verification_prompt)
        },
        "implementation": {
            name: hashlib.sha256((package / name).read_bytes()).hexdigest()
            for name in (
                "ingestion.py",
                "worker.py",
                "providers.py",
                "answers.py",
                "entities.py",
                "predicates.py",
            )
        },
    }
    budget = (
        evaluation_provider.budget
        if evaluation_provider
        else (
            RequestBudget(output.with_suffix(".budget.sqlite"), "benchmark", max_calls) if max_calls else None
        )
    )
    if evaluation_provider and (
        evaluation_provider.settings.embedding_id != settings.embedding_id
        or (settings.provider == "cloud" and (budget is None or budget.limit != max_calls))
    ):
        raise ValueError("injected evaluation provider model or budget mismatch")
    if settings.provider == "cloud" and budget and budget.used >= max_calls:
        raise ProviderError("call_budget_exhausted")
    provider = evaluation_provider or EvaluationProvider(
        settings, output.with_suffix(".cache.sqlite"), budget
    )
    db = Database(settings)
    db.check()
    report = {
        "algorithm_version": VERSION,
        "dataset": dataset["version"],
        "dataset_sha256": dataset["sha256"],
        "seed": dataset["seed"],
        "provider_mode": settings.provider,
        "embedding_id": settings.embedding_id,
        "execution": execution,
        "machine": platform.platform(),
        "numpy": np.__version__,
        "variants": VARIANTS,
        "status": "running",
        "lanes": {},
        "limitations": [
            "offline hashing and fixtures do not measure semantic model quality",
            "specified .8/.2 RRF prevents graph-only nodes entering Top20 when base has >=20 candidates",
            "gold labels use fixed atomic decomposition; automatic decomposition mismatches remain extraction errors",
        ],
    }
    if resume and output.exists():
        previous = __import__("json").loads(output.read_text(encoding="utf-8"))
        if (
            previous["dataset_sha256"] != dataset["sha256"]
            or previous["embedding_id"] != settings.embedding_id
            or previous.get("execution") != execution
        ):
            raise ValueError("resume dataset/model mismatch")
        report = previous
        report["status"] = "running"
    report.setdefault("configuration_history", []).append(
        {
            "after_reserved_calls": budget.used if budget else 0,
            "llm_thinking": settings.llm_thinking,
            "request_timeout": settings.request_timeout,
            "llm_model": settings.llm_model,
        }
    )

    def save():
        report["calls"] = budget.used if budget else 0
        report["request_events"] = budget.events() if budget else []
        usage = Counter()
        for event in report["request_events"]:
            for key, value in event["usage"].items():
                if isinstance(value, (int, float)):
                    usage[key] += value
        report["usage"] = dict(usage) if budget else provider.usage
        output.write_text(dumps(report), encoding="utf-8")

    try:
        for lane in lanes:
            previous_lane = report["lanes"].get(lane)
            if (
                previous_lane
                and previous_lane.get("summary")
                and len(previous_lane["rows"]) == len(dataset["queries"]) * len(variants)
            ):
                continue
            if previous_lane and previous_lane.get("scopes"):
                from uuid import UUID

                tenant = UUID(previous_lane["tenant_id"])
                users = {i: UUID(s["subject_id"]) for i, s in enumerate(previous_lane["scopes"])}
            else:
                tenant, users = uuid4(), {i: uuid4() for i in range(4)}
            scopes = {
                (i, app): Identity(tenant_id=tenant, subject_id=users[i], source_app=app)
                for i in users
                for app in ("chat", "work-agent")
            }
            for scope in scopes.values():
                db.ensure_scope(scope)
            records = {m["id"]: m for m in dataset["messages"]}
            extractor = GoldProvider(records, provider) if lane == "gold" else provider
            worker = Worker(db, extractor)
            labels, sources, ingestion_failures = {}, {}, []
            rows = list(previous_lane.get("rows", [])) if previous_lane else []
            stats = {
                "tenant_id": str(tenant),
                "scopes": [s.model_dump(mode="json") for (i, app), s in scopes.items() if app == "chat"],
                "rows": rows,
                "ingestion_failures": ingestion_failures,
                "fmr": None,
                "fmr_status": "requires independent answer annotation",
                "answers_for_review": list(previous_lane.get("answers_for_review", []))
                if previous_lane
                else [],
                "messages": [],
            }
            report["lanes"][lane] = stats
            tp = fp = fn = 0
            for m in dataset["messages"]:
                scope = scopes[m["user"], m["app"]]
                correction = None
                prior = sources.get(m.get("correction_of"), [])
                if len(prior) == 1:
                    correction = {
                        "target_id": str(prior[0]),
                        "expected_version": 1,
                        "kind": "STATE_CHANGE",
                        "effective_at": m["sent_at"],
                    }
                body = MessageRequest(
                    **{k: m[k] for k in ("conversation_id", "project_id", "role", "text", "sent_at")},
                    external_message_id=m["id"],
                )
                accepted = submit_message(db, scope, body, correction)
                while True:
                    worker.run_once(scope)
                    with db.transaction(scope) as repo:
                        job = repo.one("SELECT * FROM job WHERE id=:id", id=accepted["job_id"])
                    if job["status"] in ("SUCCEEDED", "FAILED", "CANCELLED"):
                        break
                    time.sleep(0.05)
                if job["status"] != "SUCCEEDED":
                    ingestion_failures.append(
                        {"message_id": m["id"], "error": job["error_code"], "details": job["result"]}
                    )
                    if job["error_code"] == "call_budget_exhausted":
                        raise ProviderError("call_budget_exhausted")
                with db.transaction(scope) as repo:
                    facts = repo.rows(
                        "SELECT f.*,es.name AS subject_name,ep.name AS speaker_name,eo.name AS object_name FROM atomic_fact f JOIN memory_node n USING(id) JOIN entity es ON es.id=f.subject_entity_id JOIN entity ep ON ep.id=f.speaker_entity_id LEFT JOIN entity eo ON eo.id=f.object_entity_id WHERE n.source_id=:id ORDER BY f.id",
                        id=accepted["source_id"],
                    )
                sources[m["id"]] = [f["id"] for f in facts]
                stats["messages"].append(
                    {
                        "message_id": m["id"],
                        "source_id": accepted["source_id"],
                        "job_id": accepted["job_id"],
                        "job_status": job["status"],
                        "result": job["result"],
                        "facts": facts,
                    }
                )
                save()
                expected = Counter(fingerprint(f) for f in m["gold_facts"])
                actual = Counter(fingerprint(f) for f in facts)
                tp += sum((expected & actual).values())
                fp += sum((actual - expected).values())
                fn += sum((expected - actual).values())
                available = list(zip(m["fact_labels"], m["gold_facts"], strict=True))
                for fact in facts:
                    match = next(
                        (
                            (label, gold)
                            for label, gold in available
                            if fingerprint(fact) == fingerprint(gold)
                        ),
                        None,
                    )
                    labels[fact["id"]] = match[0] if match else f"unmatched:{fact['id']}"
                    if match:
                        available.remove(match)
            stats["extraction_precision"] = tp / (tp + fp) if tp + fp else None
            stats["extraction_recall"] = tp / (tp + fn) if tp + fn else None
            mention_counts = {"facts": 0, "with_resolved_mentions": 0}
            for scope in (scopes[i, "chat"] for i in users):
                with db.transaction(scope) as repo:
                    counted = repo.one("""SELECT count(*) AS facts,count(*) FILTER(WHERE EXISTS(
                      SELECT 1 FROM fact_entity_mention m WHERE m.fact_id=f.id AND m.resolution='RESOLVED'))
                      AS with_resolved_mentions FROM atomic_fact f JOIN memory_node n USING(id)
                      WHERE n.status IN ('ACTIVE','SUPERSEDED','DISPUTED')""")
                for key in mention_counts:
                    mention_counts[key] += counted[key]
            stats["mention_coverage"] = {
                **mention_counts,
                "ratio": mention_counts["with_resolved_mentions"] / mention_counts["facts"]
                if mention_counts["facts"]
                else None,
            }
            save()
            for q in dataset["queries"]:
                scope = scopes[q["user"], "chat"]
                candidate_signature = None
                for variant in variants:
                    prior_rows = [r for r in rows if r["query_id"] == q["id"] and r["variant"] == variant]
                    prior_answers = [a for a in stats["answers_for_review"] if a["query_id"] == q["id"]]
                    if prior_rows and (not (answers and variant == "I") or prior_answers):
                        continue
                    # A previous failure after retrieval but before answer verification
                    # must finish that question without duplicating completed results.
                    rows[:] = [r for r in rows if not (r["query_id"] == q["id"] and r["variant"] == variant)]
                    request = RecallRequest(
                        query=q["query"],
                        project_id=q["project_id"],
                        conversation_id=q.get("conversation_id"),
                        as_of=q["as_of"],
                        explain=True,
                        mode=VARIANTS[variant]
                        if variant in "ABCD"
                        else "associative_hopfield"
                        if variant in "GIJ"
                        else "associative",
                    )
                    result = (
                        retrieve(db, scope, provider, request)
                        if variant in "ABCD"
                        else retrieve_associative(db, scope, provider, request, variant)
                    )
                    selected = [labels[e["fact"]["id"]] for e in result["evidence"]]
                    measured = metrics(q["required_fact_ids"], q["acceptable_supporting_fact_ids"], selected)
                    explanation = result.get("explanation", {})
                    signature = (
                        hashlib.sha256(
                            dumps(sorted(map(str, explanation.get("candidate_ids", [])))).encode()
                        ).hexdigest()
                        if explanation
                        else None
                    )
                    if variant in "EFGHIJ":
                        if candidate_signature is None:
                            candidate_signature = signature
                        if candidate_signature != signature:
                            raise ValueError("ablation candidate pool changed")
                    candidates = {labels.get(i) for i in explanation.get("candidate_ids", [])}
                    reachable = {labels.get(i) for i in explanation.get("reachable_ids", [])}
                    required = set(q["required_fact_ids"])
                    rows.append(
                        {
                            "query_id": q["id"],
                            "story": q["story"],
                            "split": q["split"],
                            "category": q["category"],
                            "variant": variant,
                            **measured,
                            "selected": selected,
                            "retrieved_fact_ids": [e["fact"]["id"] for e in result["evidence"]],
                            "gold": q["required_fact_ids"],
                            "candidate_complete": float(required <= candidates)
                            if required and explanation
                            else None,
                            "reachable_complete": float(required <= reachable)
                            if required and explanation
                            else None,
                            "candidate_count": explanation.get("candidate_count"),
                            "graph_nodes": explanation.get("graph_nodes"),
                            "graph_edges": explanation.get("graph_edges"),
                            "graph_truncated": result.get("graph_truncated", False),
                            "timings_ms": result["timings_ms"],
                            "degraded_reason": result.get("degraded_reason"),
                            "drift_guard_triggered": any(
                                h["stop_reason"] == "drift_guard"
                                for h in explanation.get("hopfield", {}).values()
                            )
                            if explanation
                            else None,
                        }
                    )
                    if answers and variant == "I":
                        answer_started = time.perf_counter()
                        stats["answers_for_review"].append(
                            {
                                "query_id": q["id"],
                                "answer": provider.answer(q["query"], result["evidence"]),
                                "evidence": result["evidence"],
                                "answer_ms": (time.perf_counter() - answer_started) * 1000,
                            }
                        )
                save()
            stats["summary"] = summarize(rows)
            subset = [r for r in rows if r["split"] == "test" and r["category"] in ("two_hop", "three_hop")]
            stats["paired_bootstrap"] = {
                f"{left}-{right}": bootstrap_story_delta(subset, left, right)
                for left, right in (("I", "A"), ("I", "D"), ("I", "F"), ("I", "H"), ("H", "D"))
            }
            save()
        report["status"] = "complete"
    except ProviderError as error:
        report["status"] = "stopped"
        report["error"] = error.code
    except Exception as error:
        report["status"] = "interrupted"
        report["error"] = type(error).__name__
        raise
    finally:
        save()
        db.engine.dispose()
    return report


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["split"] + ":" + row["variant"]].append(row)
        groups[row["split"] + ":" + row["variant"] + ":" + row["category"]].append(row)
    report = {}
    for group, entries in groups.items():
        out = {
            key: float(np.mean([r[key] for r in entries if r[key] is not None]))
            if any(r[key] is not None for r in entries)
            else None
            for key in ("recall", "complete", "precision", "candidate_complete", "reachable_complete")
        }
        values = [r["timings_ms"].get("local_retrieval", 0) for r in entries]
        out["local_ms"] = {f"p{p}": float(np.percentile(values, p)) for p in (50, 95, 99)}
        out["queries"] = len(entries)
        out["graph_truncation_rate"] = sum(r["graph_truncated"] for r in entries) / len(entries)
        report[group] = out
    return report
