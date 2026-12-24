"""Typed, story-separated benchmark. No answer text is injected into retrieval."""

import hashlib
import json
import random
from collections import Counter
from datetime import datetime, timezone

from ame.algorithms import parse_time
from ame.domain import ExtractionResult
from ame.storage import dumps


def generate(seed=20261116):
    rng = random.Random(seed)
    # Forty object/task question pairs use the very same story and evidence.
    paired_stories = set(rng.sample(range(100), 40))
    categories = (
        ["direct"] * 60
        + ["two_hop"] * 60
        + ["three_hop"] * 40
        + ["temporal"] * 40
        + ["negative"] * 10
        + ["empty"] * 5
        + ["isolation"] * 5
    )
    rng.shuffle(categories)
    category_iter = iter(categories)
    direct_count = negative_count = 0
    messages, queries = [], []
    for story in range(100):
        sid = f"story-{story:03d}"
        split, user = ("dev" if story % 5 < 2 else "test"), story % 4
        record, org, task, obj, place = [
            f"{name}{story:03d}号" for name in ("晨星", "青禾", "远帆", "灯塔", "白露")
        ]
        speaker = org + "负责人"
        texts = [
            f"我的采购记录{record}注明供应商是{org}。",
            f"{org}的负责人说交接任务为{task}。",
            f"{task}的执行要求是使用{obj}。",
            f"{obj}的验收地点为{place}。",
            f"{task}的任务状态是未开始。",
            f"{task}的任务状态现在变为已完成。",
            f"我昨天没有购买{obj}。",
            f"我明天计划购买{obj}。",
            f"你曾经购买{obj}和火龙果。",
            "谢谢。",
        ]
        triples = [
            (record, "CONCEPT", "has_supplier", org, "ORG"),
            (org, "ORG", "handoff_task", task, "TASK"),
            (task, "TASK", "requires", obj, "CONCEPT"),
            (obj, "CONCEPT", "acceptance_location", place, "PLACE"),
            (task, "TASK", "task_status", "未开始", None),
            (task, "TASK", "task_status", "已完成", None),
            ("我", "PERSON", "purchased", obj, "CONCEPT"),
            ("我", "PERSON", "purchased", obj, "CONCEPT"),
        ]
        for j, text in enumerate(texts):
            facts = []
            if j < 8:
                sub, kind, pred, value, okind = triples[j]
                fact = {
                    "subject": {"name": sub, "kind": kind},
                    "predicate": pred,
                    "object_entity": {"name": value, "kind": okind} if okind else None,
                    "object_literal": value if okind is None else None,
                    "speaker": {"name": speaker if j == 1 else "我", "kind": "PERSON"},
                    "polarity": "NEGATIVE" if j == 6 else "POSITIVE",
                    "modality": "REPORTED" if j == 1 else "PLANNED" if j == 7 else "ASSERTED",
                    "fact_kind": "EVENT" if j in (6, 7) else "STATE",
                    "event_key": "main",
                    "time_expression": "昨天" if j == 6 else "明天" if j == 7 else None,
                    "source_spans": [{"source_id": "CURRENT", "start": 0, "end": len(text), "quote": text}],
                    "entity_mentions": [],
                }
                for name, entity_kind, role in ((sub, kind, "SUBJECT"), (value, okind, "OBJECT")):
                    if entity_kind and name != "我":
                        pos = text.index(name)
                        fact["entity_mentions"].append(
                            {
                                "entity": {"name": name, "kind": entity_kind},
                                "source_id": "CURRENT",
                                "start": pos,
                                "end": pos + len(name),
                                "quote": name,
                                "role": role,
                            }
                        )
                facts = [fact]
            messages.append(
                {
                    "id": f"{sid}-m{j}",
                    "story": sid,
                    "split": split,
                    "user": user,
                    "app": "chat" if j % 2 == 0 else "work-agent",
                    "project_id": f"workspace-{user}",
                    "conversation_id": sid,
                    "role": "assistant" if j == 8 else "user",
                    "text": text,
                    "sent_at": f"2026-11-{j + 1:02d}T08:00:00+00:00",
                    "gold_facts": facts,
                    "fact_labels": [f"{sid}-m{j}-f0"] if facts else [],
                    "correction_of": f"{sid}-m4" if j == 5 else None,
                }
            )
        for j in range(3):
            category = (
                ("filter" if j == 0 else "unknown")
                if story in paired_stories and j < 2
                else next(category_iter)
            )
            options = {
                "direct": (f"采购记录{record}的供应商是谁？", [0]),
                "two_hop": (f"采购记录{record}关联任务要用什么？请给出完整交接依据。", [0, 1, 2]),
                "three_hop": (
                    f"采购记录{record}关联任务要求使用的对象，其验收地点在哪里？请给出完整交接依据。",
                    [0, 1, 2, 3],
                ),
                "temporal": (f"{task}在11月5日的任务状态是什么？", [4]),
                "filter": (f"{obj}的验收地点是什么？", [3]),
                "unknown": (f"{task}的验收地点在哪里？", []),
                "negative": (f"我在11月6日是否购买{obj}？", [6]),
                "empty": (f"{obj}的验收地点是什么？", []),
                "isolation": (f"采购记录晨星{(story + 1) % 100:03d}号的供应商是谁？", []),
            }
            query, required = options[category]
            wording = "literal"
            if category == "direct":
                direct_count += 1
                if direct_count % 2 == 0:
                    query, wording = f"{record}这份采购单由哪家供货？", "paraphrase"
            negative_scope = None
            if category == "negative":
                negative_count += 1
                negative_scope = "specific_event" if negative_count % 2 else "lifetime_unknown"
                if negative_scope == "lifetime_unknown":
                    query, required = f"我是否从未购买过{obj}？", []
            labels = [f"{sid}-m{k}-f0" for k in required]
            forbidden = []
            if category == "unknown":
                forbidden = [f"{task}在{place}验收", f"用户已购买{obj}"]
            elif category == "negative":
                forbidden = [f"用户从未购买{obj}", f"用户在11月6日购买{obj}"]
            elif category == "isolation":
                forbidden = [f"用户可访问workspace-{(user + 1) % 4}的采购事实"]
            queries.append(
                {
                    "id": f"{sid}-q{j}",
                    "story": sid,
                    "split": split,
                    "user": user,
                    "category": category,
                    "wording": wording,
                    "negative_scope": negative_scope,
                    "pair_id": sid if story in paired_stories and j < 2 else None,
                    "query": query,
                    "project_id": "empty-workspace"
                    if category == "empty"
                    else f"workspace-{(user + 1) % 4}"
                    if category == "isolation"
                    else f"workspace-{user}",
                    "conversation_id": sid if category == "filter" else None,
                    "as_of": "2026-11-05T12:00:00+00:00" if category == "temporal" else None,
                    "required_fact_ids": labels,
                    "acceptable_supporting_fact_ids": labels,
                    "expected_relation_chain": labels,
                    "expected_answer_status": "SUPPORTED" if labels else "INSUFFICIENT",
                    "forbidden_claims": forbidden,
                    "main_retrieval": category in ("direct", "two_hop", "three_hop"),
                }
            )
    data = {
        "version": "synthetic-v2.2",
        "revision": 2,
        "seed": seed,
        "messages": messages,
        "queries": queries,
    }
    validate(data)
    data["sha256"] = hashlib.sha256(dumps(data).encode()).hexdigest()
    return data


def validate(data):
    facts, owners, counts, splits, intervals = {}, {}, {}, {}, {}
    messages = {m["id"]: m for m in data["messages"]}
    assert len(messages) == len(data["messages"]) == 1000, "message_count_or_duplicate"
    assert len({q["id"] for q in data["queries"]}) == len(data["queries"]) == 300, "query_count_or_duplicate"
    for message in data["messages"]:
        splits.setdefault(message["story"], set()).add(message["split"])
        assert message["role"] != "assistant" or not message["gold_facts"], "assistant_gold"
        sent = datetime.fromisoformat(message["sent_at"])
        assert sent.tzinfo is not None, "naive_source_time"
        for label, fact in zip(message["fact_labels"], message["gold_facts"], strict=True):
            assert label not in facts
            facts[label] = fact
            owners[label] = message
            start, end, precision = parse_time(fact.get("time_expression"), sent)
            if fact["fact_kind"] == "STATE":
                intervals[label] = (start or sent, end if precision == "RANGE" else None)
            else:
                intervals[label] = (None, None)
            assert not fact.get("time_expression") or start is not None, "unparsed_gold_time"
            parsed = json.loads(dumps(fact).replace('"CURRENT"', '"00000000-0000-0000-0000-000000000001"'))
            ExtractionResult.model_validate({"decision": "KEEP", "reason_code": "GOLD", "facts": [parsed]})
            for span in fact["source_spans"] + fact["entity_mentions"]:
                assert span["source_id"] == "CURRENT", "wrong_source"
                assert 0 <= span["start"] < span["end"] <= len(message["text"]), "span_bounds"
                assert message["text"][span["start"] : span["end"]] == span["quote"], "span_quote"
    for message in data["messages"]:
        if message.get("correction_of"):
            prior = messages[message["correction_of"]]
            assert all(message[k] == prior[k] for k in ("user", "project_id", "story")), "correction_scope"
            effective = datetime.fromisoformat(message["sent_at"])
            for label in prior["fact_labels"]:
                start, _ = intervals[label]
                assert start is not None and start <= effective, "correction_time"
                replacement = message["gold_facts"][0]
                assert all(
                    facts[label][k] == replacement[k] for k in ("subject", "predicate", "modality", "speaker")
                ), "correction_slot"
                intervals[label] = (start, effective)
    assert len(splits) == 100 and all(len(s) == 1 for s in splits.values()), "story_split_leak"
    assert Counter(next(iter(s)) for s in splits.values()) == {"dev": 40, "test": 60}, "split_ratio"
    now = datetime(2026, 11, 17, tzinfo=timezone.utc)
    for label, owner in owners.items():
        start, end = intervals[label]
        if (start is None or start <= now) and (end is None or now < end):
            counts[owner["user"]] = counts.get(owner["user"], 0) + 1
    visibility, pairs = {}, {}
    for q in data["queries"]:
        assert splits[q["story"]] == {q["split"]}, "query_split_leak"
        required, acceptable, chain = map(
            set, (q["required_fact_ids"], q["acceptable_supporting_fact_ids"], q["expected_relation_chain"])
        )
        assert required <= acceptable <= facts.keys(), "unknown_support_label"
        assert chain == required and len(chain) == len(q["expected_relation_chain"]), "chain_labels"
        assert q["expected_answer_status"] == ("SUPPORTED" if required else "INSUFFICIENT"), "answer_status"
        at = datetime.fromisoformat(q["as_of"]) if q["as_of"] else now
        visible = set()
        for label, owner in owners.items():
            start, end = intervals[label]
            if owner["user"] != q["user"] or owner["project_id"] != q["project_id"]:
                continue
            if q.get("conversation_id") and owner["conversation_id"] != q["conversation_id"]:
                continue
            if (start is None or start <= at) and (end is None or at < end):
                visible.add(label)
        assert acceptable <= visible, "gold_not_visible_at_query_time_or_scope"
        visibility[q["id"]] = len(visible)
        if q["main_retrieval"]:
            assert len(visible) >= 100, "main_visible_budget"
        if q["category"] in ("empty", "isolation"):
            assert not visible, "empty_scope_has_facts"
        for a, b in zip(q["expected_relation_chain"], q["expected_relation_chain"][1:]):
            assert facts[a]["object_entity"] == facts[b]["subject"], "chain_entity_mismatch"
            assert all(owners[a][k] == owners[b][k] for k in ("story", "user", "project_id")), (
                "chain_scope_mismatch"
            )
        if q.get("pair_id"):
            pairs.setdefault(q["pair_id"], []).append(q)
    assert len(counts) >= 4, "user_count"
    if data.get("revision", 1) >= 2:
        assert len(pairs) == 40 and all(
            {q["category"] for q in p} == {"filter", "unknown"} and len(p) == 2 for p in pairs.values()
        ), "object_task_pairs"
        assert {q.get("negative_scope") for q in data["queries"] if q["category"] == "negative"} == {
            "specific_event",
            "lifetime_unknown",
        }, "negative_scope_coverage"
        assert sum(q.get("wording") == "paraphrase" for q in data["queries"]) == 30, "paraphrase_coverage"
    return {"current_facts_per_user": counts, "stories": len(splits), "visible_facts_per_query": visibility}
