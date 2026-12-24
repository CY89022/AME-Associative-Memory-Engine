"""Prepared 20-message / 12-query smoke. Running requires a fresh explicit budget."""

import argparse
from pathlib import Path

from ame.associative_evaluation import generate_dataset_v2, run_associative_benchmark
from ame.config import Settings
from ame.storage import dumps


def smoke_dataset():
    import hashlib

    # Freeze the approved smoke fixture, including the discovered task/object-slot trap.
    dataset = generate_dataset_v2(version="synthetic-v2")
    dataset["messages"] = dataset["messages"][:20]
    # Add explicit place and antecedent cases while preserving the bridge questions.
    replacements = {
        0: "我在青禾水果店记录：我的采购记录晨星000号注明供应商是青禾000号。",
        1: "青禾000号的负责人陈明说交接任务为远帆000号。",
        9: "他计划明天去青禾水果店取样品。",
    }
    for index, text in replacements.items():
        message = dataset["messages"][index]
        message["text"] = text
        facts = message["gold_facts"]
        if not facts:
            facts = [
                {
                    "subject": {"name": "陈明", "kind": "PERSON"},
                    "predicate": "commitment",
                    "object_literal": "去青禾水果店取样品",
                    "modality": "PLANNED",
                    "event_key": "main",
                    "time_expression": "明天",
                    "entity_mentions": [],
                }
            ]
            message["gold_facts"] = facts
            message["fact_labels"] = [message["id"] + "-f0"]
        for fact in facts:
            if index != 9:
                fact["object_literal"] = text
            if index == 1:
                fact["speaker"] = {"name": "陈明", "kind": "PERSON"}
            fact["source_spans"] = [{"source_id": "CURRENT", "start": 0, "end": len(text), "quote": text}]
            for mention in fact["entity_mentions"]:
                name = mention["entity"]["name"]
                mention["start"] = text.index(name)
                mention["end"] = mention["start"] + len(name)
            if "青禾水果店" in text:
                start = text.index("青禾水果店")
                fact["entity_mentions"].append(
                    {
                        "entity": {"name": "青禾水果店", "kind": "PLACE"},
                        "source_id": "CURRENT",
                        "start": start,
                        "end": start + 5,
                        "quote": "青禾水果店",
                        "role": "PLACE",
                    }
                )
    queries = []
    for story in range(2):
        sid = f"story-{story:03d}"
        base = next(q for q in dataset["queries"] if q["story"] == sid)
        anchor = f"晨星{story:03d}号"
        for i, (question, needed) in enumerate(
            [
                (f"采购记录{anchor}的供应商是谁？", [0]),
                (f"采购记录{anchor}的关联任务要用什么？", [0, 1, 2]),
                (f"采购记录{anchor}的关联任务在哪里验收？", [0, 1, 2, 3]),
                (f"我过去在{anchor}买过苹果吗？", []),
                (f"我在{anchor}买过火龙果吗？", []),
                ("我的回答风格是什么？", [4]),
            ]
        ):
            labels = [f"{sid}-m{j}-f0" for j in needed]
            queries.append(
                {
                    **base,
                    "id": f"{sid}-smoke-{i}",
                    "query": question,
                    "category": "unknown"
                    if not needed
                    else "temporal"
                    if i == 5
                    else "direct"
                    if i == 0
                    else "two_hop"
                    if i == 1
                    else "three_hop",
                    "project_id": sid if i == 5 else None,
                    "as_of": "2026-11-05T12:00:00+00:00" if i == 5 else None,
                    "required_fact_ids": labels,
                    "acceptable_supporting_fact_ids": labels,
                    "expected_answer_status": "SUPPORTED" if needed else "INSUFFICIENT",
                }
            )
    dataset["queries"] = queries
    dataset["version"] = "synthetic-v2-cloud-smoke"
    dataset["sha256"] = hashlib.sha256(
        dumps({k: v for k, v in dataset.items() if k != "sha256"}).encode()
    ).hexdigest()
    return dataset


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--max-calls", type=int, choices=range(1, 101))
    parser.add_argument("--output", default="results/mvp-b-cloud-smoke.json")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--thinking", choices=["enabled", "disabled"], default="disabled")
    args = parser.parse_args()
    dataset = smoke_dataset()
    if not args.execute:
        print(
            dumps(
                {
                    "status": "preview_no_requests",
                    "messages": len(dataset["messages"]),
                    "queries": len(dataset["queries"]),
                    "normal_estimate": 80,
                    "max_including_repairs": 100,
                    "query_texts": [q["query"] for q in dataset["queries"]],
                }
            )
        )
        return
    if args.max_calls is None:
        parser.error("--execute requires --max-calls after budget approval")
    settings = Settings(_env_file=".env.cloud")
    settings.llm_thinking = args.thinking
    settings.request_timeout = 120
    if settings.provider != "cloud" or "/ame_cloud" not in settings.database_url:
        raise SystemExit("Use the isolated ame_cloud database and cloud provider")
    Path(args.output).parent.mkdir(parents=True, exist_ok=True)
    report = run_associative_benchmark(
        settings,
        dataset,
        args.output,
        lanes=("automatic",),
        max_calls=args.max_calls,
        variants=tuple("CDEFGHIJ"),
        answers=True,
        resume=args.resume,
    )
    print(dumps({"status": report["status"], "calls": report["calls"], "output": args.output}))


if __name__ == "__main__":
    main()
