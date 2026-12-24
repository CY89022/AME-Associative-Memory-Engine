import argparse
import json
from pathlib import Path
from uuid import uuid4

from ame.client import MemoryClient
from ame.config import Settings
from ame.evaluation import generate_dataset, run_benchmark
from ame.providers import Provider
from ame.storage import dumps


def main():
    parser = argparse.ArgumentParser(description="AME baseline CLI")
    commands = parser.add_subparsers(dest="command", required=True)
    gen2 = commands.add_parser("generate-v2")
    gen2.add_argument("--output", default="data/synthetic-v2.json")
    bench2 = commands.add_parser("benchmark-v2")
    bench2.add_argument("--dataset", default="data/synthetic-v2.json")
    bench2.add_argument("--output", default="results/associative-offline.json")
    bench2.add_argument("--lane", choices=["gold", "automatic", "both"], default="both")
    bench2.add_argument("--max-calls", type=int)
    bench2.add_argument("--resume", action="store_true")
    backfill = commands.add_parser("backfill-mentions")
    backfill.add_argument("--batch-size", type=int, default=200)
    generate = commands.add_parser("generate")
    generate.add_argument("--output", default="data/synthetic-v1.json")
    bench = commands.add_parser("benchmark")
    bench.add_argument("--dataset", default="data/synthetic-v1.json")
    bench.add_argument("--output", default="results/baseline.json")
    bench.add_argument("--max-calls", type=int)
    bench.add_argument("--lane", choices=["gold", "automatic", "both"], default="both")
    bench.add_argument("--answers", action="store_true")
    demo = commands.add_parser("demo")
    demo.add_argument("--url", default="http://127.0.0.1:8000")
    demo.add_argument("--key", default="demo-personal")
    recall = commands.add_parser("recall")
    recall.add_argument("query")
    recall.add_argument("--url", default="http://127.0.0.1:8000")
    recall.add_argument("--key", default="demo-personal")
    recall.add_argument("--answer", action="store_true")
    recall.add_argument(
        "--mode",
        choices=[
            "hybrid",
            "lexical_only",
            "dense_only",
            "hybrid_no_context",
            "associative",
            "associative_hopfield",
        ],
        default="hybrid",
    )
    recall.add_argument("--cue-mode", choices=["local", "llm"], default="local")
    recall.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if args.command == "generate-v2":
        from ame.associative_evaluation import generate_dataset_v2

        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps(generate_dataset_v2()), encoding="utf-8")
        print(dumps({"messages": 1000, "queries": 300, "output": str(path)}))
    elif args.command == "benchmark-v2":
        from ame.associative_evaluation import run_associative_benchmark

        dataset = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        lanes = ("gold", "automatic") if args.lane == "both" else (args.lane,)
        report = run_associative_benchmark(Settings(), dataset, args.output, lanes, args.max_calls, resume=args.resume)
        print(dumps({"output": args.output, "status": report["status"], "calls": report["calls"]}))
    elif args.command == "backfill-mentions":
        from ame.mentions import backfill_batch
        from ame.storage import Database

        settings = Settings()
        db = Database(settings)
        scopes = {(v.tenant_id, v.subject_id): v for v in settings.api_keys.values()}
        for scope in scopes.values():
            while True:
                result = backfill_batch(db, scope, min(200, max(1, args.batch_size)))
                print(dumps(result))
                if result["complete"]:
                    break
    elif args.command == "generate":
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(dumps(generate_dataset()), encoding="utf-8")
        print(f"Generated 1000 messages / 200 questions: {path}")
    elif args.command == "benchmark":
        data = json.loads(Path(args.dataset).read_text(encoding="utf-8"))
        lanes = ("gold", "automatic") if args.lane == "both" else (args.lane,)
        report = run_benchmark(Settings(), data, args.output, args.max_calls, lanes, args.answers)
        print(dumps({"output": args.output, "mode": report["provider_mode"], "calls": report["calls"]}))
    elif args.command == "recall":
        with MemoryClient(args.url, args.key) as client:
            result = client.recall(args.query, mode=args.mode, cue_mode=args.cue_mode, explain=args.explain)
            print(dumps(result))
            if args.answer:
                print(dumps(Provider(Settings()).answer(args.query, result["evidence"])))
    else:
        with MemoryClient(args.url, args.key) as client:
            tag = str(uuid4())
            source = client.submit(
                external_message_id=tag,
                conversation_id=tag,
                project_id=tag,
                role="user",
                text="我的回答风格是详细。",
                sent_at="2026-11-10T08:00:00+00:00",
            )
            first = client.wait(source["job_id"])
            if first["status"] != "SUCCEEDED" or not first["result"]["fact_ids"]:
                raise RuntimeError(dumps(first))
            fid = first["result"]["fact_ids"][0]
            changed = client.request(
                "POST",
                "/v1/memory/corrections",
                json={
                    "target_id": fid,
                    "text": "我的回答风格是简洁。",
                    "kind": "STATE_CHANGE",
                    "effective_at": "2026-11-15T08:00:00+00:00",
                    "expected_version": 1,
                    "idempotency_key": tag,
                },
            )
            second = client.wait(changed["job_id"])
            if second["status"] != "SUCCEEDED":
                raise RuntimeError(dumps(second))
            print(
                dumps(
                    {
                        "current": client.recall("回答风格", project_id=tag),
                        "historical": client.recall(
                            "回答风格", project_id=tag, as_of="2026-11-12T08:00:00+00:00"
                        ),
                    }
                )
            )
            for sid in (changed["source_id"], source["source_id"]):
                deletion = client.request("DELETE", f"/v1/memory/sources/{sid}")
                print(dumps(client.wait(deletion["purge_job_id"])))
            print(dumps({"after_delete": client.recall("回答风格", project_id=tag)}))


if __name__ == "__main__":
    main()
