"""Reproducible offline B8-B13 run. No cloud calls are possible in this command."""

import argparse
import json
import os
import platform
import shutil
import time
from pathlib import Path
from uuid import UUID

import numpy as np

from ame.ablation import digest, evaluate_controls
from ame.associative_evaluation import bootstrap_story_delta, fingerprint, metrics, run_associative_benchmark
from ame.associative_math import ProjectedEdge, propagate, rank_graph_budget
from ame.budget import EvaluationProvider
from ame.config import Identity, Settings
from ame.dataset_v22 import generate
from ame.domain import RecallRequest
from ame.retrieval import retrieve
from ame.storage import Database, dumps


def write_report(path, report):
    """Keep the previous checkpoint intact across transient Windows file locks."""
    temporary = path.with_suffix(path.suffix + ".tmp")
    content = dumps(report)
    for attempt in range(10):
        try:
            temporary.write_text(content, encoding="utf-8")
            temporary.replace(path)
            return
        except OSError:
            if attempt == 9:
                raise
            time.sleep(0.1)


def mean(entries, metric):
    values = [r[metric] for r in entries if r.get(metric) is not None]
    return sum(values) / len(values) if values else None


def strongest_baseline(rows):
    dev = [r for r in rows if r["split"] == "dev" and r["main_retrieval"]]
    return max(
        ("A", "B", "C", "D", "E"),
        key=lambda v: (mean([r for r in dev if r["variant"] == v], "complete") or 0, -"ABCDE".index(v)),
    )


def replay_environment():
    # BM25 sums query terms from a set. Freeze interpreter hash order as part
    # of the experiment, so raw floating-point feature digests are reproducible.
    if os.environ.get("PYTHONHASHSEED") != "0":
        raise ValueError("start benchmark with PYTHONHASHSEED=0 for reproducible raw feature digests")
    return {
        "python_hash_seed": "0",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "threads": {
            k: os.environ.get(k, "default")
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
    }


def controlled_missing_evidence():
    """Deliberately missing input, explicitly separate from natural retrieval."""
    from ame.ablation import direct_join_scores

    base = [f"base-{i:02}" for i in range(30)]
    nodes = base + ["bridge", "required", "disconnected"]
    edges = [
        ProjectedEdge(base[0], "bridge", "SHARED_ENTITY", 0.55, 0.55),
        ProjectedEdge("bridge", "required", "SHARED_ENTITY", 0.55, 0.55),
    ]
    seeds = {base[0]: 1.0}
    direct = rank_graph_budget(base, direct_join_scores(base, seeds, edges))
    energy = dict(zip(nodes, map(float, propagate(nodes, edges, seeds).propagated_energy), strict=True))
    selected = rank_graph_budget(base, energy)
    deleted_nodes = base + ["required", "disconnected"]
    deleted = dict(
        zip(deleted_nodes, map(float, propagate(deleted_nodes, [], seeds).propagated_energy), strict=True)
    )
    assert "required" not in direct and "required" in selected and energy["disconnected"] == 0
    assert deleted["required"] == 0
    return {
        "kind": "controlled_candidate_omission_not_natural_gain",
        "input_sha256": digest({"base": base, "nodes": nodes}),
        "join_top20": direct,
        "propagation_top20": selected,
        "propagation_energy": energy,
        "after_bridge_deletion_energy": deleted,
        "passed": True,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/mvp-b-acceptance")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--reuse-ingestion", type=Path, help="Reuse an identical frozen message corpus; queries may differ"
    )
    parser.add_argument("--cache-only", action="store_true")
    parser.add_argument(
        "--replay", action="store_true", help="Write a separate replay and compare selected results"
    )
    args = parser.parse_args()
    if args.replay and not (args.cache_only and args.resume):
        parser.error("--replay requires --resume --cache-only")
    replay_environment()
    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    settings = Settings()
    if settings.provider != "offline":
        raise SystemExit("offline-only benchmark")
    dataset = generate()
    dataset_path = out / "dataset.json"
    if dataset_path.exists():
        if (
            not args.resume
            or json.loads(dataset_path.read_text(encoding="utf-8"))["sha256"] != dataset["sha256"]
        ):
            raise ValueError("output already exists or dataset changed; use a new directory")
    else:
        dataset_path.write_text(dumps(dataset), encoding="utf-8")
    loaded_path = out / "ingestion.json"
    if args.reuse_ingestion and not loaded_path.exists():
        original = json.loads((args.reuse_ingestion / "dataset.json").read_text(encoding="utf-8"))
        loaded = json.loads((args.reuse_ingestion / "ingestion.json").read_text(encoding="utf-8"))
        if (
            digest(original["messages"]) != digest(dataset["messages"])
            or loaded["embedding_id"] != settings.embedding_id
        ):
            raise ValueError("reuse corpus/model mismatch")
        if loaded["dataset_sha256"] != original["sha256"] or loaded["status"] != "complete":
            raise ValueError("reuse ingestion is not a completed frozen input")
        loaded["reused_from"] = {
            "path": str(args.reuse_ingestion),
            "dataset_sha256": original["sha256"],
            "corpus_sha256": digest(dataset["messages"]),
        }
        loaded["dataset_sha256"] = dataset["sha256"]
        loaded_path.write_text(dumps(loaded), encoding="utf-8")
        shutil.copyfile(args.reuse_ingestion / "ingestion.cache.sqlite", out / "ingestion.cache.sqlite")
    if (args.resume or args.reuse_ingestion) and loaded_path.exists():
        loaded = json.loads(loaded_path.read_text(encoding="utf-8"))
        if loaded["dataset_sha256"] != dataset["sha256"] or loaded["embedding_id"] != settings.embedding_id:
            raise ValueError("resume input mismatch")
    else:
        loaded = run_associative_benchmark(settings, dataset, loaded_path, variants=())
    if loaded["status"] != "complete":
        raise RuntimeError("ingestion incomplete; inspect ingestion report")
    evaluate_loaded(
        settings,
        dataset,
        loaded,
        out,
        out / "ingestion.cache.sqlite",
        cache_only=args.cache_only,
        resume=args.resume,
        replay=args.replay,
    )


def evaluate_loaded(
    settings,
    dataset,
    loaded,
    out,
    cache_path,
    *,
    lanes=("gold", "automatic"),
    cache_only=True,
    resume=False,
    replay=False,
):
    """Shared frozen-input ablations for offline and real-vector evaluations."""
    runtime = replay_environment()
    if loaded["status"] != "complete" or loaded["dataset_sha256"] != dataset["sha256"]:
        raise ValueError("completed matching ingestion required")
    if loaded["embedding_id"] != settings.embedding_id:
        raise ValueError("embedding model mismatch")
    if settings.provider == "cloud" and not cache_only:
        raise ValueError("cloud ablations require cache-only vectors")
    db = Database(settings)
    provider = EvaluationProvider(settings, cache_path, cache_only=cache_only)
    report_path = out / ("ablation-replay.json" if replay else "ablation.json")
    report = (
        json.loads(report_path.read_text(encoding="utf-8"))
        if resume and report_path.exists()
        else {
            "dataset_sha256": dataset["sha256"],
            "embedding_id": settings.embedding_id,
            "provider": settings.provider,
            "status": "running",
            "calls": 0,
            "runtime": runtime,
            "rows": [],
            "fmr": None,
            "limitations": [
                "offline lexical-hash vectors are not semantic model evidence",
                "offline fixtures are limited; cloud automatic exact matches are not semantic labels",
                "shared_controls_ms measures the whole comparison, not per-mode latency",
            ],
        }
    )
    assert report["dataset_sha256"] == dataset["sha256"] and report["embedding_id"] == settings.embedding_id
    if report.get("runtime") != runtime:
        raise ValueError("resume runtime mismatch; use a new run")
    records = {m["id"]: m for m in dataset["messages"]}
    completed = {(r["lane"], r["query_id"]) for r in report["rows"]}
    for lane in lanes:
        info = loaded["lanes"][lane]
        scopes = [Identity.model_validate(s) for s in info["scopes"]]
        labels = {}
        for message in info["messages"]:
            expected = list(
                zip(
                    records[message["message_id"]]["fact_labels"],
                    records[message["message_id"]]["gold_facts"],
                    strict=True,
                )
            )
            for fact in message["facts"]:
                match = next(
                    ((label, gold) for label, gold in expected if fingerprint(fact) == fingerprint(gold)),
                    None,
                )
                labels[UUID(str(fact["id"]))] = match[0] if match else "unmatched:" + str(fact["id"])
                if match:
                    expected.remove(match)
        for q in sorted(dataset["queries"], key=lambda q: q["split"] != "dev"):
            if (lane, q["id"]) in completed:
                continue
            if q["split"] == "test" and lane not in report.get("frozen_dev_selection", {}):
                dev_rows = [r for r in report["rows"] if r["lane"] == lane and r["split"] == "dev"]
                report.setdefault("frozen_dev_selection", {})[lane] = {
                    "baseline": strongest_baseline(dev_rows),
                    "dev_results_sha256": digest(dev_rows),
                    "dev_queries": len({r["query_id"] for r in dev_rows}),
                    "test_rows_at_freeze": sum(
                        r["lane"] == lane and r["split"] == "test" for r in report["rows"]
                    ),
                    "parameters": {
                        "k": 20,
                        "base_fraction": 0.75,
                        "seed_cap": 30,
                        "graph_nodes": 500,
                        "graph_edges": 5000,
                        "fanout": 20,
                        "hopfield_steps": [0, 3],
                    },
                }
                write_report(report_path, report)
            request = RecallRequest(
                query=q["query"],
                project_id=q["project_id"],
                conversation_id=q.get("conversation_id"),
                as_of=q["as_of"],
                explain=True,
            )
            scope = scopes[q["user"]]
            results, timing = evaluate_controls(db, scope, provider, request)
            if lane == "gold" and q["main_retrieval"] and timing["visible_facts"] < 100:
                raise ValueError("main benchmark corpus too small")
            for key, mode in zip(
                "ABCD", ("dense_only", "lexical_only", "hybrid_no_context", "hybrid"), strict=True
            ):
                response = retrieve(db, scope, provider, request.model_copy(update={"mode": mode}))
                results[key] = {
                    "selected_ids": [e["fact"]["id"] for e in response["evidence"]],
                    "timings_ms": response["timings_ms"],
                }
            batch = []
            for variant, result in results.items():
                chosen = [labels.get(i, "unmatched:" + str(i)) for i in result["selected_ids"]]
                candidates = {labels.get(i) for i in result.get("candidate_ids", [])}
                reachable = {labels.get(i) for i in result.get("reachable_ids", [])}
                gold, acceptable = set(q["required_fact_ids"]), set(q["acceptable_supporting_fact_ids"])
                outside = set(chosen) - candidates if "candidate_ids" in result else set()
                batch.append(
                    {
                        "lane": lane,
                        "query_id": q["id"],
                        "story": q["story"],
                        "split": q["split"],
                        "category": q["category"],
                        "wording": q.get("wording", "literal"),
                        "main_retrieval": q["main_retrieval"],
                        "variant": variant,
                        "selected": chosen,
                        **metrics(gold, acceptable, chosen),
                        **timing,
                        "candidate_complete": float(gold <= candidates)
                        if gold and "candidate_ids" in result
                        else None,
                        "reachable_complete": float(gold <= reachable)
                        if gold and "reachable_ids" in result
                        else None,
                        "graph_outside_selected": len(outside),
                        "graph_outside_required": len(outside & gold),
                        "graph_outside_irrelevant": len(outside - acceptable),
                        "reachable_required_not_selected": len((gold & reachable) - set(chosen)),
                        **{
                            k: v
                            for k, v in result.items()
                            if k not in ("selected_ids", "candidate_ids", "reachable_ids")
                        },
                    }
                )
            report["rows"].extend(batch)
            write_report(report_path, report)
            if len(report["rows"]) % 170 == 0:
                print(dumps({"lane": lane, "query": q["id"], "rows": len(report["rows"])}), flush=True)
    summaries = {}
    for lane in lanes:
        rows = [r for r in report["rows"] if r["lane"] == lane]
        dev = [r for r in rows if r["split"] == "dev" and r["main_retrieval"]]
        variants = sorted({r["variant"] for r in rows})

        # Selection uses dev only. Tie prefers simple established baseline.
        strongest = strongest_baseline(dev)
        assert report["frozen_dev_selection"][lane]["baseline"] == strongest
        test = [r for r in rows if r["split"] == "test" and r["main_retrieval"]]
        multi = [r for r in test if r["category"] in ("two_hop", "three_hop")]
        summaries[lane] = {
            "strongest_dev_baseline": strongest,
            "test_main": {
                v: {
                    m: mean([r for r in test if r["variant"] == v], m)
                    for m in (
                        "recall",
                        "complete",
                        "precision",
                        "candidate_complete",
                        "reachable_complete",
                        "graph_outside_required",
                    )
                }
                for v in variants
            },
            "paired_bootstrap": {
                a + "-" + b: bootstrap_story_delta(multi, a, b)
                for a, b in (
                    ("SPREAD", "JOIN"),
                    ("SPREAD", strongest),
                    ("HP3", "HP0"),
                    ("FIXED3", "FIXED0"),
                    ("HP3", "SPREAD"),
                )
            },
            "paired_bootstrap_metrics": {
                metric: {
                    a + "-" + b: bootstrap_story_delta(multi, a, b, metric=metric)
                    for a, b in (
                        ("SPREAD", "JOIN"),
                        ("SPREAD", strongest),
                        ("SPREAD", "A"),
                        ("HP3", "HP0"),
                        ("FIXED3", "FIXED0"),
                    )
                }
                for metric in ("recall", "precision")
            },
            "semantic_extraction_precision": None,
            "semantic_extraction_recall": None,
            "fmr": None,
        }
    report.update(status="complete", summary=summaries)
    report["controlled_missing_evidence"] = controlled_missing_evidence()
    if replay:
        original = json.loads((out / "ablation.json").read_text(encoding="utf-8"))

        def selections(run):
            return {
                (r["lane"], r["query_id"], r["variant"]): (
                    r["selected"],
                    r.get("input_sha256"),
                    r.get("graph_sha256"),
                )
                for r in run["rows"]
            }

        if selections(original) != selections(report):
            raise ValueError("read-only replay results changed")
        report["replay_matches"] = True
    write_report(report_path, report)
    db.engine.dispose()
    print(dumps({"status": "complete", "rows": len(report["rows"])}))
    return report


if __name__ == "__main__":
    main()
