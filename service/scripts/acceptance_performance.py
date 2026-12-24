"""Restricted-role, offline latency study with diverse 10k-fact fixtures."""

import argparse
import hashlib
import json
import os
import platform
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from uuid import uuid4

import numpy as np

from ame.ablation import digest
from ame.algorithms import frequencies
from ame.config import Identity, Settings
from ame.domain import RecallRequest
from ame.providers import Provider
from ame.retrieval import retrieve
from ame.storage import Database, dumps


def performance_profile(settings, loaded, dataset, samples):
    return {
        "corpus_sha256": digest(dataset["messages"]),
        "scopes_sha256": digest(loaded["lanes"]["gold"]["scopes"]),
        "embedding_id": settings.embedding_id,
        "samples": samples,
        "warmup": 20,
        "threads": {
            k: os.environ.get(k, "default")
            for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
        },
        "retrieval_sha256": {
            name: hashlib.sha256(Path(name).read_bytes()).hexdigest()
            for name in (
                "ame/retrieval.py",
                "ame/associative.py",
                "ame/associative_math.py",
                "ame/graph.py",
                "ame/cues.py",
            )
        },
    }


def validate_resume(report, profile):
    if report.get("input_profile") != profile:
        raise ValueError("performance resume input/config mismatch; use a new directory")
    if report["samples"] != profile["samples"] or report["warmup"] != profile["warmup"]:
        raise ValueError("performance sample/warmup mismatch")
    for entry in report["measurements"].values():
        if len(entry["rows"]) != profile["samples"]:
            raise ValueError("incomplete performance sample group")


def capacity_fixture(db, provider, layout):
    """10k distinct claims and original texts; shared subject creates degree 9 or 9999."""
    scope = Identity(tenant_id=uuid4(), subject_id=uuid4(), source_app="capacity")
    db.ensure_scope(scope)
    rows, entities = [], {}
    goods = ("苹果", "香蕉", "梨", "桃", "橙子", "草莓", "葡萄", "柚子", "西瓜", "菠萝")
    for i in range(10000):
        group = 0 if layout == "hub" else i // 10
        name = f"采购组{group:04d}"
        if name not in entities:
            entities[name] = uuid4()
        value = f"{goods[i % 10]}批次{i:05d}"
        text = f"{name}采购了{value}。"
        rows.append(
            {
                "id": uuid4(),
                "source": uuid4(),
                "event": uuid4(),
                "proof": uuid4(),
                "entity": entities[name],
                "name": name,
                "value": value,
                "text": text,
                "tokens": frequencies(text),
                "hash": hashlib.sha256(text.encode()).hexdigest(),
            }
        )
    vectors = provider.embed([r["text"] for r in rows])
    for row, vector in zip(rows, vectors, strict=True):
        row["vector"] = dumps(vector)
    with db.transaction(scope) as r:
        r.lock_scope()
        r.insert("model_binding", {"model_id": db.settings.embedding_id})
        r.execute(
            "CREATE TEMP TABLE fixture (id uuid,source uuid,event uuid,proof uuid,entity uuid,name text,value text,text text,tokens jsonb,hash text,vector text) ON COMMIT DROP"
        )
        r.execute(
            "INSERT INTO fixture SELECT * FROM jsonb_populate_recordset(NULL::fixture,CAST(:rows AS jsonb))",
            rows=dumps(rows),
        )
        args = {"t": scope.tenant_id, "s": scope.subject_id}
        r.execute(
            """INSERT INTO entity(id,tenant_id,subject_id,kind,name,normalized,scope_key)
          SELECT DISTINCT entity,:t,:s,'ORG',name,name,'capacity' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO source_message(id,tenant_id,subject_id,source_app,external_message_id,conversation_id,role,text,payload_hash,sent_at,status)
          SELECT source,:t,:s,'capacity',id::text,'capacity','user',text,hash,'2026-11-01'::timestamptz,'PROCESSED' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO memory_node(id,tenant_id,subject_id,source_id,node_type,canonical_text,status)
          SELECT event,:t,:s,source,'EVENT','采购事件','ACTIVE' FROM fixture
          UNION ALL SELECT id,:t,:s,source,'FACT',text,'DRAFT' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO event(id,tenant_id,subject_id,event_key,time_precision)
          SELECT event,:t,:s,'main','UNKNOWN' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO atomic_fact(id,tenant_id,subject_id,subject_entity_id,predicate,object_literal,polarity,modality,speaker_entity_id,event_id,fact_kind,time_precision,slot_key,tokens)
          SELECT id,:t,:s,entity,'purchased',value,'POSITIVE','ASSERTED',entity,event,'EVENT','UNKNOWN',id::text,tokens FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO evidence(id,tenant_id,subject_id,fact_id,source_id,start_pos,end_pos,quote,role)
          SELECT proof,:t,:s,id,source,0,char_length(text),text,'SUPPORT' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO fact_entity_mention(id,tenant_id,subject_id,fact_id,entity_id,evidence_id,source_id,role,start_pos,end_pos,resolution,extractor_version)
          SELECT gen_random_uuid(),:t,:s,id,entity,proof,source,'SUBJECT',0,char_length(name),'RESOLVED','capacity-v2' FROM fixture""",
            **args,
        )
        r.execute(
            """INSERT INTO embedding(id,tenant_id,subject_id,model_id,vector)
          SELECT id,:t,:s,:model,vector::vector FROM fixture""",
            model=db.settings.embedding_id,
            **args,
        )
        r.execute(
            """INSERT INTO dependency(id,tenant_id,subject_id,parent_source_id,child_node_id)
          SELECT gen_random_uuid(),:t,:s,source,id FROM fixture
          UNION ALL SELECT gen_random_uuid(),:t,:s,source,event FROM fixture""",
            **args,
        )
        r.execute("UPDATE memory_node SET status='ACTIVE' WHERE id IN (SELECT id FROM fixture)")
        r.bump()
    return scope


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="results/mvp-b-acceptance")
    parser.add_argument("--samples", type=int, default=200)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if args.samples < 200:
        parser.error("acceptance measurement needs at least 200 samples")
    out = Path(args.output_dir)
    settings = Settings()
    if settings.provider != "offline":
        raise SystemExit("offline only")
    db, provider = Database(settings), Provider(settings)
    loaded = json.loads((out / "ingestion.json").read_text(encoding="utf-8"))
    dataset = json.loads((out / "dataset.json").read_text(encoding="utf-8"))
    if loaded["dataset_sha256"] != dataset["sha256"] or loaded["embedding_id"] != settings.embedding_id:
        raise ValueError("performance corpus/model mismatch")
    profile = performance_profile(settings, loaded, dataset, args.samples)
    scopes = [Identity.model_validate(s) for s in loaded["lanes"]["gold"]["scopes"]]
    path = out / "performance.json"
    if path.exists() and not args.resume:
        raise ValueError("performance output exists; use --resume or a new directory")
    report = (
        json.loads(path.read_text(encoding="utf-8"))
        if args.resume and path.exists()
        else {
            "status": "running",
            "provider": "offline",
            "samples": args.samples,
            "warmup": 20,
            "machine": platform.platform(),
            "processor": platform.processor(),
            "cpu_count": os.cpu_count(),
            "numpy": np.__version__,
            "threads": {
                k: os.environ.get(k, "default")
                for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS")
            },
            "measurements": {},
            "capacity_scopes": {},
            "calls": 0,
            "input_profile": profile,
        }
    )
    validate_resume(report, profile)
    report["status"] = "running"
    with db.transaction(scopes[0]) as r:
        report["database"] = r.one("SELECT version() v")["v"]

    def save():
        path.write_text(dumps(report), encoding="utf-8")

    for layout in ("1000_messages", "spread", "hub"):
        if layout == "1000_messages":
            active_scopes = scopes
        else:
            if layout not in report["capacity_scopes"]:
                report["capacity_scopes"][layout] = capacity_fixture(db, provider, layout).model_dump(
                    mode="json"
                )
                save()
            active_scopes = [Identity.model_validate(report["capacity_scopes"][layout])]
        if args.prepare_only:
            continue
        for mode in ("hybrid", "associative", "associative_hopfield"):
            for concurrency in (1, 4):
                key = f"{layout}:{mode}:c{concurrency}"
                if key in report["measurements"]:
                    continue

                def sample(i):
                    query = (
                        f"晨星{i % 100:03d}号采购交接任务"
                        if layout == "1000_messages"
                        else f"采购组{0 if layout == 'hub' else i % 1000:04d}采购苹果批次{i % 10000:05d}"
                    )
                    result = retrieve(
                        db,
                        active_scopes[i % len(active_scopes)],
                        provider,
                        RecallRequest(query=query, mode=mode, explain=True),
                    )
                    return {
                        "timings_ms": result["timings_ms"],
                        "graph": {
                            k: result.get("explanation", {}).get(k)
                            for k in ("graph_nodes", "graph_edges", "truncated_reasons")
                        },
                    }

                with ThreadPoolExecutor(max_workers=concurrency) as pool:
                    list(pool.map(sample, range(20)))
                    started = time.perf_counter()
                    rows = list(pool.map(sample, range(args.samples)))
                report["measurements"][key] = {
                    "rows": rows,
                    "wall_seconds": time.perf_counter() - started,
                    "timings_ms": {
                        k: {
                            f"p{p}": float(np.percentile([r["timings_ms"][k] for r in rows], p))
                            for p in (50, 95, 99)
                        }
                        for k in rows[0]["timings_ms"]
                    },
                }
                save()
                print(
                    dumps(
                        {
                            "completed": key,
                            "local_p95": report["measurements"][key]["timings_ms"]["local_retrieval"]["p95"],
                        }
                    ),
                    flush=True,
                )
    report["status"] = "complete" if len(report["measurements"]) == 18 else "prepared"
    save()
    db.engine.dispose()


if __name__ == "__main__":
    main()
