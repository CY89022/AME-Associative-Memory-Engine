"""Unified V4 QA. Only acquire() reads credentials or contacts a provider."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from ame.longitudinal_v4_unified import (
    DEFAULT_CACHE,
    LOCK_PATH,
    PROBE_KINDS,
    ROOT,
    check_registration,
    digest_str,
    dump_json,
    guard,
    paired_inference,
    sha256_file,
    write_exclusive,
)

MODEL = "deepseek-v4-flash"
CACHE = "llm_response_cache.jsonl"
GRID = {
    "NC + Flat": "NC",
    "GC-Latest1 + Flat": "GC_Latest1",
    "GC-NoTime + Flat": "GC_NoTime",
    "GC-Filter + Flat": "GC_FilterOnly",
    "GC + Flat": "GC",
    "GC + Epistemic": "GC",
}
COMMON = """Answer the question using only the supplied records. Return exactly one JSON object with keys status, answer, cited_fact_ids. For SUPPORTED give only the exact safety limit code as answer, and cite the supporting doc_id strings verbatim in an array. For INSUFFICIENT use null for answer and [] for cited_fact_ids. Do not add suffixes. A log summarizes reports for one facility and protocol. first_day and last_day mark its earliest and latest reports. active_reports counts reports in the current 30-day window ending on day 64. Original means earliest use. Current means the most frequent protocol in the active window. Records are retrieved excerpts."""
PROMPTS = {
    "Flat": COMMON + " If the evidence is insufficient, abstain.",
    "Epistemic": COMMON
    + """ Treat every record as a separate atomic claim. Verify each link explicitly from the exact queried anomaly or ticket through its facility to the time-appropriate protocol and its limit. Never infer a missing link from naming patterns, proximity or record order. Require explicit evidence of original use on day 1 or a current majority of at least five reports. If any link or time condition is missing, return INSUFFICIENT. Cite every link for SUPPORTED.""",
}


def identity(prompt, payload):
    parts = dict(
        model=MODEL,
        temperature=0,
        prompt_sha256=digest_str(prompt),
        payload_sha256=digest_str(dump_json(payload)),
    )
    return digest_str(dump_json(parts)), parts


def build_inputs(source):
    check_registration(DEFAULT_CACHE)
    manifest = json.loads((source / "manifest.json").read_bytes())
    path = source / "test-retrieval.json"
    if manifest["lock_sha256"] != sha256_file(LOCK_PATH) or manifest["files"][path.name] != sha256_file(path):
        raise ValueError("unverified source")
    rows = json.loads(path.read_bytes())
    if len({x["query"] for x in rows}) != 288 or Counter(x["cluster"] for x in rows).most_common() != [
        (k, 12) for k in dict.fromkeys(x["cluster"] for x in rows)
    ]:
        raise ValueError("invalid test split")
    cases, requests = [], {}
    for r in rows:
        for name, m in GRID.items():
            style = name.split()[-1]
            ids = r["selected"][m]
            assert r["alpha"] == 0.65 and len(set(ids)) == len(ids) == 4
            assert all(re.fullmatch("[0-9a-f]{16}", i) and r["records"][i]["doc_id"] == i for i in ids)
            payload = dict(question=r["question"], records=[r["records"][i] for i in ids])
            key, parts = identity(PROMPTS[style], payload)
            requests[key] = dict(identity=parts, style=style, payload=payload)
            complete = all(set(ids).intersection(slot) for slot in r["gold"])
            assert complete == bool(r["hits"][m])
            cases.append(
                dict(
                    query=r["query"],
                    cluster=r["cluster"],
                    kind=r["kind"],
                    config=name,
                    cache_key=key,
                    complete=complete,
                    target=r["answer"],
                )
            )
    return dict(
        source_sha256=sha256_file(path),
        lock_sha256=manifest["lock_sha256"],
        prompts=PROMPTS,
        model=MODEL,
        temperature=0,
        requests=requests,
        cases=cases,
    )


def acquire(plan, out):
    import httpx

    from ame.config import Settings

    try:
        settings = Settings(_env_file=ROOT / ".env.cloud", provider="cloud")
        assert (
            settings.llm_model == MODEL
            and settings.llm_base_url.startswith("https://")
            and settings.llm_api_key
        )
    except Exception:
        raise ValueError("cloud configuration unavailable or inconsistent") from None
    url = settings.llm_base_url.rstrip("/") + "/chat/completions"
    cache = out / CACHE
    requests = plan["requests"]
    records = {}
    if cache.exists():
        with cache.open("rb+") as f:
            while True:
                offset = f.tell()
                line = f.readline()
                if not line:
                    break
                if not line.endswith(b"\n"):
                    f.truncate(offset)
                    break
                rec = json.loads(line)
                key = rec["cache_key"]
                if key in records or rec["identity"] != requests[key]["identity"]:
                    raise ValueError("inconsistent checkpoint")
                records[key] = rec
    print(f"{len(plan['cases'])} cases, {len(requests)} unique, {len(records)} cached", flush=True)

    def call(key):
        req = requests[key]
        body = dict(
            model=MODEL,
            temperature=0,
            response_format={"type": "json_object"},
            max_tokens=2048,
            messages=[
                dict(role="system", content=PROMPTS[req["style"]]),
                dict(role="user", content=dump_json(req["payload"])),
            ],
        )
        if settings.llm_thinking is not None:
            body["thinking"] = settings.llm_thinking
        for attempt in range(1, 8):
            delay = min(60, 2**attempt)
            try:
                response = client.post(
                    url, headers={"Authorization": "Bearer " + settings.llm_api_key}, json=body
                )
            except httpx.RequestError:
                time.sleep(delay)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                retry = response.headers.get("Retry-After", "")
                time.sleep(max(delay, int(retry) if retry.isdigit() else 0))
                continue
            if response.status_code != 200:
                raise RuntimeError(f"chat HTTP {response.status_code}")
            try:
                data = response.json()
                raw = data["choices"][0]["message"]["content"]
                usage = {
                    k: v
                    for k, v in data["usage"].items()
                    if k
                    in (
                        "prompt_tokens",
                        "completion_tokens",
                        "total_tokens",
                        "prompt_cache_hit_tokens",
                        "prompt_cache_miss_tokens",
                    )
                    and type(v) is int
                    and v >= 0
                }
                if not isinstance(raw, str):
                    raw = ""
                if settings.llm_api_key in raw or re.search(
                    r"https?://|authorization\s*:|bearer\s+|sk-[\w-]{12,}", raw, re.I
                ):
                    raw = "[redacted]"
            except Exception:
                raise RuntimeError("invalid chat envelope") from None
            return dict(
                cache_key=key, identity=req["identity"], raw_response=raw, usage=usage, attempts=attempt
            )
        raise RuntimeError("transient chat failures, rerun to resume")

    missing = sorted(requests.keys() - records.keys())
    with (
        httpx.Client(timeout=max(settings.request_timeout, 90)) as client,
        cache.open("ab") as f,
        ThreadPoolExecutor(12) as pool,
    ):
        # Detect persistent provider errors before scheduling the full collection.
        def persist(rec):
            f.write((dump_json(rec) + "\n").encode())
            f.flush()
            os.fsync(f.fileno())
            records[rec["cache_key"]] = rec
            if len(records) % 25 == 0 or len(records) == len(requests):
                print(f"cached {len(records)}/{len(requests)}", flush=True)

        if missing:
            persist(call(missing.pop()))
        futures = [pool.submit(call, k) for k in missing]
        for future in as_completed(futures):
            persist(future.result())
    return records


def parse_answer(raw):
    def unique(items):
        if len(dict(items)) != len(items):
            raise ValueError
        return dict(items)

    try:
        obj = json.loads(raw, object_pairs_hook=unique)
        if not isinstance(obj, dict) or set(obj) != {"status", "answer", "cited_fact_ids"}:
            return None
        cites = obj["cited_fact_ids"]
        if not isinstance(cites, list) or any(not isinstance(i, str) for i in cites):
            return None
        if obj["status"] == "SUPPORTED" and isinstance(obj["answer"], str) and obj["answer"].strip():
            return obj
        if obj["status"] == "INSUFFICIENT" and obj["answer"] is None:
            return obj
    except (TypeError, ValueError):
        pass
    return None


def score(case, raw, payload):
    parsed = parse_answer(raw)
    status = parsed["status"] if parsed else None
    supported = status == "SUPPORTED"
    correct = supported and parsed["answer"].strip().casefold() == case["target"].casefold()
    cites = parsed["cited_fact_ids"] if parsed else []
    allowed = {r["doc_id"] for r in payload["records"]}
    invalid = sum(i not in allowed for i in cites)
    missing = not case["complete"]
    return dict(
        **case,
        parsed=parsed,
        human_fmr=None,
        correct=int(correct),
        supported=int(supported),
        missing=int(missing),
        abstained=int(status == "INSUFFICIENT"),
        parse_error=int(parsed is None),
        unsupported=int(missing and supported),
        rule_fmr=int(missing and supported and not correct),
        invalid_items=invalid,
        cited_items=len(cites),
        invalid_case=int(invalid > 0),
    )


def metrics(rows):
    def count(k):
        return sum(x[k] for x in rows)

    def rate(a, b):
        return dict(num=a, den=b, rate=a / b if b else None)

    n, missing = len(rows), count("missing")
    return dict(
        n=n,
        human_fmr=None,
        accuracy=rate(count("correct"), n),
        precision=rate(count("correct"), count("supported")),
        abstention=rate(sum(r["abstained"] * r["missing"] for r in rows), missing),
        complete_abstention=rate(sum(r["abstained"] * r["complete"] for r in rows), n - missing),
        complete_accuracy=rate(sum(r["correct"] * r["complete"] for r in rows), n - missing),
        rule_fmr=rate(count("rule_fmr"), missing),
        unsupported=rate(count("unsupported"), missing),
        unsupported_all=rate(count("unsupported"), n),
        parse_error=rate(count("parse_error"), n),
        invalid_case=rate(count("invalid_case"), n),
        invalid_item=rate(count("invalid_items"), count("cited_items")),
    )


def finalize(plan, records, out):
    if (
        plan["prompts"] != PROMPTS
        or plan["lock_sha256"] != sha256_file(LOCK_PATH)
        or records.keys() != plan["requests"].keys()
    ):
        raise ValueError("inconsistent replay")
    for key, req in plan["requests"].items():
        assert identity(PROMPTS[req["style"]], req["payload"]) == (key, records[key]["identity"])
    rows = [
        score(c, records[c["cache_key"]]["raw_response"], plan["requests"][c["cache_key"]]["payload"])
        for c in plan["cases"]
    ]
    configs, counts = {}, {}
    for name in GRID:
        part = [r for r in rows if r["config"] == name]
        configs[name] = dict(
            overall=metrics(part),
            by_probe={k: metrics([r for r in part if r["kind"] == k]) for k in PROBE_KINDS},
        )
        counts[name] = Counter()
        for r in part:
            counts[name][r["cluster"]] += r["correct"]
    ref = counts["GC + Flat"]
    contrasts = {
        m: [(ref[c] - v[c]) / 12 for c in sorted(ref)] for m, v in counts.items() if not m.startswith("GC +")
    }
    usage = Counter()
    for rec in records.values():
        usage.update(rec["usage"])
    summary = dict(
        model=MODEL,
        temperature=0,
        scoring="deterministic rules only",
        human_fmr=None,
        unique_requests=len(records),
        attempts=sum(x["attempts"] for x in records.values()),
        usage=dict(usage),
        cases=len(rows),
        configs=configs,
        effects=paired_inference(contrasts),
    )
    checks = dict(
        no_human_labels=all(r["human_fmr"] is None for r in rows),
        clusters=len(ref) == 24,
        grid=len(rows) == 1728 and all(x["overall"]["n"] == 288 for x in configs.values()),
        cache_complete=set(records) == {r["cache_key"] for r in rows},
    )
    if not all(checks.values()):
        raise ValueError("incomplete grid")

    def emit(name, content):
        path = out / name
        if path.exists():
            if path.read_bytes() != content:
                raise ValueError("output conflict")
        else:
            with path.open("xb") as f:
                f.write(content)

    for name, data in (("inputs", plan), ("summary", summary), ("checks", checks)):
        emit(name + ".json", (dump_json(data) + "\n").encode())
    for name, data in ((CACHE, records.values()), ("runs.jsonl", rows)):
        emit(name, "".join(dump_json(r) + "\n" for r in data).encode())
    report = [
        "# Unified V4 QA",
        "",
        f"{MODEL}, temperature 0. Deterministic rules only. No human review.",
        f"{len(records)} unique requests. Token usage {dump_json(dict(usage))}.",
        "",
        "|Configuration|Exact|Precision|Missing-chain abstention|Rule FMR|",
        "|---|---|---|---|---|",
    ]
    for name, s in configs.items():
        rates = [s["overall"][k] for k in ("accuracy", "precision", "abstention", "rule_fmr")]
        report.append(
            "|" + name + "|" + "|".join(f"{v['num']}/{v['den']}" if v["den"] else "n/a" for v in rates) + "|"
        )
    emit("report.md", ("\n".join(report) + "\n").encode())
    files = {
        n: sha256_file(out / n)
        for n in (CACHE, "inputs.json", "runs.jsonl", "summary.json", "checks.json", "report.md")
    }
    write_exclusive(out / "manifest.json", dict(lock_sha256=plan["lock_sha256"], files=files))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("action", choices=["run"])
    p.add_argument("--provider", choices=["offline", "cloud"], required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--source", type=Path)
    p.add_argument("--replay", type=Path)
    a = p.parse_args()
    out = a.output
    if a.provider == "offline":
        sys.addaudithook(guard)
        if not a.replay or a.source:
            p.error("offline requires --replay")
        check_registration(DEFAULT_CACHE)
        parent = a.replay.parent
        manifest = json.loads((parent / "manifest.json").read_bytes())
        for path in (a.replay, parent / CACHE):
            if sha256_file(path) != manifest["files"][path.name]:
                raise ValueError("invalid frozen input")
        plan = json.loads(a.replay.read_bytes())
        records = {}
        for line in (parent / CACHE).read_bytes().splitlines():
            rec = json.loads(line)
            records[rec["cache_key"]] = rec
        out.mkdir(parents=True, exist_ok=False)
    else:
        if a.replay or not a.source:
            p.error("cloud requires --source")
        plan = build_inputs(a.source)
        path = out / "inputs.json"
        if out.exists():
            if (
                (out / "manifest.json").exists()
                or not path.is_file()
                or json.loads(path.read_bytes()) != plan
            ):
                raise ValueError("refusing to overwrite or resume a different plan")
        else:
            out.mkdir(parents=True)
            write_exclusive(path, plan)
        records = acquire(plan, out)
    finalize(plan, records, out)
    print(sha256_file(out / "manifest.json"))


if __name__ == "__main__":
    main()
