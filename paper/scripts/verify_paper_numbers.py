"""Audit Unified V4 sources, replays, bilingual claims and the arXiv archive."""

from __future__ import annotations

import json
import re
import sys
import tempfile
import zipfile
from collections import Counter
from pathlib import Path

from PIL import Image

if __package__:
    from . import extract_paper_data as extract
    from . import package_arxiv as package
else:
    import extract_paper_data as extract
    import package_arxiv as package

ROOT = Path(__file__).resolve().parents[2]
PAPER = ROOT / "paper"
DATA_PATH = PAPER / "data" / "paper_metrics.json"
MAIN_TEX = PAPER / "main.tex"
MAIN_BBL = PAPER / "main.bbl"
ZH_MD = PAPER / "manuscript_zh.md"
BIB_FILE = PAPER / "references.bib"

EXPECTED_FIGURES = (
    "fig1_architecture",
    "fig2_theory_dynamics",
    "fig3_retrieval_pareto",
    "fig4_exact_unlearning",
    "fig5_llm_qa",
)
EXPECTED_TABLES = (
    "tab_main_longitudinal.tex",
    "tab_state_repair.tex",
    "tab_llm_fmr.tex",
)


def verify_all():
    sys.addaudithook(extract._offline_guard)
    errors = []

    def check(condition, description):
        if not condition:
            errors.append(description)

    data = extract.verify_and_extract()
    check(data == extract.load_json(DATA_PATH), "paper metrics differ from verified input")
    # Re-run the extractor's renderer in isolation. Never repair a stale table during verification.
    with tempfile.TemporaryDirectory() as tmp:
        extract.write_latex_tables(data, Path(tmp))
        check(
            {p.name for p in (PAPER / "tables").glob("*.tex")} == set(EXPECTED_TABLES),
            "unexpected table list",
        )
        for name in EXPECTED_TABLES:
            check(
                (PAPER / "tables" / name).read_bytes() == (Path(tmp) / name).read_bytes(),
                f"non-idempotent table {name}",
            )

    tex = MAIN_TEX.read_text(encoding="utf-8")
    zh = ZH_MD.read_text(encoding="utf-8")
    tables = "\n".join((PAPER / "tables" / name).read_text(encoding="utf-8") for name in EXPECTED_TABLES)
    combined = tex + "\n" + tables
    bib = BIB_FILE.read_text(encoding="utf-8")
    bbl = MAIN_BBL.read_text(encoding="utf-8")
    cited = {k.strip() for keys in re.findall(r"\\cite[a-z]*\{([^}]+)\}", combined) for k in keys.split(",")}
    bibkeys = set(re.findall(r"@\w+\{([^,]+),", bib))
    compiled = set(re.findall(r"\\bibitem\[[^\]]*\]\{([^}]+)\}", bbl))
    check(len(cited) == 23 and cited == bibkeys == compiled, "bibliography closure")
    check(
        len(re.findall(r"@\w+\{", bib)) == len(re.findall(r"\\bibitem\[", bbl)) == len(cited),
        "duplicate bibliography entries",
    )
    labels = re.findall(r"\\label\{([^}]+)\}", combined)
    refs = re.findall(r"\\(?:eq)?ref\{([^}]+)\}", combined)
    check(len(labels) == len(set(labels)) and set(refs) <= set(labels), "duplicate or unresolved labels")
    for name in EXPECTED_TABLES:
        check(tex.count("tables/" + name) == 1, "missing or duplicate input " + name)
    figure_hashes = extract.load_json(DATA_PATH.with_name("figure_hashes.json"))
    check(figure_hashes[DATA_PATH.name] == extract.sha256_file(DATA_PATH), "figures use stale metrics")
    expected_files = {f"{stem}.{ext}" for stem in EXPECTED_FIGURES for ext in ("pdf", "png")}
    check(
        {p.name for p in (PAPER / "figures").iterdir() if p.is_file()} == expected_files,
        "unexpected figure files",
    )
    check(set(figure_hashes) == expected_files | {DATA_PATH.name}, "unexpected figure manifest entries")
    for stem in EXPECTED_FIGURES:
        for ext in ("pdf", "png"):
            p = PAPER / "figures" / f"{stem}.{ext}"
            check(
                p.stat().st_size > 10000 and extract.sha256_file(p) == figure_hashes[p.name],
                "figure hash " + p.name,
            )
            check("figures/" + p.name in (tex if ext == "pdf" else zh), "figure reference " + p.name)
            if ext == "png":
                with Image.open(p) as im:
                    check(all(abs(v - 300) < 0.1 for v in im.info["dpi"]), "resolution " + p.name)
                    im.verify()
    forbidden = (
        r"\bV[23]\b",
        r"\bA2\b",
        r"locomo-plasticity-v1",
        r"longitudinal[-_]v4[-_]closed",
        r"Asset registry",
        r"spurious extra",
        r"0\.0151",
        r"int64",
        r"20,500",
        r"40,000x",
        r"90 retractions",
        r"0\.6143",
        r"Anonymous ACL",
        r"QA_SECTION|STATE_TABLE|APPENDIX_B",
        r"1\.8549",
        r"24,814\.6",
        r"Scenario [12]",
        r"sharpened_top3",
    )
    for pattern in forbidden:
        check(
            not re.search(pattern, (combined + "\n" + zh).replace("{,}", ","), re.I),
            "retired claim " + pattern,
        )
    s = data["summary"]
    a, b, noise, loc = s["module_a"], s["module_b"], s["noise"], s["locomo_diagnostic"]
    rep = b["rediscovery"]
    llm = data["llm"]
    fixed = a["fixed"]

    def fraction(a, b):
        return f"{a}/{b}"

    required = [
        fraction(fixed["hits"]["GC"], fixed["n"]),
        fraction(noise["shifted"], noise["stories"]),
        fraction(noise["recent_errors"], noise["recent_n"]),
        fraction(noise["last_errors"], noise["stories"]),
        f"{100 * noise['recent_error_rate']:.2f}",
        f"{100 * noise['last_error_rate']:.2f}",
        f"{rep['total_changed_bindings']:,}",
        f"{rep['total_fallbacks']:,}",
        fraction(rep["changed_streams"], rep["n_streams"]),
        fraction(rep["fallback_streams"], rep["n_streams"]),
        f"{100 * rep['steps'][0]['indexed']['positions_fraction'][0]:.2f}",
        f"{100 * rep['steps'][0]['indexed']['checks_including_tombstones_fraction'][0]:.3f}",
        f"{100 * rep['steps'][0]['indexed']['checks_live_fraction'][0]:.3f}",
        f"{b['long_horizon_25000d']['first_overflow_day']:,}",
        f"{data['d1_exact']['gated_root']:.4f}",
        *[f"{v:.3f}" for v in data["late_range"]],
        str(loc["min_holm"]),
        fraction(loc["natural_capture"], loc["clusters"]),
        fraction(loc["active_capture"], loc["clusters"]),
        fraction(loc["k4"]["multi"]["hits"]["GC"], loc["k4"]["multi"]["n"]),
        fraction(loc["k20"]["UngatedHebb"]["mismatches"], loc["k20"]["UngatedHebb"]["comparisons"]),
        str(llm["unique_requests"]),
        *[f"{llm['usage'][k]:,}" for k in ("prompt_tokens", "completion_tokens", "total_tokens")],
        *[data["hashes"][k] for k in ("lock", extract.CORE.name, extract.LLM.name)],
    ]
    for key in ("current_all_216", "current_non_retracted_144"):
        e = a["effects"][key]
        required += [str(e["n"]), *[f"{100 * v:.2f}" for v in (e["delta"], *e["ci"])]]
    for key in ("exact", "within_1e_12"):
        v = b["precision"]["LayeredAbelianState"]
        required.append(fraction(v[key], v["count"]))
    for cfg in llm["configs"].values():
        v = cfg["overall"]["accuracy"]
        required.append(fraction(v["num"], v["den"]))
    # Keep the paired recovery contrasts, both notions of error and both scan denominators visible.
    scan = rep["steps"][0]["window_scan"]
    floating = max((x for x in b["cost"] if x["method"] == "LayeredAbelianState"), key=lambda x: x["n"])
    streams = extract.load_json(extract.CORE / "dev.json")["state"]
    dev = [r for r in streams if r["method"] == "WindowedAbelianState" and r["tau"] == b["tau"]]
    tied = [r for r in streams if r["method"] == "DiscreteWindow" and r["tau"] == b["tau"]]
    hits = sum(x["recovery"] for x in dev)
    check(hits == sum(x["recovery"] for x in tied), "development tie")
    recovered = {m: v["recovery"] for m, v in b["state"].items()}
    baseline = recovered["LayeredAbelianState"]
    gap_closed = (recovered["WindowedAbelianState"] - baseline) / (recovered["DiscreteWindow"] - baseline)
    dialogue = extract.load_json(extract.CORE / "locomo.json")["k20"]
    for conversation in dialogue:
        gated = conversation["methods"]["WindowedAbelian"]
        check(
            gated[0]["nonstructural"] == gated[1]["nonstructural"] == conversation["active_edges"]
            and gated[2]["nonstructural"] == 0,
            "gated support at first deletion",
        )
        if conversation["natural_events"]:
            required.append(conversation["cluster"])
    for m, stats in loc["k20"].items():
        phases = stats["phases"]
        required += [fraction(phases[k]["hits"], loc["k4"]["all"]["n"]) for k in ("pre", "post", "delete3")]
        post = phases["post"]
        if post["nonstructural"]:
            required.append(f"{post['parasitic']:,}/{post['nonstructural']:,}")
        required.append(fraction(stats["mismatches"], stats["comparisons"]))
    required += [
        f"{100 * scan['positions_fraction'][1]:.2f}",
        f"{100 * scan['checks_live_fraction'][0]:.3f}",
        f"{100 * scan['checks_including_tombstones_fraction'][0]:.3f}",
        fraction(hits, len(dev)),
        f"{gap_closed:.0%}",
        "0.0001",
    ]
    for key in ("max_error", "max_weight_error"):
        coefficient, exponent = f"{floating[key]:.2e}".split("e")
        required.append(coefficient + r"\times10^{" + str(int(exponent)) + "}")
    check(len(b["effects"]) == 4, "state comparison family")
    for effect in b["effects"].values():
        p = effect["holm"]
        # Retain exact terminating probabilities, otherwise use the paper's four decimal places.
        prob = str(p) if round(p, 5) == p else f"{p:.4f}"
        if p < 0.001:
            prob = extract.scientific(p).strip("$").replace(" ", "")
        required.extend(
            [
                f"{100 * effect['delta']:.2f}",
                "p=" + prob,
                "[" + ",".join(f"{100 * v:.2f}" for v in effect["ci"]) + "]",
            ]
        )
    for language, body in [("English", tex), ("Chinese", zh)]:
        body = body.replace(r"\%", "%").replace(r"\times 10", r"\times10")
        for token in required:
            check(token in body.replace("{,}", ","), f"{language} missing {token}")
    check(
        data["diagnosis"]["top3"] == {"tkt": 141}
        and data["diagnosis"]["entry_rrf_rank"] == {"4": 12, "5": 15, "6": 14, "7": 5, "8": 1}
        and data["diagnosis"]["entry_bm25_rank"] == {"1": 47},
        "ticket failure attribution",
    )
    check("12, 15, 14, 5, and 1" in tex and "12、15、14、5、1" in zh, "rank counts in prose")
    rows = extract.load_json(extract.CORE / "test-retrieval.json")
    check(
        len(rows) == 288
        and len({x["query"] for x in rows}) == 288
        and all(
            x["alpha"] == 0.65
            and min(x[k] for k in ("entry_rrf_rank", "entry_bm25_rank", "entry_dense_rank")) > 0
            for x in rows
        ),
        "retrieval population",
    )
    check(all(sum(x["hits"][m] for x in rows) == v for m, v in fixed["hits"].items()), "retrieval totals")
    check(
        all(
            x["genesis_equal"] and not x["filter_edges"]
            for x in extract.load_json(extract.CORE / "bindings.json")
        ),
        "repair",
    )
    check(
        all(
            all(
                step[m]["joint_ok"] == rep["n_streams"] and step[m]["max_error"] == 0
                for m in ("indexed", "window_scan")
            )
            for step in rep["steps"]
        ),
        "joint deletion results",
    )
    runs = extract.load_jsonl(extract.LLM / "runs.jsonl")
    cache = extract.load_jsonl(extract.LLM / "llm_response_cache.jsonl")
    plan = extract.load_json(extract.LLM / "inputs.json")
    keys = {x["cache_key"] for x in cache}
    check(
        keys == set(plan["requests"]) == {r["cache_key"] for r in runs}
        and len(keys) == len(cache) == llm["unique_requests"],
        "deduplication",
    )
    check(
        all(
            re.fullmatch("[a-f0-9]{16}", doc["doc_id"])
            for req in plan["requests"].values()
            for doc in req["payload"]["records"]
        ),
        "context identifiers",
    )
    check(len(runs) == llm["cases"] == len(rows) * len(extract.GRID), "complete QA grid")
    check(all(r["human_fmr"] is None for r in runs) and llm["human_fmr"] is None, "unexpected human scores")
    for m, cfg in llm["configs"].items():
        for k, part in {"all": cfg["overall"], **cfg["by_probe"]}.items():
            group = [r for r in runs if r["config"] == m and (k == "all" or r["kind"] == k)]
            counts = Counter()
            for row in group:
                counts.update({key: val for key, val in row.items() if isinstance(val, int)})
            den = counts["missing"]
            check(part["n"] == len(group) and part["human_fmr"] is None, m + " " + k + " population")
            for metric, num, n in [
                ("accuracy", counts["correct"], len(group)),
                ("precision", counts["correct"], counts["supported"]),
                ("abstention", sum(r["abstained"] * r["missing"] for r in group), den),
                ("rule_fmr", counts["rule_fmr"], den),
                ("unsupported", counts["unsupported"], den),
                ("parse_error", counts["parse_error"], len(group)),
                ("invalid_case", counts["invalid_case"], len(group)),
                ("invalid_item", counts["invalid_items"], counts["cited_items"]),
            ]:
                check(part[metric] == dict(num=num, den=n, rate=num / n if n else None), f"{m}/{k}/{metric}")
    for key, v in llm["usage"].items():
        check(v == sum(x["usage"][key] for x in cache), "usage " + key)
    for folder in (extract.CORE, extract.LLM):
        replay = folder.with_name(folder.name + "-replay")
        for name in ["manifest.json", *extract.load_json(folder / "manifest.json")["files"]]:
            raw = (folder / name).read_bytes()
            check(raw == (replay / name).read_bytes(), "replay bytes " + name)
            check(not package.SECRET.search(raw), "credential pattern " + name)
    with zipfile.ZipFile(package.ZIP) as z:
        expected = package.sources()
        check(sorted(z.namelist()) == sorted(expected) and z.testzip() is None, "archive list and CRC")
        for name, raw in expected.items():
            check(z.read(name) == raw and not package.SECRET.search(z.read(name)), "archive " + name)
    check(package.META.read_bytes() == package.metadata().encode(), "metadata drift")
    # Count four result directories, two frozen vector banks and the mechanism trace.
    banks = {
        str(Path(k).parent) for k in extract.load_json(extract.LOCK)["inputs"] if k.endswith("vectors.npz")
    }
    return dict(
        passed=not errors,
        errors=errors,
        figures_verified=len(EXPECTED_FIGURES) * 2,
        tables_verified=len(EXPECTED_TABLES),
        frozen_suites_verified=len(banks) + len(data["hashes"]) - 1,
        citations=len(cited),
        cache_entries=len(cache),
        qa_cases=len(runs),
    )


if __name__ == "__main__":
    report = verify_all()
    print(json.dumps(report, ensure_ascii=False, indent=2))
    sys.exit(int(not report["passed"]))
