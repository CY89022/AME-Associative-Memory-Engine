"""Extract verified paper metrics and generate LaTeX tables from frozen experiment artifacts.

Strictly offline and read-only over `results/*`; never accesses network or `.env*` files.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np


def _offline_guard(event: str, args: tuple) -> None:
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError(f"Offline guard blocked: {event}")
    if event == "open" and args and isinstance(args[0], (bytes, str, os.PathLike)):
        if os.path.basename(os.fsdecode(args[0])).lower().startswith(".env"):
            raise PermissionError("Credential file access forbidden")


ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"
OUT_DATA = ROOT / "paper" / "data" / "paper_metrics.json"
OUT_TABLES = ROOT / "paper" / "tables"


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_json(path: Path):
    return json.loads(path.read_bytes())


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def compute_exact_d1_clipped_curve() -> dict:
    """Compute exact clipped drift D(w) = -lambda*w + p(w)*min(eta, 1 - (1-lambda)*w) for D1."""
    lam, eta = 0.005, 0.02
    a = 1.0 - lam

    def norm_cdf(x: float) -> float:
        return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))

    def p_fn(w: float) -> float:
        return 0.01 + 0.25 * (norm_cdf((0.2275 * w - 0.08) / 0.018) - norm_cdf(-0.08 / 0.018))

    def drift(w: float) -> float:
        return -lam * w + p_fn(w) * min(eta, 1.0 - a * w)

    roots = []
    for lo, hi in ((0.0, 0.1), (0.2, 0.4), (0.98, 1.0)):
        for _ in range(80):
            mid = 0.5 * (lo + hi)
            if drift(lo) * drift(mid) <= 0:
                hi = mid
            else:
                lo = mid
        roots.append(0.5 * (lo + hi))

    step_decay = 1.0 - math.exp(-1.0 / 30.0)
    fp_rate = 0.002
    eta_pos = 0.25
    grid = np.linspace(0.0, 1.0, 201, dtype=np.float64)
    ungated = [drift(float(w)) for w in grid]
    gated = [-step_decay * float(w) + fp_rate * eta_pos * (1.0 - (1.0 - step_decay) * float(w)) for w in grid]

    return {
        "roots": roots,
        "gated_root": fp_rate * eta_pos / (step_decay + fp_rate * eta_pos * (1 - step_decay)),
        "drift_at_1": drift(1.0),
        "grid": grid.tolist(),
        "ungated_drift": ungated,
        "gated_drift": gated,
    }


CORE = RESULTS / "longitudinal-v4-unified"
LLM = RESULTS / "longitudinal-v4-unified-llm"
THEORY = RESULTS / "plasticity-mechanisms-v1"
LOCK = ROOT / "docs/longitudinal-v4-unified-lock.json"
PROBES = ("1hop_current", "2hop_current", "1hop_original", "2hop_retracted")
GRID = (
    "NC + Flat",
    "GC-Latest1 + Flat",
    "GC-NoTime + Flat",
    "GC-Filter + Flat",
    "GC + Flat",
    "GC + Epistemic",
)


def verify_and_extract():
    from collections import Counter

    lock = load_json(LOCK)
    for name, h in lock["inputs"].items():
        if sha256_file(ROOT / name) != h:
            raise ValueError(f"lock mismatch {name}")
    hashes = {"lock": sha256_file(LOCK)}
    for folder in (CORE, LLM):
        replay = folder.with_name(folder.name + "-replay")
        for path in (folder, replay):
            manifest = load_json(path / "manifest.json")
            hashes[path.name] = sha256_file(path / "manifest.json")
            if manifest["lock_sha256"] != hashes["lock"]:
                raise ValueError("invalid protocol")
            for name, h in manifest["files"].items():
                if Path(name).name != name or sha256_file(path / name) != h:
                    raise ValueError(f"manifest mismatch {path.name}/{name}")
        if hashes[folder.name] != hashes[replay.name]:
            raise ValueError("replay mismatch")
    if load_json(LLM / "inputs.json")["source_sha256"] != sha256_file(CORE / "test-retrieval.json"):
        raise ValueError("QA source mismatch")
    h = load_json(THEORY / "manifest.json")["artifact_hashes"]["runs.jsonl"]
    if sha256_file(THEORY / "runs.jsonl") != h:
        raise ValueError("mechanism trace mismatch")
    hashes["theory"] = h
    pv_rows = {
        r["id"]: r["result"]
        for r in load_jsonl(THEORY / "runs.jsonl")
        if r["id"].startswith(("D1_coupled/burst_25/", "D2_decay/"))
    }
    coupled_25 = [pv_rows[k] for k in sorted(pv_rows) if k.startswith("D1_coupled/burst_25/")]
    d2_decay = {
        kern: [
            {
                "dt": dt,
                "decayed_weight": pv_rows[f"D2_decay/{kern}/dt_{dt}"]["decayed_weight"],
                "target_score": pv_rows[f"D2_decay/{kern}/dt_{dt}"]["target_score"],
            }
            for dt in (0, 30, 60, 120)
        ]
        for kern in ("row", "floor", "leak")
    }

    late = [v for x in coupled_25 for t, v in x["ungated_x_trace"] if t >= 150]
    rows = load_json(CORE / "test-retrieval.json")
    failed = [r for r in rows if r["kind"] == "2hop_retracted" and not r["hits"]["GC"]]
    diagnosis = {
        k: dict(Counter(str(r[k]) for r in failed))
        for k in ("entry_rrf_rank", "entry_dense_rank", "entry_bm25_rank")
    }
    diagnosis["top3"] = dict(Counter(t for r in failed for t in r["rrf_top3_categories"]))
    diagnosis["original"] = [
        {k: r[k] for k in ("query", "entry_rrf_rank", "gc_root_kind", "entry_score", "root_score")}
        for r in rows
        if r["kind"] == "1hop_original" and not r["hits"]["GC"]
    ]
    return dict(
        hashes=hashes,
        diagnosis=diagnosis,
        late_range=[min(late), max(late)],
        d1_exact=compute_exact_d1_clipped_curve(),
        d1_coupled_seed0={k: coupled_25[0][k + "_trace"] for k in ("ungated_x", "gated_x", "gated_c")},
        d2_decay=d2_decay,
        summary=load_json(CORE / "summary.json"),
        selection=load_json(CORE / "selection.json"),
        timing=load_json(CORE / "timing.json"),
        llm=load_json(LLM / "summary.json"),
    )


def table(caption, label, panels, note):
    # Keep each multi-panel table and its companion figure on one float page.
    placement = "p" if len(panels) > 1 else "!t"
    stretch = "1.02" if label == "tab:llm_fmr" else "1.12"
    lines = [
        rf"\begin{{table*}}[{placement}]",
        r"\centering",
        r"\small",
        r"\setlength{\tabcolsep}{2.5pt}",
        rf"\renewcommand{{\arraystretch}}{{{stretch}}}",
        r"\caption{" + caption + "}",
        r"\label{" + label + "}",
    ]
    for title, head, rows in panels:
        if title:
            lines.append(r"\par\medskip\textbf{" + title + r"}\par\smallskip")
        lines += [
            r"\begin{tabular*}{\linewidth}{@{\extracolsep{\fill}}l" + "r" * (len(head) - 1) + r"@{}}",
            r"\toprule",
            " & ".join(head) + r"\\",
            r"\midrule",
        ]
        for row in rows:
            assert len(row) == len(head)
            lines.append(" & ".join(map(str, row)) + r"\\")
        lines += [r"\bottomrule", r"\end{tabular*}"]
    lines += [
        r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize",
        note,
        r"\end{minipage}",
        r"\end{table*}",
    ]
    return "\n".join(lines) + "\n"


def ratio(a, b):
    return f"{a}/{b}"


def percentage(a, b):
    return f"{100 * a / b:.2f} ({a}/{b})" if b else r"\textit{n/a}"


def scientific(x):
    if not x:
        return "0"
    if x >= 0.001:
        return f"{x:.4g}"
    a, b = f"{x:.2e}".split("e")
    return "$" + a + r"\times 10^{" + str(int(b)) + "}$"


def write_latex_tables(metrics, output=OUT_TABLES):
    output.mkdir(parents=True, exist_ok=True)

    def save(name, *args):
        (output / name).write_bytes(table(*args).encode())

    s = metrics["summary"]
    a, b = s["module_a"], s["module_b"]
    fixed = a["fixed"]
    methods = ["NF", "NC", "GF", "GC_Latest1", "GC_NoTime", "GC_FilterOnly", "GC"]
    rows = []
    for m in methods:
        title = r"\textbf{GC}" if m == "GC" else m.replace("_", "-").replace("Only", "")
        rows.append(
            [
                title,
                *[f"{100 * a['by_probe'][k]['rates'][m]:.2f}" for k in PROBES],
                percentage(fixed["hits"][m], fixed["n"]),
                f"{100 * fixed['outside'][m]:.2f}",
            ]
        )
    cap = (
        f"CompleteChain@{s['k']} and non-target slots (percent). Each probe has "
        f"{a['by_probe'][PROBES[0]]['n']} queries in {a['n_clusters']} clusters "
        rf"($\alpha={s['alpha']}$). The two Current columns exclude post-retraction queries."
    )
    note = (
        "N and G denote one-step lookup and diffusion. F and C denote flat ranking and local assembly. "
        "Latest1 uses the last report for current queries. NoTime always selects by window count. "
        "Filter removes the previous binding without selecting a replacement."
    )
    save(
        "tab_main_longitudinal.tex",
        cap,
        "tab:v4_retrieval",
        [
            (
                "",
                [
                    "Method",
                    "Current 1-hop",
                    "Current 2-hop",
                    "Original",
                    "Retracted",
                    "Overall (hits)",
                    "Non-target",
                ],
                rows,
            )
        ],
        note,
    )
    r = b["rediscovery"]
    max_n = max(x["n"] for x in b["cost"])
    trials = {x["method"]: x for x in b["cost"] if x["n"] == max_n}
    state, cost, repair = [], [], []
    for m, x in trials.items():
        v = b["state"][m]
        name = m.removesuffix("State")
        if name == "WindowedAbelian":
            name = r"\textbf{" + name + "}"
        state.append(
            [
                name,
                percentage(v["pre"], v["n"]),
                percentage(v["recovery"], v["n"]),
                ratio(v["mask_ok"], v["mask_trials"]),
                ratio(v["restored"], v["n"]),
            ]
        )
        t = metrics["timing"]["stats"][f"{max_n}/{m}"]
        cost.append(
            [
                name,
                ", ".join(map(str, x["checks"])),
                ratio(x["exact"], x["count"]),
                ratio(x["within_1e_12"], x["count"]),
                scientific(x["max_error"]),
                f"{t['p50']:.2f} / {t['p95']:.2f}",
            ]
        )
    for m, name in (("filter", "Filter only"), ("window_scan", "Window scan"), ("indexed", "Indexed")):
        x = r["steps"][0][m]
        repair.append(
            [
                name,
                *[ratio(x[k + "_ok"], r["n_streams"]) for k in ("bindings", "totals", "top4", "joint")],
                scientific(x["max_error"]),
                " / ".join(f"{100 * y:.2f}" for y in x["positions_fraction"][:2]),
                " / ".join(
                    f"{100 * x[k + '_fraction'][0]:.3f}"
                    for k in ("checks_live", "checks_including_tombstones")
                ),
                ratio(r["all_three_joint"][m], r["n_streams"]),
            ]
        )
    cap = (
        f"State recovery and repair. Panels A and B use a {b['tau']}-day time scale. "
        f"Panel C uses {r['n_streams']} streams of {r['length']} positions with a {r['window']}-position "
        f"candidate window and a {r['soft_window']}-position statistics window."
    )
    save(
        "tab_state_repair.tex",
        cap,
        "tab:v4_state_retraction",
        [
            (
                "A. Habit identification (percent and hits)",
                ["Method", "Before", "After withdrawal", "Override", "Restored"],
                state,
            ),
            (
                f"B. Single deletion at history length $n={max_n}$",
                ["Method", "Checks", "Bitwise", r"Within $10^{-12}$", "Max. error", r"P50 / P95 ($\mu$s)"],
                cost,
            ),
            (
                "C. Agreement with full reconstruction",
                ["Repair", "Links", "Sums", "Top 4", "Joint", "Max. error", "Reread", "Checks", "All steps"],
                repair,
            ),
        ],
        "Panel B times deletion and one readout. The floating-point error refers to the inner sum. "
        "Panel C reports the first deletion except for the last column, which requires joint agreement at every step. "
        "Reread gives median / 95th percentile of distinct live positions (percent). Checks give median percentages "
        "of a full scan, excluding / including tombstone skips.",
    )
    llm = metrics["llm"]
    accuracy, missing, cites = [], [], []
    for m in GRID:
        v = llm["configs"][m]
        x = v["overall"]

        def cell(key):
            entry = x[key]
            if not entry["den"]:
                return r"\textit{n/a}"
            return f"{100 * entry['rate']:.1f} ({entry['num']}/{entry['den']})"

        accuracy.append(
            [
                m,
                *[f"{100 * v['by_probe'][p]['accuracy']['rate']:.1f}" for p in PROBES],
                cell("accuracy"),
                cell("precision"),
            ]
        )
        missing.append(
            [m, cell("abstention"), cell("rule_fmr"), cell("unsupported"), cell("complete_abstention")]
        )
        cites.append([m, cell("parse_error"), cell("invalid_case"), cell("invalid_item")])
    cap = (
        rf"End-to-end QA on {fixed['n']} questions with \texttt{{{llm['model']}}} at temperature {llm['temperature']}. "
        "Deterministic rule scores in percent. No blinded human review."
    )
    save(
        "tab_llm_fmr.tex",
        cap,
        "tab:llm_fmr",
        [
            (
                "A. Exact accuracy and conditional precision",
                [
                    "Configuration",
                    "Current 1-hop",
                    "Current 2-hop",
                    "Original",
                    "Retracted",
                    "Overall",
                    "Precision",
                ],
                accuracy,
            ),
            (
                "B. Responses by evidence coverage",
                ["Configuration", "Abstain (missing)", "Rule FMR", "Unsupported", "Abstain (full)"],
                missing,
            ),
            (
                "C. Format and citation errors",
                ["Configuration", "Parse failure", "Invalid ID by question", "Invalid ID by item"],
                cites,
            ),
        ],
        "Precision conditions on SUPPORTED. The first three rates in B use incomplete gold chains only. "
        "Rule FMR counts wrong assertions, while unsupported counts all assertions on those chains. "
        "The last rate conditions on full coverage. We check cited IDs against the supplied context only. "
        "An empty denominator is undefined.",
    )


def main():
    sys.addaudithook(_offline_guard)
    data = verify_and_extract()
    OUT_DATA.parent.mkdir(parents=True, exist_ok=True)
    OUT_DATA.write_bytes(
        (json.dumps(data, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False) + "\n").encode()
    )
    write_latex_tables(data)
    print("Verified both replays and rebuilt all tables.")


if __name__ == "__main__":
    main()
