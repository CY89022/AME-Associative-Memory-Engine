"""Generate all publication-grade PDF and 300-DPI PNG figures from `paper/data/paper_metrics.json`."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


def _offline_guard(event: str, args: tuple) -> None:
    if event.startswith("socket.") or event in ("subprocess.Popen", "os.system"):
        raise PermissionError(f"Offline guard blocked: {event}")
    if event == "open" and args and isinstance(args[0], (bytes, str, os.PathLike)):
        if os.path.basename(os.fsdecode(args[0])).lower().startswith(".env"):
            raise PermissionError("Credential file access forbidden")


ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "paper" / "data" / "paper_metrics.json"
FIG_DIR = ROOT / "paper" / "figures"

# Colorblind-safe Okabe-Ito palette
C_OURS = "#0072B2"
C_UNGATED = "#D55E00"
C_STATIC = "#009E73"
C_NAIVE = "#CC79A7"
C_ROW = "#E69F00"
C_NEUTRAL = "#6C757D"
C_DARK = "#1F2937"


def configure_style() -> None:
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.8,
            "axes.titlesize": 8.2,
            "axes.titleweight": "bold",
            "axes.labelsize": 7.8,
            "xtick.labelsize": 7.1,
            "ytick.labelsize": 7.1,
            "legend.fontsize": 6.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.edgecolor": "#4B5563",
            "axes.linewidth": 0.75,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.06,
        }
    )


def save_fig(fig, stem: str) -> None:
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{stem}.pdf", metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300)
    plt.close(fig)


def make_fig1_architecture() -> None:
    fig, ax = plt.subplots(figsize=(7.6, 3.6))
    ax.set_xlim(0, 11.5)
    ax.set_ylim(-0.35, 4.4)
    ax.axis("off")

    def box(x, y, w, h, title, body, fc, ec, title_color=C_DARK, lw=1.15):
        rect = patches.FancyBboxPatch(
            (x, y),
            w,
            h,
            boxstyle="round,pad=0.06,rounding_size=0.10",
            facecolor=fc,
            edgecolor=ec,
            linewidth=lw,
        )
        ax.add_patch(rect)
        ax.text(
            x + w / 2,
            y + h - 0.18,
            title,
            ha="center",
            va="top",
            fontsize=6.65,
            fontweight="bold",
            color=title_color,
        )
        if body:
            ax.text(
                x + w / 2,
                y + h - 0.48,
                body,
                ha="center",
                va="top",
                fontsize=6.25,
                color="#374151",
                linespacing=1.20,
            )

    def arrow(x1, y1, x2, y2, color=C_DARK, ls="-", rad=0.0, label=None, lx=None, ly=None):
        ax.annotate(
            "",
            xy=(x2, y2),
            xytext=(x1, y1),
            arrowprops=dict(
                arrowstyle="-|>,head_length=0.44,head_width=0.23",
                color=color,
                lw=1.1,
                linestyle=ls,
                connectionstyle=f"arc3,rad={rad}",
            ),
        )
        if label:
            ax.text(
                lx if lx is not None else (x1 + x2) / 2,
                ly if ly is not None else (y1 + y2) / 2,
                label,
                ha="center",
                va="center",
                fontsize=6.1,
                color=color,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.92),
            )

    # Each column has a separate gutter for arrows.
    box(
        0.12,
        2.58,
        3.34,
        1.52,
        "1. Entity linking",
        "Incoming records\nCandidate window ($W=32$)\nRanked declarations\nReverse dependencies",
        "#F8FAFC",
        "#64748B",
    )
    box(
        0.12,
        0.46,
        3.34,
        1.58,
        "2. Source records",
        "Original IDs and times\nTombstone set $\\mathcal{T}_t$\nRelation provenance\nRead-only queries",
        "#ECFDF5",
        C_STATIC,
        "#065F46",
    )
    box(
        4.04,
        2.58,
        3.36,
        1.52,
        "3a. Explicit revisions",
        "Override priority stack\nFirst and last reports\nVersion metadata\nCurrent / original",
        "#FFF7ED",
        C_ROW,
        "#9A3412",
    )
    box(
        4.04,
        0.46,
        3.36,
        1.58,
        "3b. Windowed statistics",
        "Signed or weighted inputs\nActive window $[t-\\tau,t]$\nScale $Q=2^{40}$\nExact integer subtraction",
        "#EFF6FF",
        C_OURS,
        C_OURS,
    )
    box(
        7.98,
        2.58,
        3.36,
        1.52,
        "4. Evidence retrieval",
        "Three hybrid seeds\nGraph diffusion ($\\alpha=0.65$)\nVersion selection\nLocal chain ($K=4$)",
        "#EFF6FF",
        C_OURS,
        C_OURS,
    )
    box(
        7.98,
        0.46,
        3.36,
        1.58,
        "5. Local repair",
        "Find affected mentions\nSkip deleted candidates\nSelect surviving winners\nMove original time slots",
        "#FDF2F8",
        C_NAIVE,
        "#831843",
    )
    arrow(1.79, 2.54, 1.79, 2.08)
    arrow(3.51, 1.68, 4.00, 2.98, C_STATIC)
    arrow(3.51, 1.22, 4.00, 1.22, C_OURS)
    arrow(7.44, 3.35, 7.94, 3.35, C_ROW)
    arrow(7.44, 1.72, 7.94, 2.98, C_OURS)
    arrow(7.94, 1.22, 7.44, 1.22, C_NAIVE, ls="--")
    ax.plot([1.79, 1.79, 9.66], [0.40, -0.08, -0.08], color=C_NAIVE, lw=1.1, ls="--")
    arrow(9.66, -0.09, 9.66, 0.41, C_NAIVE, ls="--")
    ax.text(
        5.72,
        -0.08,
        "Source retraction triggers local repair",
        ha="center",
        va="center",
        color="#831843",
        fontsize=6.4,
        bbox=dict(fc="white", ec="none", pad=2),
    )
    save_fig(fig, "fig1_architecture")


def make_fig2_theory_dynamics(data: dict) -> None:
    d1 = data["d1_exact"]
    tr = data["d1_coupled_seed0"]
    d2 = data["d2_decay"]

    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.45))

    # (a) Exact Clipped Drift Phase Portrait (fixing upper root 0.986 and D(1) = -0.0037 < 0)
    ax = axes[0]
    w = np.array(d1["grid"], dtype=float)
    du = np.array(d1["ungated_drift"], dtype=float) * 1e3
    dg = np.array(d1["gated_drift"], dtype=float) * 1e3
    roots = d1["roots"]
    ax.axhline(0.0, color="#9CA3AF", lw=0.8, ls="--")
    ax.plot(w, du, color=C_UNGATED, lw=1.6, label="Ungated (clipped)")
    ax.plot(w, dg, color=C_OURS, lw=1.6, ls="-.", label="Write-Gated")
    ax.scatter([roots[0], roots[2]], [0, 0], color=C_UNGATED, s=24, zorder=5)
    ax.scatter([roots[1]], [0], facecolors="white", edgecolors=C_UNGATED, s=28, lw=1.3, zorder=5)
    ax.annotate(
        f"low {roots[0]:.3f}",
        (roots[0], 0),
        xytext=(0.04, 4.8),
        fontsize=6.1,
        arrowprops=dict(arrowstyle="->", lw=0.7, color=C_UNGATED),
        color=C_UNGATED,
    )
    ax.annotate(
        f"unstable\n{roots[1]:.3f}",
        (roots[1], 0),
        xytext=(0.24, -10.5),
        fontsize=6.1,
        arrowprops=dict(arrowstyle="->", lw=0.7, color=C_UNGATED),
        color=C_UNGATED,
    )
    ax.annotate(
        f"interior root\n{roots[2]:.3f} ($D(1)<0$)",
        (roots[2], 0),
        xytext=(0.48, 3.6),
        fontsize=6.0,
        arrowprops=dict(arrowstyle="->", lw=0.7, color=C_UNGATED),
        color=C_UNGATED,
    )
    ax.set_title("(a) Prop. 1 Clipped Drift $D(w)$", pad=6)
    ax.set_xlabel("Edge weight $w$")
    ax.set_ylabel("Conditional drift ($\\times 10^{-3}$)")
    ax.set_xlim(-0.03, 1.05)
    ax.set_ylim(-25, 8.5)
    ax.legend(frameon=False, loc="lower left", fontsize=6.2)

    # (b) 600-step Coupled Diffusion Finite-Window Residence
    ax = axes[1]
    steps_u, vals_u = zip(*tr["ungated_x"], strict=True)
    steps_gc, vals_gc = zip(*tr["gated_c"], strict=True)
    steps_gx, vals_gx = zip(*tr["gated_x"], strict=True)
    ax.axvspan(0, 25, color="#FDE68A", alpha=0.65, label="25-step noise")
    ax.plot(steps_u, vals_u, color=C_UNGATED, marker="s", ms=3.1, lw=1.5, label="Ungated $w_{AX}$")
    ax.plot(steps_gc, vals_gc, color=C_OURS, marker="o", ms=3.1, lw=1.5, label="Gated $w_{AC}$")
    ax.plot(
        steps_gx,
        vals_gx,
        color=C_STATIC,
        marker="^",
        ms=2.9,
        lw=1.3,
        ls="--",
        label="Gated $w_{AX}\\equiv 0$",
    )
    ax.axhline(roots[1], color="#9CA3AF", lw=0.75, ls=":")
    ax.set_title("(b) 600-Step Coupled Trajectory", pad=6)
    ax.set_xlabel("Interaction step $t$")
    ax.set_ylabel("Associative weight")
    ax.set_ylim(-0.05, 1.35)
    ax.legend(frameon=False, ncol=2, loc="upper center", fontsize=5.9, columnspacing=0.7)

    # (c) Proposition 2 Pure-Plastic Row Cancellation vs Sub-Stochastic FLOOR
    ax = axes[2]
    dts = [r["dt"] for r in d2["row"]]
    ax.plot(
        dts,
        [r["target_score"] for r in d2["row"]],
        marker="s",
        ms=3.8,
        color=C_ROW,
        lw=1.6,
        label="ROW (pure row)",
    )
    ax.plot(
        dts,
        [r["target_score"] for r in d2["floor"]],
        marker="o",
        ms=3.8,
        color=C_OURS,
        lw=1.6,
        label="FLOOR ($b=1$)",
    )
    ax.plot(
        dts,
        [r["target_score"] for r in d2["leak"]],
        marker="^",
        ms=3.8,
        color=C_STATIC,
        lw=1.4,
        ls="--",
        label="LEAK",
    )
    ax.set_title("(c) Prop. 2 Decay Monotonicity", pad=6)
    ax.set_xlabel("Elapsed time $\\Delta t$ (days)")
    ax.set_ylabel("2-hop target score")
    ax.set_ylim(-0.015, 0.27)
    ax.legend(frameon=False, loc="center right", fontsize=6.1)

    fig.tight_layout(w_pad=1.45)
    save_fig(fig, "fig2_theory_dynamics")


def make_fig3_retrieval_pareto(data: dict) -> None:
    ma = data["summary"]["module_a"]
    bp = ma["by_probe"]

    fig, axes = plt.subplots(1, 2, figsize=(7.0, 3.2), gridspec_kw={"width_ratios": [1.45, 1.0]})

    # (a) Unified V4 4 Orthogonal Probe Types across Key Configurations
    ax = axes[0]
    probes = ["1hop_current", "2hop_current", "1hop_original", "2hop_retracted"]
    p_labels = ["1-Hop\nCurrent", "2-Hop\nCurrent", "1-Hop\nOriginal", "2-Hop\nRetracted"]
    x = np.arange(len(probes))

    series = [
        ("NC", "1-Step + LocalChain (NC)", C_STATIC),
        ("GC_Latest1", "Diffusion + Latest1", C_ROW),
        ("GC_NoTime", "Diffusion + NoTime", C_UNGATED),
        ("GC_FilterOnly", "Diffusion + Filter", C_NAIVE),
    ]
    # Plot 4 baselines + Full GC
    offsets = [-0.30, -0.15, 0.0, 0.15, 0.30]
    all_series = series + [("GC", "Diffusion + Chain (GC)", C_OURS)]
    for off, (m_key, m_lbl, col) in zip(offsets, all_series, strict=True):
        vals = [bp[p]["rates"][m_key] * 100 for p in probes]
        ax.bar(x + off, vals, width=0.14, color=col, label=m_lbl, edgecolor="white", linewidth=0.4)

    ax.set_xticks(x)
    ax.set_xticklabels(p_labels)
    ax.set_ylabel("CompleteChain@4 (%)")
    ax.set_ylim(0, 105)
    ax.set_title("(a) Retrieval by probe type", pad=6)
    ax.legend(
        frameon=False,
        ncol=2,
        loc="upper center",
        bbox_to_anchor=(0.5, -0.24),
        fontsize=6.1,
        columnspacing=0.9,
    )

    # (b) Overall CompleteChain@4 at fixed alpha
    ax = axes[1]
    methods_b = ["GF", "NC", "GC_Latest1", "GC_NoTime", "GC_FilterOnly", "GC"]
    labels_b = ["GF\n(Flat)", "NC\n(1-Step)", "GC\nLatest1", "GC\nNoTime", "GC\nFilter", "GC\n(Ours)"]
    colors_b = [C_NEUTRAL, C_STATIC, C_ROW, C_UNGATED, C_NAIVE, C_OURS]
    vals_b = [ma["fixed"]["rates"][m] * 100 for m in methods_b]
    bars = ax.bar(np.arange(len(methods_b)), vals_b, width=0.56, color=colors_b)
    for bar, v in zip(bars, vals_b, strict=True):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            v + 2.0,
            f"{v:.1f}%",
            ha="center",
            va="bottom",
            fontsize=6.2,
            fontweight="bold" if v > 80 else "normal",
        )
    ax.set_xticks(np.arange(len(methods_b)))
    ax.set_xticklabels(labels_b, fontsize=6.4)
    ax.set_ylabel("CompleteChain@4 (%)")
    ax.set_ylim(0, 102)
    ax.set_title("(b) Overall CompleteChain@4 ($n=288$)", pad=6)

    fig.tight_layout(w_pad=1.2)
    save_fig(fig, "fig3_retrieval_pareto")


def make_fig4_exact_unlearning(data: dict) -> None:
    mb = data["summary"]["module_b"]
    tim = data["timing"]["stats"]

    fig, axes = plt.subplots(1, 3, figsize=(7.4, 3.05))

    # (a) 4-Way Soft State: Habit Recovery Accuracy vs Bitwise Exact Cancellation (n=1000)
    ax = axes[0]
    m_keys = ["HebbianDualTrack", "LayeredAbelianState", "WindowedAbelianState", "DiscreteWindow"]
    m_lbls = ["Hebbian\nDual", "Layered\nFloat64", "Windowed\nInteger", "Discrete\nClipped"]
    rec_rates = [mb["state"][k]["recovery"] / mb["state"][k]["n"] * 100 for k in m_keys]
    cost_1000 = {r["method"]: r for r in mb["cost"] if r["n"] == 1000}
    exact_rates = [cost_1000[k]["exact"] / cost_1000[k]["count"] * 100 for k in m_keys]

    x = np.arange(len(m_keys))
    ax.bar(x - 0.17, rec_rates, width=0.32, color=C_OURS, label="Habit recovery")
    ax.bar(x + 0.17, exact_rates, width=0.32, color=C_STATIC, label="Bitwise agreement")
    for xi, rv, ov in zip(x, rec_rates, exact_rates, strict=True):
        ax.text(xi - 0.17, rv + 1.8, f"{rv:.1f}", ha="center", fontsize=5.9)
        ax.text(xi + 0.17, ov + 1.8, f"{ov:.0f}", ha="center", fontsize=5.9, color="#065F46")
    ax.set_xticks(x)
    ax.set_xticklabels(m_lbls, fontsize=6.1)
    ax.set_ylim(0, 116)
    ax.set_ylabel("Percentage (%)")
    ax.set_title("(a) Recovery and agreement", pad=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), fontsize=6.0)

    # (b) In-Memory Single-Item Retraction Latency across Stream Lengths n=100, 300, 1000 (No bogus speedup ratio!)
    ax = axes[1]
    ns = [100, 300, 1000]
    for m_k, lbl, col, mk in (
        ("HebbianDualTrack", "Hebbian (replay $n$)", C_UNGATED, "s"),
        ("DiscreteWindow", "Discrete (scan $n-1$)", C_ROW, "^"),
        ("WindowedAbelianState", "Windowed integer", C_OURS, "o"),
        ("LayeredAbelianState", "Layered float64", C_STATIC, "d"),
    ):
        ys = [tim[f"{n_val}/{m_k}"]["p50"] for n_val in ns]
        ax.plot(ns, ys, marker=mk, ms=4.0, lw=1.5, color=col, label=lbl)
    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlabel("Edge history length $n$")
    ax.set_ylabel("In-memory P50 latency ($\\mu$s, log)")
    ax.set_title("(b) Single-Item Retraction P50", pad=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), fontsize=6.0)

    # (c) The protocol bounds only the indexed median at the first deletion.
    ax = axes[2]
    red = mb["rediscovery"]
    series = [("Window scan", 0, "window_scan"), ("Indexed", 0, "indexed"), ("Indexed", 2, "indexed")]
    cats = [
        f"{name}\nStep {j + 1}\n({red['steps'][j][key]['joint_ok']}/{red['n_streams']})"
        for name, j, key in series
    ]
    pos_p50 = [red["steps"][j][key]["positions_fraction"][0] * 100 for _, j, key in series]
    cols_c = [C_ROW, C_OURS, C_STATIC]
    bars_c = ax.bar(np.arange(3), pos_p50, width=0.50, color=cols_c)
    ax.axhline(10.0, color=C_UNGATED, lw=1.1, ls="--", label="First-step indexed limit (10%)")
    for b_c, val in zip(bars_c, pos_p50, strict=True):
        ax.text(
            b_c.get_x() + b_c.get_width() / 2,
            val + 0.45,
            f"{val:.2f}%",
            ha="center",
            fontsize=6.3,
            fontweight="bold",
        )
    ax.set_xticks(np.arange(3))
    ax.set_xticklabels(cats, fontsize=6.1)
    ax.set_ylim(0, 14.5)
    ax.set_ylabel("Median Positions Reread (%)")
    ax.set_title("(c) Positions reread", pad=6)
    ax.legend(frameon=False, loc="upper center", bbox_to_anchor=(0.5, -0.26), fontsize=6.0)

    fig.tight_layout(w_pad=1.15)
    save_fig(fig, "fig4_exact_unlearning")


def make_fig5_llm_qa(data):
    cfg = data["llm"]["configs"]
    names = [
        "NC + Flat",
        "GC-Latest1 + Flat",
        "GC-NoTime + Flat",
        "GC-Filter + Flat",
        "GC + Flat",
        "GC + Epistemic",
    ]
    probes = ["1hop_current", "2hop_current", "1hop_original", "2hop_retracted"]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.45, 2.85), gridspec_kw={"width_ratios": [1.25, 1]})
    vals = np.array([[100 * cfg[m]["by_probe"][k]["accuracy"]["rate"] for k in probes] for m in names])
    ax.imshow(vals, aspect="auto", vmin=0, vmax=100, cmap="Blues")
    ax.set_yticks(range(len(names)), names, fontsize=6.8)
    ax.set_xticks(range(4), ["Current\n1-hop", "Current\n2-hop", "Original", "Retracted"], fontsize=6.5)
    ax.tick_params(length=0, pad=4)
    for (i, j), v in np.ndenumerate(vals):
        ax.text(j, i, f"{v:.1f}", ha="center", va="center", fontsize=7.1, color="white" if v > 55 else C_DARK)
    ax.set_title("(a) Exact answer accuracy (%)", pad=9)
    keys = ["complete_abstention", "abstention", "rule_fmr"]
    x = np.arange(len(keys))
    for m, d, c in zip(names[-2:], [-0.19, 0.19], [C_OURS, C_ROW], strict=True):
        rates = [cfg[m]["overall"][k]["rate"] for k in keys]
        vals = [100 * v if v is not None else np.nan for v in rates]
        bars = bx.bar(x + d, vals, 0.36, label=m, color=c)
        bx.bar_label(
            bars, labels=[f"{v:.1f}" if np.isfinite(v) else "n/a" for v in vals], padding=2, fontsize=6.2
        )
    bx.set_xticks(x, ["Abstain\nfull chain", "Abstain\nmissing", "Rule FMR\nmissing"], fontsize=6.6)
    bx.set_ylim(0, 131)
    bx.set_yticks([0, 25, 50, 75, 100])
    bx.set_title("(b) Evidence and abstention (%)", pad=9)
    bx.legend(frameon=False, loc="upper center", ncol=2, fontsize=6.3, columnspacing=1, handlelength=1.2)
    fig.tight_layout(w_pad=1.5)
    save_fig(fig, "fig5_llm_qa")


def main() -> None:
    sys.addaudithook(_offline_guard)
    configure_style()
    data = json.loads(DATA_PATH.read_bytes())
    make_fig1_architecture()
    make_fig2_theory_dynamics(data)
    make_fig3_retrieval_pareto(data)
    make_fig4_exact_unlearning(data)
    make_fig5_llm_qa(data)
    hashes = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(FIG_DIR.glob("fig*"))
        if p.suffix in {".png", ".pdf"}
    }
    hashes[DATA_PATH.name] = hashlib.sha256(DATA_PATH.read_bytes()).hexdigest()
    DATA_PATH.with_name("figure_hashes.json").write_bytes(
        (json.dumps(hashes, sort_keys=True, indent=2) + "\n").encode()
    )
    print(f"Generated all 5 PDF + PNG figures in {FIG_DIR}.")


if __name__ == "__main__":
    main()
