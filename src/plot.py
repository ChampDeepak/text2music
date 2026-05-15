"""
plot.py — Step 4 of the pipeline.

Generates:
  figs/pareto_plot.pdf  — Figure 1: D_CLAP vs Q_CLAP scatter with Pareto frontier
  figs/h1_heatmap.pdf   — Figure 2: temp × cfg heatmap of mean D_CLAP

Usage:
    python src/plot.py --summary data/metrics_summary.csv \
                       --long    data/metrics_long.csv \
                       --h2      data/h2_results.json
"""

import argparse
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np
import pandas as pd

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

CONDITION_ORDER = [
    "C0",
    "C1_t1.0_c0.5", "C1_t1.0_c1.0", "C1_t1.0_c1.5",
    "C1_t1.2_c0.5", "C1_t1.2_c1.0", "C1_t1.2_c1.5",
    "C1_t1.5_c0.5", "C1_t1.5_c1.0", "C1_t1.5_c1.5",
    "C2",
]

CONDITION_LABEL = {
    "C0": "C0 (default)",
    "C1_t1.0_c0.5": "t1.0/cfg0.5",
    "C1_t1.0_c1.0": "t1.0/cfg1.0",
    "C1_t1.0_c1.5": "t1.0/cfg1.5",
    "C1_t1.2_c0.5": "t1.2/cfg0.5",
    "C1_t1.2_c1.0": "t1.2/cfg1.0",
    "C1_t1.2_c1.5": "t1.2/cfg1.5",
    "C1_t1.5_c0.5": "t1.5/cfg0.5",
    "C1_t1.5_c1.0": "t1.5/cfg1.0",
    "C1_t1.5_c1.5": "t1.5/cfg1.5",
    "C2": "C2 (LLM expand)",
}


def pareto_frontier(pts: np.ndarray) -> np.ndarray:
    """Return boolean mask of non-dominated pts in (D_CLAP, Q_CLAP)."""
    n = len(pts)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if pts[j, 0] <= pts[i, 0] and pts[j, 1] >= pts[i, 1]:
                if pts[j, 0] < pts[i, 0] or pts[j, 1] > pts[i, 1]:
                    dominated[i] = True
                    break
    return ~dominated


# ---------------------------------------------------------------------------
# Figure 1 — Pareto Plot
# ---------------------------------------------------------------------------

def make_pareto_plot(summary_df: pd.DataFrame, h2: dict, out_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.2))

    c0c1_df = summary_df[summary_df["condition"].apply(
        lambda c: c == "C0" or c.startswith("C1_")
    )].copy()
    c2_df = summary_df[summary_df["condition"] == "C2"].copy()

    # Scatter C0+C1
    d_c0c1 = c0c1_df["D_CLAP_mean"].values
    q_c0c1 = c0c1_df["Q_CLAP_mean"].values
    d_c0c1_lo = c0c1_df["D_CLAP_mean"].values - c0c1_df["D_CLAP_ci_low"].values
    d_c0c1_hi = c0c1_df["D_CLAP_ci_high"].values - c0c1_df["D_CLAP_mean"].values
    q_c0c1_lo = c0c1_df["Q_CLAP_mean"].values - c0c1_df["Q_CLAP_ci_low"].values
    q_c0c1_hi = c0c1_df["Q_CLAP_ci_high"].values - c0c1_df["Q_CLAP_mean"].values

    # Color C0 grey, C1 by temperature
    colors_c0c1 = []
    sizes_c0c1 = []
    cmap = plt.cm.Blues
    temp_vals = {"1.0": 0.40, "1.2": 0.60, "1.5": 0.80}
    for _, row in c0c1_df.iterrows():
        cond = row["condition"]
        if cond == "C0":
            colors_c0c1.append("silver")
            sizes_c0c1.append(100)
        else:
            parts = cond.split("_")
            t_str = parts[1][1:]  # e.g. "1.2"
            colors_c0c1.append(cmap(temp_vals.get(t_str, 0.5)))
            sizes_c0c1.append(70)

    ax.errorbar(
        d_c0c1, q_c0c1,
        xerr=np.vstack([d_c0c1_lo, d_c0c1_hi]),
        yerr=np.vstack([q_c0c1_lo, q_c0c1_hi]),
        fmt="none", color="gray", alpha=0.4, linewidth=0.8, zorder=1,
    )
    ax.scatter(d_c0c1, q_c0c1, c=colors_c0c1, s=sizes_c0c1, zorder=3, edgecolors="dimgray", linewidths=0.5)

    # Pareto frontier of C0+C1
    pts = np.column_stack([d_c0c1, q_c0c1])
    mask = pareto_frontier(pts)
    fp = pts[mask]
    fp_sorted = fp[fp[:, 0].argsort()]  # sort by D_CLAP
    ax.step(fp_sorted[:, 0], fp_sorted[:, 1], where="post",
            color="steelblue", linewidth=1.4, linestyle="--", zorder=2, label="C0+C1 frontier")

    # C2 scatter
    if len(c2_df) > 0:
        d_c2 = c2_df["D_CLAP_mean"].values[0]
        q_c2 = c2_df["Q_CLAP_mean"].values[0]
        d_c2_lo = d_c2 - c2_df["D_CLAP_ci_low"].values[0]
        d_c2_hi = c2_df["D_CLAP_ci_high"].values[0] - d_c2
        q_c2_lo = q_c2 - c2_df["Q_CLAP_ci_low"].values[0]
        q_c2_hi = c2_df["Q_CLAP_ci_high"].values[0] - q_c2

        ax.errorbar(d_c2, q_c2,
                    xerr=np.array([[d_c2_lo], [d_c2_hi]]),
                    yerr=np.array([[q_c2_lo], [q_c2_hi]]),
                    fmt="none", color="darkorange", alpha=0.6, linewidth=1.2, zorder=4)
        ax.scatter([d_c2], [q_c2], c="darkorange", s=140, zorder=5,
                   marker="*", edgecolors="sienna", linewidths=0.8, label="C2 (LLM expand)")

        # Dominance annotation
        l2_pass = h2.get("H2.L2", {}).get("passed", False)
        l3_frac = h2.get("H2.L3", {}).get("fraction_dominating", None)
        if h2.get("H2_confirmed", False):
            ax.annotate("H2 ✓", xy=(d_c2, q_c2), xytext=(d_c2 - 0.01, q_c2 + 0.005),
                        fontsize=8, color="darkorange", fontweight="bold")

    # Labels
    ax.set_xlabel(r"$D_\mathrm{CLAP}$ (lower $=$ more diverse)", fontsize=10)
    ax.set_ylabel(r"$Q_\mathrm{CLAP}$ (higher $=$ better quality)", fontsize=10)
    ax.set_title("Diversity–Quality Trade-off: HeartMuLa Conditions", fontsize=10)

    # Legend patches
    grey_patch = mpatches.Patch(color="silver", label="C0 (default)")
    blue_patch = mpatches.Patch(color=cmap(0.60), label="C1 (decoding sweep)")
    orange_patch = mpatches.Patch(color="darkorange", label="C2 (LLM expand)")
    handles, labels_leg = ax.get_legend_handles_labels()
    ax.legend(handles=[grey_patch, blue_patch, orange_patch] + handles,
              fontsize=8, loc="lower right")

    ax.grid(True, linestyle=":", alpha=0.4)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
# Figure 2 — H1 Heatmap
# ---------------------------------------------------------------------------

def make_h1_heatmap(long_df: pd.DataFrame, out_path: Path) -> None:
    c1_df = long_df[long_df["condition"].str.startswith("C1_")].copy()
    pivot = c1_df.groupby(["temp", "cfg"])["D_CLAP"].mean().unstack(level="cfg")

    temps = sorted(pivot.index.tolist())
    cfgs = sorted(pivot.columns.tolist())

    data = pivot.values  # rows=temp, cols=cfg

    fig, ax = plt.subplots(figsize=(4, 3.2))
    im = ax.imshow(data, aspect="auto", cmap="RdYlGn_r", origin="lower",
                   vmin=np.nanmin(data) - 0.01, vmax=np.nanmax(data) + 0.01)
    plt.colorbar(im, ax=ax, label=r"Mean $D_\mathrm{CLAP}$")

    ax.set_xticks(range(len(cfgs)))
    ax.set_xticklabels([f"cfg={c}" for c in cfgs])
    ax.set_yticks(range(len(temps)))
    ax.set_yticklabels([f"t={t}" for t in temps])
    ax.set_xlabel("CFG scale", fontsize=9)
    ax.set_ylabel("Temperature", fontsize=9)
    ax.set_title(r"Mean $D_\mathrm{CLAP}$ across C1 conditions", fontsize=9)

    for i, t in enumerate(temps):
        for j, c in enumerate(cfgs):
            val = data[i, j]
            ax.text(j, i, f"{val:.3f}", ha="center", va="center", fontsize=7,
                    color="white" if val > np.nanmean(data) else "black")

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(out_path), bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Wrote {out_path}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Pareto plot and H1 heatmap")
    parser.add_argument("--summary", default="data/metrics_summary.csv")
    parser.add_argument("--long", default="data/metrics_long.csv")
    parser.add_argument("--h2", default="data/h2_results.json")
    parser.add_argument("--out-dir", default="figs")
    args = parser.parse_args()

    summary_df = pd.read_csv(args.summary)
    long_df = pd.read_csv(args.long)
    h2 = {}
    h2_path = Path(args.h2)
    if h2_path.exists():
        with open(h2_path) as f:
            h2 = json.load(f)

    out_dir = Path(args.out_dir)
    make_pareto_plot(summary_df, h2, out_dir / "pareto_plot.pdf")
    make_h1_heatmap(long_df, out_dir / "h1_heatmap.pdf")

    print("Figures complete.")


if __name__ == "__main__":
    main()
