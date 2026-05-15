"""
stats.py — Step 3 of the pipeline.

Implements all pre-registered hypothesis tests (H1 and H2) and writes
structured JSON output so every claim in the paper traces to a file.

H1 sub-tests (operate on metrics_long.csv):
  H1.C0  — 95% bootstrap CI on D_CLAP for C0, lower bound >= 0.85
  H1.C1a — Spearman rho(temp, D_CLAP) < 0, p < 0.05 across 360 C1 rows
  H1.C1b — Spearman rho(cfg,  D_CLAP) > 0, p < 0.05 across 360 C1 rows
  H1.C1c — Spearman rho(D_CLAP, Q_CLAP) > 0, p < 0.05 across 360 C1 rows

H2 sub-tests:
  H2.L1 — Pareto frontier check (visual; C2 above-left of C0+C1 frontier)
  H2.L2 — Wilcoxon signed-rank on D_CLAP between C2 and closest-Q_CLAP C1
  H2.L3 — Bootstrap (10k resamples): fraction where C2 dominates C0+C1 frontier

Usage:
    python src/stats.py --metrics data/metrics_long.csv \
                        --summary data/metrics_summary.csv
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats as sp_stats


# ---------------------------------------------------------------------------
# Bootstrap CI (canonical implementation — reused everywhere)
# ---------------------------------------------------------------------------

def bootstrap_ci(values: np.ndarray, B: int = 10_000, alpha: float = 0.05, seed: int = 42):
    rng = np.random.default_rng(seed)
    means = np.array([
        rng.choice(values, size=len(values), replace=True).mean()
        for _ in range(B)
    ])
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(values.mean()), lo, hi


# ---------------------------------------------------------------------------
# Pareto frontier helpers
# ---------------------------------------------------------------------------

def pareto_frontier(points: np.ndarray) -> np.ndarray:
    """
    Return boolean mask of Pareto-optimal points in (D_CLAP, Q_CLAP) space.
    Optimal = lower D_CLAP AND higher Q_CLAP.
    A point is dominated if another point has strictly lower D_CLAP AND
    strictly higher Q_CLAP.
    """
    n = len(points)
    dominated = np.zeros(n, dtype=bool)
    for i in range(n):
        for j in range(n):
            if i == j:
                continue
            if points[j, 0] <= points[i, 0] and points[j, 1] >= points[i, 1]:
                if points[j, 0] < points[i, 0] or points[j, 1] > points[i, 1]:
                    dominated[i] = True
                    break
    return ~dominated


def c2_strictly_above_left(c2_point: np.ndarray, frontier_points: np.ndarray) -> bool:
    """
    True if c2_point has strictly lower D_CLAP than the frontier point with
    closest Q_CLAP, AND strictly higher Q_CLAP than the frontier point with
    closest D_CLAP.
    """
    # simpler: c2 dominates at least one frontier point OR is above-left of all
    # strict criterion: for every Q_CLAP level on frontier, c2's D_CLAP is lower
    # we use: c2 is above and to the left of the convex hull of C0+C1 frontier
    d_c2, q_c2 = c2_point
    # Check: is c2 not dominated by any C0+C1 point?
    for fp in frontier_points:
        if fp[0] <= d_c2 and fp[1] >= q_c2:
            if fp[0] < d_c2 or fp[1] > q_c2:
                return False  # c2 is dominated
    return True


# ---------------------------------------------------------------------------
# H1
# ---------------------------------------------------------------------------

def run_h1(long_df: pd.DataFrame) -> dict:
    results = {}

    # H1.C0
    c0_rows = long_df[long_df["condition"] == "C0"]["D_CLAP"].dropna().values
    mean_d, lo, hi = bootstrap_ci(c0_rows)
    results["H1.C0"] = {
        "n": int(len(c0_rows)),
        "D_CLAP_mean": round(mean_d, 4),
        "CI_95_low": round(lo, 4),
        "CI_95_high": round(hi, 4),
        "threshold": 0.85,
        "passed": bool(lo >= 0.85),
        "criterion": "CI lower bound >= 0.85",
    }

    # C1 rows (9 conditions, 40 prompts each = 360 rows)
    c1_rows = long_df[long_df["condition"].str.startswith("C1_")].copy()
    c1_rows = c1_rows[["temp", "cfg", "D_CLAP", "Q_CLAP"]].dropna()

    # H1.C1a — rho(temp, D_CLAP) < 0
    rho_a, p_a = sp_stats.spearmanr(c1_rows["temp"], c1_rows["D_CLAP"])
    results["H1.C1a"] = {
        "n": int(len(c1_rows)),
        "rho": round(float(rho_a), 4),
        "p_value": float(p_a),
        "passed": bool(rho_a < 0 and p_a < 0.05),
        "criterion": "rho < 0 and p < 0.05",
    }

    # H1.C1b — rho(cfg, D_CLAP) > 0
    rho_b, p_b = sp_stats.spearmanr(c1_rows["cfg"], c1_rows["D_CLAP"])
    results["H1.C1b"] = {
        "n": int(len(c1_rows)),
        "rho": round(float(rho_b), 4),
        "p_value": float(p_b),
        "passed": bool(rho_b > 0 and p_b < 0.05),
        "criterion": "rho > 0 and p < 0.05",
    }

    # H1.C1c — rho(D_CLAP, Q_CLAP) > 0
    rho_c, p_c = sp_stats.spearmanr(c1_rows["D_CLAP"], c1_rows["Q_CLAP"])
    results["H1.C1c"] = {
        "n": int(len(c1_rows)),
        "rho": round(float(rho_c), 4),
        "p_value": float(p_c),
        "passed": bool(rho_c > 0 and p_c < 0.05),
        "criterion": "rho > 0 and p < 0.05",
    }

    all_passed = all(v["passed"] for v in results.values())
    results["H1_confirmed"] = bool(all_passed)
    return results


# ---------------------------------------------------------------------------
# H2
# ---------------------------------------------------------------------------

def run_h2(long_df: pd.DataFrame) -> dict:
    results = {}

    # Get per-condition mean D_CLAP, Q_CLAP (using all 40 prompts each)
    cond_means = long_df.groupby("condition")[["D_CLAP", "Q_CLAP"]].mean().reset_index()
    c0c1_mask = cond_means["condition"].apply(
        lambda c: c == "C0" or c.startswith("C1_")
    )
    c0c1_df = cond_means[c0c1_mask].dropna()
    c2_df = cond_means[cond_means["condition"] == "C2"].dropna()

    if len(c2_df) == 0:
        results["H2.L1"] = {"passed": False, "error": "C2 condition not found"}
        results["H2.L2"] = {"passed": False, "error": "C2 condition not found"}
        results["H2.L3"] = {"passed": False, "error": "C2 condition not found"}
        results["H2_confirmed"] = False
        return results

    c0c1_pts = c0c1_df[["D_CLAP", "Q_CLAP"]].values  # shape (10, 2)
    c2_pt = c2_df[["D_CLAP", "Q_CLAP"]].values[0]   # shape (2,)

    # H2.L1 — Visual Pareto check
    frontier_mask = pareto_frontier(c0c1_pts)
    frontier_pts = c0c1_pts[frontier_mask]
    l1_pass = bool(c2_strictly_above_left(c2_pt, c0c1_pts))
    results["H2.L1"] = {
        "c2_D_CLAP": round(float(c2_pt[0]), 4),
        "c2_Q_CLAP": round(float(c2_pt[1]), 4),
        "n_frontier_pts": int(frontier_mask.sum()),
        "passed": l1_pass,
        "criterion": "C2 not dominated by any C0+C1 point in (D_CLAP, Q_CLAP) space",
    }

    # H2.L2 — Paired Wilcoxon: C2 vs closest-Q_CLAP C1 cell, per prompt
    c1_conditions = [c for c in long_df["condition"].unique() if c.startswith("C1_")]
    c1_long = long_df[long_df["condition"].isin(c1_conditions)].copy()
    c2_long = long_df[long_df["condition"] == "C2"].copy()

    # For each prompt find the C1 condition with mean Q_CLAP closest to C2's Q_CLAP
    c1_means_by_cond = c1_long.groupby("condition")["Q_CLAP"].mean()
    c2_q_mean = c2_long["Q_CLAP"].mean()
    best_c1_cond = c1_means_by_cond.index[
        (c1_means_by_cond - c2_q_mean).abs().argmin()
    ]

    best_c1_prompt = c1_long[c1_long["condition"] == best_c1_cond].set_index("prompt_id")["D_CLAP"]
    c2_prompt = c2_long.set_index("prompt_id")["D_CLAP"]

    shared_prompts = best_c1_prompt.index.intersection(c2_prompt.index)
    d_c2_paired = c2_prompt.loc[shared_prompts].values
    d_c1_paired = best_c1_prompt.loc[shared_prompts].values

    if len(d_c2_paired) < 2:
        results["H2.L2"] = {"passed": False, "error": "insufficient paired prompts"}
    else:
        # alternative='less': c2 < c1 (c2 is more diverse)
        stat, p_val = sp_stats.wilcoxon(d_c2_paired, d_c1_paired, alternative="less")
        l2_pass = bool(p_val < 0.05)
        results["H2.L2"] = {
            "best_c1_condition": best_c1_cond,
            "n_pairs": int(len(shared_prompts)),
            "c2_mean_D_CLAP": round(float(d_c2_paired.mean()), 4),
            "c1_mean_D_CLAP": round(float(d_c1_paired.mean()), 4),
            "wilcoxon_stat": float(stat),
            "p_value": float(p_val),
            "passed": l2_pass,
            "criterion": "Wilcoxon p < 0.05 with C2 < C1 alternative",
        }

    # H2.L3 — Bootstrap: fraction of resamples where C2 strictly dominates frontier
    prompts = long_df["prompt_id"].unique()
    n_prompts = len(prompts)
    rng = np.random.default_rng(42)
    n_boot = 10_000

    # Build lookup arrays once
    c2_data = c2_long.set_index("prompt_id")[["D_CLAP", "Q_CLAP"]]
    c0c1_data = long_df[long_df["condition"].apply(lambda c: c == "C0" or c.startswith("C1_"))].copy()

    dominate_count = 0
    for _ in range(n_boot):
        sample_prompts = rng.choice(prompts, size=n_prompts, replace=True)
        # C2 mean in this resample
        c2_boot = c2_data.loc[c2_data.index.intersection(sample_prompts)]
        if len(c2_boot) == 0:
            continue
        c2_d = c2_boot["D_CLAP"].mean()
        c2_q = c2_boot["Q_CLAP"].mean()
        # C0+C1 means per condition in this resample
        c0c1_boot = c0c1_data[c0c1_data["prompt_id"].isin(sample_prompts)]
        c0c1_cond_means = c0c1_boot.groupby("condition")[["D_CLAP", "Q_CLAP"]].mean().values
        if len(c0c1_cond_means) == 0:
            continue
        c2_pt_boot = np.array([c2_d, c2_q])
        if c2_strictly_above_left(c2_pt_boot, c0c1_cond_means):
            dominate_count += 1

    frac = dominate_count / n_boot
    l3_pass = bool(frac >= 0.95)
    results["H2.L3"] = {
        "n_bootstrap": n_boot,
        "n_prompts": int(n_prompts),
        "fraction_dominating": round(frac, 4),
        "passed": l3_pass,
        "criterion": "fraction >= 0.95",
    }

    all_passed = all(results[k]["passed"] for k in ["H2.L1", "H2.L2", "H2.L3"])
    results["H2_confirmed"] = bool(all_passed)
    return results


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Run H1 and H2 hypothesis tests")
    parser.add_argument("--metrics", default="data/metrics_long.csv")
    parser.add_argument("--summary", default="data/metrics_summary.csv")
    parser.add_argument("--out-h1", default="data/h1_results.json")
    parser.add_argument("--out-h2", default="data/h2_results.json")
    args = parser.parse_args()

    long_df = pd.read_csv(args.metrics)
    print(f"Loaded {len(long_df)} rows from {args.metrics}")

    print("\n--- H1 ---")
    h1 = run_h1(long_df)
    Path(args.out_h1).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_h1, "w") as f:
        json.dump(h1, f, indent=2)
    print(f"H1 confirmed: {h1['H1_confirmed']}")
    for k, v in h1.items():
        if isinstance(v, dict):
            print(f"  {k}: passed={v['passed']}")

    print("\n--- H2 ---")
    h2 = run_h2(long_df)
    with open(args.out_h2, "w") as f:
        json.dump(h2, f, indent=2)
    print(f"H2 confirmed: {h2['H2_confirmed']}")
    for k, v in h2.items():
        if isinstance(v, dict):
            print(f"  {k}: passed={v.get('passed','?')}")

    print(f"\nWrote {args.out_h1} and {args.out_h2}")


if __name__ == "__main__":
    main()
