"""
gen_numbers.py — generates paper/numbers.tex from stats JSON and metrics CSV.

Every number in paper.tex is defined here as a LaTeX \newcommand.
Run this after stats.py to update the paper with real values.

Usage:
    python src/gen_numbers.py --h1 data/h1_results.json \
                               --h2 data/h2_results.json \
                               --summary data/metrics_summary.csv \
                               --out paper/numbers.tex
"""

import argparse
import json
from pathlib import Path

import pandas as pd


def fmt3(v) -> str:
    """Format float to 3 decimal places."""
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return "---"


def fmt4(v) -> str:
    try:
        return f"{float(v):.4f}"
    except (TypeError, ValueError):
        return "---"


def pval_str(p) -> str:
    """Format p-value: scientific if < 0.001, else 3dp."""
    try:
        p = float(p)
        if p < 0.001:
            return f"$<$0.001"
        return f"{p:.3f}"
    except (TypeError, ValueError):
        return "---"


def ci_str(mean, lo, hi) -> str:
    return f"{fmt3(mean)} [{fmt3(lo)},~{fmt3(hi)}]"


def build_cmds(h1: dict, h2: dict, summary_df: pd.DataFrame) -> list[str]:
    idx = summary_df.set_index("condition")
    cmds = []

    def cmd(name: str, value: str) -> str:
        return rf"\newcommand{{\{name}}}{{{value}}}"

    # ------------------------------------------------------------------
    # Per-condition means from summary
    # ------------------------------------------------------------------
    cond_short = {
        "C0": "CZero",
        "C1_t1.0_c0.5": "COneTA",   # temp1.0 cfg0.5
        "C1_t1.0_c1.0": "COneTB",
        "C1_t1.0_c1.5": "COneTC",
        "C1_t1.2_c0.5": "COneTD",
        "C1_t1.2_c1.0": "COneTE",
        "C1_t1.2_c1.5": "COneTF",
        "C1_t1.5_c0.5": "COneTG",
        "C1_t1.5_c1.0": "COneTH",
        "C1_t1.5_c1.5": "COneTI",
        "C2": "CTwo",
    }
    for cond, short in cond_short.items():
        if cond not in idx.index:
            continue
        row = idx.loc[cond]
        for metric, mshort in [("D_CLAP", "DCLAP"), ("Q_CLAP", "QCLAP"),
                                ("D_chroma", "Dchroma"), ("D_tempo", "Dtempo")]:
            m = row.get(f"{metric}_mean")
            lo = row.get(f"{metric}_ci_low")
            hi = row.get(f"{metric}_ci_high")
            cmds.append(cmd(f"{short}{mshort}Mean", fmt3(m)))
            cmds.append(cmd(f"{short}{mshort}CILow", fmt3(lo)))
            cmds.append(cmd(f"{short}{mshort}CIHigh", fmt3(hi)))
            cmds.append(cmd(f"{short}{mshort}CI", ci_str(m, lo, hi)))

    # ------------------------------------------------------------------
    # H1 results
    # ------------------------------------------------------------------
    h1c0 = h1.get("H1.C0", {})
    cmds.append(cmd("HOneCZeroDCLAPMean", fmt3(h1c0.get("D_CLAP_mean"))))
    cmds.append(cmd("HOneCZeroCILow", fmt3(h1c0.get("CI_95_low"))))
    cmds.append(cmd("HOneCZeroCIHigh", fmt3(h1c0.get("CI_95_high"))))
    cmds.append(cmd("HOneCZeroPassed", "Yes" if h1c0.get("passed") else "No"))

    h1a = h1.get("H1.C1a", {})
    cmds.append(cmd("HOneANRows", str(h1a.get("n", ""))))
    cmds.append(cmd("HOneARho", fmt4(h1a.get("rho"))))
    cmds.append(cmd("HOneAPVal", pval_str(h1a.get("p_value"))))
    cmds.append(cmd("HOneAPassed", "Yes" if h1a.get("passed") else "No"))

    h1b = h1.get("H1.C1b", {})
    cmds.append(cmd("HOneBRho", fmt4(h1b.get("rho"))))
    cmds.append(cmd("HOneBPVal", pval_str(h1b.get("p_value"))))
    cmds.append(cmd("HOneBPassed", "Yes" if h1b.get("passed") else "No"))

    h1c = h1.get("H1.C1c", {})
    cmds.append(cmd("HOneCRho", fmt4(h1c.get("rho"))))
    cmds.append(cmd("HOneCPVal", pval_str(h1c.get("p_value"))))
    cmds.append(cmd("HOneCPassed", "Yes" if h1c.get("passed") else "No"))

    cmds.append(cmd("HOneConfirmed", "Yes" if h1.get("H1_confirmed") else "No"))

    # ------------------------------------------------------------------
    # H2 results
    # ------------------------------------------------------------------
    h2l1 = h2.get("H2.L1", {})
    cmds.append(cmd("HTwoLOnePassed", "Yes" if h2l1.get("passed") else "No"))
    cmds.append(cmd("CTwoDCLAPMeanStat", fmt3(h2l1.get("c2_D_CLAP"))))
    cmds.append(cmd("CTwoQCLAPMeanStat", fmt3(h2l1.get("c2_Q_CLAP"))))

    h2l2 = h2.get("H2.L2", {})
    cmds.append(cmd("HTwoLTwoBestCond", str(h2l2.get("best_c1_condition", "---")).replace("_", r"\_")))
    cmds.append(cmd("HTwoLTwoNPairs", str(h2l2.get("n_pairs", ""))))
    cmds.append(cmd("HTwoLTwoPVal", pval_str(h2l2.get("p_value"))))
    cmds.append(cmd("HTwoLTwoCTwoDCLAP", fmt3(h2l2.get("c2_mean_D_CLAP"))))
    cmds.append(cmd("HTwoLTwoCOneDCLAP", fmt3(h2l2.get("c1_mean_D_CLAP"))))
    cmds.append(cmd("HTwoLTwoPassed", "Yes" if h2l2.get("passed") else "No"))

    h2l3 = h2.get("H2.L3", {})
    cmds.append(cmd("HTwoLThreeFrac", fmt3(h2l3.get("fraction_dominating"))))
    cmds.append(cmd("HTwoLThreePct", f"{100*float(h2l3.get('fraction_dominating', 0)):.1f}\\%"))
    cmds.append(cmd("HTwoLThreePassed", "Yes" if h2l3.get("passed") else "No"))

    cmds.append(cmd("HTwoConfirmed", "Yes" if h2.get("H2_confirmed") else "No"))

    return cmds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--h1", default="data/h1_results.json")
    parser.add_argument("--h2", default="data/h2_results.json")
    parser.add_argument("--summary", default="data/metrics_summary.csv")
    parser.add_argument("--out", default="paper/numbers.tex")
    args = parser.parse_args()

    h1 = json.loads(Path(args.h1).read_text())
    h2 = json.loads(Path(args.h2).read_text())
    summary_df = pd.read_csv(args.summary)

    cmds = build_cmds(h1, h2, summary_df)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("% Auto-generated by src/gen_numbers.py — do not edit by hand\n" +
                   "\n".join(cmds) + "\n")
    print(f"Wrote {len(cmds)} commands to {out}")


if __name__ == "__main__":
    main()
