"""
metrics.py — Step 2 of the pipeline.

For each (prompt_id, condition) group of 4 samples computes:
  D_CLAP   — mean pairwise cosine of CLAP audio embeddings (lower = more diverse)
  Q_CLAP   — mean text-audio CLAP cosine (higher = better quality)
  D_chroma — mean pairwise cosine of chroma CQT features (lower = more diverse)
  D_tempo  — std of BPM estimates (higher = more diverse)

Outputs:
  data/metrics_long.csv    (440 rows, one per prompt×condition)
  data/metrics_summary.csv (11 rows, one per condition, mean ± 95% CI)

Usage:
    python src/metrics.py --manifest data/manifest.csv
"""

import argparse
import warnings
from itertools import combinations
from pathlib import Path

import librosa
import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")

EXPECTED_SAMPLES = 4
EXPECTED_ROWS_LONG = 440


# ---------------------------------------------------------------------------
# Core metric helpers
# ---------------------------------------------------------------------------

def cosine(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b))


def mean_pairwise_cosine(vecs: list[np.ndarray]) -> float:
    """Mean of C(N,2) pairwise cosines."""
    sims = [cosine(vecs[i], vecs[j]) for i, j in combinations(range(len(vecs)), 2)]
    return float(np.mean(sims))


def load_audio_emb(emb_path: str) -> np.ndarray | None:
    try:
        return np.load(emb_path)["embedding"].ravel().astype(np.float64)
    except Exception:
        return None


def load_text_emb(prompt_id: str, condition: str, sample_id: int) -> np.ndarray | None:
    if condition == "C2":
        p = Path("embeddings") / "text_c2" / f"{prompt_id}_{sample_id}.npz"
    else:
        p = Path("embeddings") / "text" / f"{prompt_id}.npz"
    try:
        return np.load(str(p))["embedding"].ravel().astype(np.float64)
    except Exception:
        return None


def chroma_feature(audio_path: str) -> np.ndarray | None:
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        chroma = librosa.feature.chroma_cqt(y=y, sr=sr)
        return chroma.mean(axis=1).astype(np.float64)
    except Exception:
        return None


def tempo_bpm(audio_path: str) -> float | None:
    try:
        y, sr = librosa.load(audio_path, sr=None, mono=True)
        tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
        return float(np.atleast_1d(tempo)[0])
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Bootstrap CI (used by summarise)
# ---------------------------------------------------------------------------

def bootstrap_ci(values: np.ndarray, B: int = 10_000, alpha: float = 0.05):
    rng = np.random.default_rng(42)
    means = [rng.choice(values, size=len(values), replace=True).mean() for _ in range(B)]
    lo = float(np.percentile(means, 100 * alpha / 2))
    hi = float(np.percentile(means, 100 * (1 - alpha / 2)))
    return float(values.mean()), lo, hi


# ---------------------------------------------------------------------------
# Per-group computation
# ---------------------------------------------------------------------------

def compute_group_metrics(
    group_rows: pd.DataFrame,
    audio_root: Path,
) -> dict:
    """Compute all four metrics for one (prompt_id, condition) group."""
    assert len(group_rows) == EXPECTED_SAMPLES, f"Expected 4 samples, got {len(group_rows)}"

    # sort by sample_id
    group_rows = group_rows.sort_values("sample_id")
    condition = group_rows.iloc[0]["condition"]
    prompt_id = group_rows.iloc[0]["prompt_id"]
    temp = float(group_rows.iloc[0]["temp"])
    cfg = float(group_rows.iloc[0]["cfg"])

    # -- D_CLAP --
    audio_embs = []
    for _, row in group_rows.iterrows():
        emb = load_audio_emb(str(row["embedding_path"]))
        if emb is not None:
            audio_embs.append(emb)

    d_clap = mean_pairwise_cosine(audio_embs) if len(audio_embs) >= 2 else float("nan")

    # -- Q_CLAP --
    q_vals = []
    for _, row in group_rows.iterrows():
        audio_emb = load_audio_emb(str(row["embedding_path"]))
        text_emb = load_text_emb(prompt_id, condition, int(row["sample_id"]))
        if audio_emb is not None and text_emb is not None:
            q_vals.append(cosine(text_emb, audio_emb))
    q_clap = float(np.mean(q_vals)) if q_vals else float("nan")

    # -- D_chroma --
    chroma_vecs = []
    for _, row in group_rows.iterrows():
        ap = audio_root / row["audio_path"]
        cv = chroma_feature(str(ap))
        if cv is not None:
            chroma_vecs.append(cv)
    d_chroma = mean_pairwise_cosine(chroma_vecs) if len(chroma_vecs) >= 2 else float("nan")

    # -- D_tempo --
    tempos = []
    for _, row in group_rows.iterrows():
        ap = audio_root / row["audio_path"]
        t = tempo_bpm(str(ap))
        if t is not None:
            tempos.append(t)
    d_tempo = float(np.std(tempos, ddof=1)) if len(tempos) >= 2 else float("nan")

    return {
        "prompt_id": prompt_id,
        "condition": condition,
        "temp": temp,
        "cfg": cfg,
        "D_CLAP": d_clap,
        "D_chroma": d_chroma,
        "D_tempo": d_tempo,
        "Q_CLAP": q_clap,
    }


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def compute_summary(long_df: pd.DataFrame) -> pd.DataFrame:
    metrics = ["D_CLAP", "D_chroma", "D_tempo", "Q_CLAP"]
    rows = []
    for condition, grp in long_df.groupby("condition"):
        row = {"condition": condition}
        for m in metrics:
            vals = grp[m].dropna().values
            if len(vals) == 0:
                row[f"{m}_mean"] = float("nan")
                row[f"{m}_ci_low"] = float("nan")
                row[f"{m}_ci_high"] = float("nan")
            else:
                mean, lo, hi = bootstrap_ci(vals)
                row[f"{m}_mean"] = mean
                row[f"{m}_ci_low"] = lo
                row[f"{m}_ci_high"] = hi
        rows.append(row)
    return pd.DataFrame(rows)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Compute D_CLAP, Q_CLAP, D_chroma, D_tempo")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--audio-root", default=".", help="Root dir for relative audio paths")
    parser.add_argument("--out-long", default="data/metrics_long.csv")
    parser.add_argument("--out-summary", default="data/metrics_summary.csv")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    audio_root = Path(args.audio_root)

    df = pd.read_csv(manifest_path)
    # exclude only failed rows; keep C0-alias rows so all 11 conditions appear
    df = df[df["failed"].astype(str).str.lower() != "true"].copy()

    groups = list(df.groupby(["prompt_id", "condition"]))
    total_groups = len(groups)
    print(f"Groups (prompt × condition, excluding C0-alias): {total_groups}  (expected 440)")

    long_rows = []
    for i, ((pid, cond), grp) in enumerate(groups):
        if len(grp) != EXPECTED_SAMPLES:
            print(f"  WARNING: group ({pid}, {cond}) has {len(grp)} rows (expected 4) — skipping")
            continue
        try:
            metrics = compute_group_metrics(grp, audio_root)
            long_rows.append(metrics)
        except Exception as e:
            print(f"  ERROR group ({pid}, {cond}): {e}")
        if (i + 1) % 20 == 0 or (i + 1) == total_groups:
            print(f"  Progress: {i+1}/{total_groups}", end="\r")

    print(f"\nComputed metrics for {len(long_rows)} groups.")

    long_df = pd.DataFrame(long_rows)
    Path(args.out_long).parent.mkdir(parents=True, exist_ok=True)
    long_df.to_csv(args.out_long, index=False)
    print(f"Wrote {args.out_long}  ({len(long_df)} rows)")

    summary_df = compute_summary(long_df)
    summary_df.to_csv(args.out_summary, index=False)
    print(f"Wrote {args.out_summary}  ({len(summary_df)} rows)")

    if len(long_df) != EXPECTED_ROWS_LONG:
        print(f"  WARNING: expected {EXPECTED_ROWS_LONG} rows, got {len(long_df)}")
    else:
        print("\n  PASS: row count checks green.")


if __name__ == "__main__":
    main()
