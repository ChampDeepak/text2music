"""
build_manifest.py — Step 0 of the pipeline.

Walks audio/ to verify all expected WAV files exist, then writes
data/manifest.csv (one row per clip, append-only source of truth).

Usage:
    python src/build_manifest.py [--audio-dir audio] [--prompts prompts.json] \
                                  [--out data/manifest.csv]
"""

import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import soundfile as sf

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

C0_PARAMS = {"temp": 1.0, "cfg": 1.5, "top_k": 50, "top_p": ""}
C2_PARAMS = {"temp": 1.0, "cfg": 1.5, "top_k": 50, "top_p": ""}

EXPECTED_PROMPTS = 40
EXPECTED_SAMPLES = 4
EXPECTED_CONDITIONS = 11  # C0 + 9×C1 + C2
EXPECTED_ROWS = EXPECTED_PROMPTS * EXPECTED_CONDITIONS * EXPECTED_SAMPLES  # 1760

MANIFEST_FIELDS = [
    "prompt_id",
    "prompt_text",
    "axis",
    "condition",
    "temp",
    "cfg",
    "top_k",
    "top_p",
    "expanded_prompt_text",
    "sample_id",
    "seed",
    "audio_path",
    "embedding_path",
    "duration_s",
    "model_version",
    "clap_version",
    "failed",
    "failure_reason",
    "is_c0_alias",
]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def stable_seed(prompt_id: str, condition: str, sample_id: int) -> int:
    """Deterministic seed: sha256(prompt_id|condition|sample_id) mod 2^31.

    Uses sha256 so the result is stable regardless of PYTHONHASHSEED.
    """
    key = f"{prompt_id}|{condition}|{sample_id}"
    digest = hashlib.sha256(key.encode()).hexdigest()
    return int(digest[:8], 16) % (2**31)


def parse_condition_params(condition: str) -> dict:
    """Return {temp, cfg, top_k, top_p} for a condition directory name."""
    if condition == "C0":
        return C0_PARAMS.copy()
    if condition == "C2":
        return C2_PARAMS.copy()
    if condition.startswith("C1_"):
        # e.g. C1_t1.2_c1.0
        parts = condition.split("_")
        if len(parts) != 3 or not parts[1].startswith("t") or not parts[2].startswith("c"):
            raise ValueError(f"Cannot parse C1 condition name: {condition!r}")
        return {
            "temp": float(parts[1][1:]),
            "cfg": float(parts[2][1:]),
            "top_k": 50,
            "top_p": "",
        }
    raise ValueError(f"Unknown condition: {condition!r}")


def audio_duration(path: Path) -> float:
    """Return duration in seconds using soundfile (no decoding)."""
    info = sf.info(str(path))
    return round(info.frames / info.samplerate, 6)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def build_manifest(audio_dir: Path, prompts_path: Path, out_path: Path) -> None:
    # Load prompts index
    with open(prompts_path) as f:
        prompts_list = json.load(f)

    prompt_index: dict[str, dict] = {p["prompt_id"]: p for p in prompts_list}
    if len(prompt_index) != EXPECTED_PROMPTS:
        print(f"WARNING: expected {EXPECTED_PROMPTS} prompts, found {len(prompt_index)}")

    # Discover all condition directories
    conditions = sorted(d.name for d in audio_dir.iterdir() if d.is_dir())
    print(f"Conditions found ({len(conditions)}): {conditions}")
    if len(conditions) != EXPECTED_CONDITIONS:
        print(f"WARNING: expected {EXPECTED_CONDITIONS} conditions, found {len(conditions)}")

    rows: list[dict] = []
    missing_files: list[str] = []

    for condition in conditions:
        cond_dir = audio_dir / condition
        params = parse_condition_params(condition)

        # Is this the C0-alias cell?
        is_c0_alias = condition == "C1_t1.0_c1.5"

        prompt_dirs = sorted(d.name for d in cond_dir.iterdir() if d.is_dir())

        for prompt_id in prompt_dirs:
            if prompt_id not in prompt_index:
                print(f"WARNING: prompt dir {prompt_id!r} not in prompts.json — skipping")
                continue

            prompt_meta = prompt_index[prompt_id]
            prompt_text = prompt_meta["text"]
            axis = prompt_meta["axis"]
            c2_expansions = prompt_meta.get("c2_expansions", [])

            for sample_id in range(EXPECTED_SAMPLES):
                wav_path = cond_dir / prompt_id / f"{sample_id}.wav"
                rel_audio = str(wav_path.relative_to(audio_dir.parent))

                # Expected embedding path (populated by embed.py; recorded now for completeness)
                embedding_path = str(
                    Path("embeddings") / condition / prompt_id / f"{sample_id}.npz"
                )

                failed = False
                failure_reason = ""
                duration_s = ""

                if not wav_path.exists():
                    missing_files.append(str(wav_path))
                    failed = True
                    failure_reason = "file_missing"
                else:
                    try:
                        duration_s = audio_duration(wav_path)
                    except Exception as e:
                        failed = True
                        failure_reason = f"unreadable:{e}"

                # expanded_prompt_text: for C2, pick expansion by sample_id
                if condition == "C2" and c2_expansions:
                    expanded_prompt_text = c2_expansions[sample_id]
                else:
                    expanded_prompt_text = ""

                seed = stable_seed(prompt_id, condition, sample_id)

                rows.append(
                    {
                        "prompt_id": prompt_id,
                        "prompt_text": prompt_text,
                        "axis": axis,
                        "condition": condition,
                        "temp": params["temp"],
                        "cfg": params["cfg"],
                        "top_k": params["top_k"],
                        "top_p": params["top_p"],
                        "expanded_prompt_text": expanded_prompt_text,
                        "sample_id": sample_id,
                        "seed": seed,
                        "audio_path": rel_audio,
                        "embedding_path": embedding_path,
                        "duration_s": duration_s,
                        "model_version": "benjiaiplayground/HeartMuLa-oss-3B-bf16",
                        "clap_version": "laion/clap-htsat-unfused",
                        "failed": failed,
                        "failure_reason": failure_reason,
                        "is_c0_alias": is_c0_alias,
                    }
                )

    # Write CSV
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MANIFEST_FIELDS)
        writer.writeheader()
        writer.writerows(rows)

    # Verification report
    n_rows = len(rows)
    n_failed = sum(1 for r in rows if r["failed"])
    n_missing = len(missing_files)

    print(f"\n=== Manifest written: {out_path} ===")
    print(f"  Rows:          {n_rows}  (expected {EXPECTED_ROWS})")
    print(f"  Failed rows:   {n_failed}")
    print(f"  Missing files: {n_missing}")

    if n_rows != EXPECTED_ROWS:
        print(f"  ERROR: row count mismatch — expected {EXPECTED_ROWS}, got {n_rows}")
    if n_missing > 0:
        print("  Missing WAVs:")
        for p in missing_files[:20]:
            print(f"    {p}")
        if n_missing > 20:
            print(f"    ... and {n_missing - 20} more")

    if n_rows == EXPECTED_ROWS and n_failed == 0:
        print("\n  PASS: all checks green.")
        sys.exit(0)
    else:
        print("\n  FAIL: see warnings above.")
        sys.exit(1)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build data/manifest.csv from audio/")
    parser.add_argument("--audio-dir", default="audio", help="Path to audio directory")
    parser.add_argument("--prompts", default="prompts.json", help="Path to prompts.json")
    parser.add_argument("--out", default="data/manifest.csv", help="Output CSV path")
    args = parser.parse_args()

    build_manifest(
        audio_dir=Path(args.audio_dir),
        prompts_path=Path(args.prompts),
        out_path=Path(args.out),
    )


if __name__ == "__main__":
    main()
