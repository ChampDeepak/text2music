"""
embed.py — Step 1 of the pipeline.

Extracts CLAP audio and text embeddings for every clip in the manifest,
saves them as .npz files, and updates manifest.csv with embedding_path.

Usage:
    python src/embed.py --manifest data/manifest.csv [--batch-size 32]
"""

import argparse
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import torch

warnings.filterwarnings("ignore")

# PyTorch 2.6+ defaults weights_only=True which breaks laion-clap's checkpoint.
# We patch torch.load once here to preserve backward-compatible behaviour.
_orig_torch_load = torch.load
def _patched_torch_load(*args, **kwargs):
    kwargs.setdefault("weights_only", False)
    return _orig_torch_load(*args, **kwargs)
torch.load = _patched_torch_load


# ---------------------------------------------------------------------------
# CLAP model (loaded once)
# ---------------------------------------------------------------------------

def load_clap():
    import laion_clap
    model = laion_clap.CLAP_Module(enable_fusion=False)
    model.load_ckpt()
    return model


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = a / (np.linalg.norm(a) + 1e-12)
    b = b / (np.linalg.norm(b) + 1e-12)
    return float(np.dot(a, b))


def embed_audio_batch(model, paths: list[str]) -> np.ndarray:
    """Return (N, D) float32 array of audio embeddings."""
    return model.get_audio_embedding_from_filelist(paths, use_tensor=False).astype(np.float32)


def embed_text_batch(model, texts: list[str]) -> np.ndarray:
    """Return (N, D) float32 array of text embeddings."""
    return model.get_text_embedding(texts, use_tensor=False).astype(np.float32)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description="Extract CLAP embeddings")
    parser.add_argument("--manifest", default="data/manifest.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--audio-root", default=".", help="Root dir for relative audio paths")
    args = parser.parse_args()

    manifest_path = Path(args.manifest)
    audio_root = Path(args.audio_root)

    df = pd.read_csv(manifest_path)
    total = len(df)
    print(f"Loaded manifest: {total} rows")

    # Load CLAP
    print("Loading CLAP model (laion/clap-htsat-unfused) …")
    model = load_clap()
    print("CLAP model ready.")

    # ------------------------------------------------------------------
    # 1. Audio embeddings
    # ------------------------------------------------------------------
    rows_to_embed = df[df["failed"].astype(str).str.lower() != "true"].copy()
    print(f"Rows to embed (audio): {len(rows_to_embed)}")

    embedding_paths = {}   # index → embedding_path
    batch_size = args.batch_size

    indices = rows_to_embed.index.tolist()
    for i in range(0, len(indices), batch_size):
        batch_idx = indices[i : i + batch_size]
        batch_rows = df.loc[batch_idx]

        abs_paths = [(audio_root / row["audio_path"]) for _, row in batch_rows.iterrows()]
        abs_paths_str = [str(p) for p in abs_paths]

        # Skip files that don't exist
        missing = [p for p in abs_paths if not p.exists()]
        if missing:
            print(f"  WARNING: {len(missing)} audio files missing in batch, skipping them")
            for idx2, row in batch_rows.iterrows():
                ap = audio_root / row["audio_path"]
                if not ap.exists():
                    embedding_paths[idx2] = None
            batch_idx = [idx2 for idx2 in batch_idx if (audio_root / df.at[idx2, "audio_path"]).exists()]
            batch_rows = df.loc[batch_idx]
            abs_paths_str = [str(audio_root / df.at[idx2, "audio_path"]) for idx2 in batch_idx]

        if not batch_idx:
            continue

        try:
            embs = embed_audio_batch(model, abs_paths_str)
        except Exception as e:
            print(f"  ERROR batch {i//batch_size}: {e}")
            for idx2 in batch_idx:
                embedding_paths[idx2] = None
            continue

        for k, idx2 in enumerate(batch_idx):
            row = df.loc[idx2]
            emb_path = Path(row["embedding_path"])
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(emb_path), embedding=embs[k])
            embedding_paths[idx2] = str(emb_path)

        done = min(i + batch_size, len(indices))
        print(f"  Audio embeddings: {done}/{len(indices)} ({100*done/len(indices):.1f}%)", end="\r")

    print(f"\nAudio embeddings complete.")

    # ------------------------------------------------------------------
    # 2. Text embeddings — unique texts
    # ------------------------------------------------------------------
    # C0 / C1 share same prompt_text; C2 uses expanded_prompt_text
    text_rows = []
    for idx, row in df.iterrows():
        if str(row.get("failed", "")).lower() == "true":
            continue
        condition = str(row["condition"])
        if condition == "C2":
            text = str(row["expanded_prompt_text"])
            key = f"text_c2/{row['prompt_id']}_{row['sample_id']}"
        else:
            text = str(row["prompt_text"])
            key = f"text/{row['prompt_id']}"
        text_rows.append((key, text))

    unique_texts = {}
    for key, text in text_rows:
        if key not in unique_texts:
            unique_texts[key] = text

    keys_list = list(unique_texts.keys())
    texts_list = [unique_texts[k] for k in keys_list]

    print(f"Unique text keys to embed: {len(keys_list)}")

    for i in range(0, len(keys_list), batch_size):
        batch_keys = keys_list[i : i + batch_size]
        batch_texts = texts_list[i : i + batch_size]
        try:
            embs = embed_text_batch(model, batch_texts)
        except Exception as e:
            print(f"  ERROR text batch {i//batch_size}: {e}")
            continue
        for k, key in enumerate(batch_keys):
            emb_path = Path("embeddings") / key
            emb_path = emb_path.with_suffix(".npz")
            emb_path.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(str(emb_path), embedding=embs[k])
        done = min(i + batch_size, len(keys_list))
        print(f"  Text embeddings: {done}/{len(keys_list)}", end="\r")

    print(f"\nText embeddings complete.")

    # ------------------------------------------------------------------
    # 3. Update manifest embedding_path column
    # ------------------------------------------------------------------
    for idx, ep in embedding_paths.items():
        if ep is not None:
            df.at[idx, "embedding_path"] = ep

    df.to_csv(manifest_path, index=False)
    print(f"Manifest updated: {manifest_path}")

    # Verify
    npz_count = sum(1 for idx in embedding_paths if embedding_paths[idx] is not None)
    print(f"\n=== embed.py complete ===")
    print(f"  Audio .npz files written: {npz_count}")
    print(f"  Text  .npz files written: {len(keys_list)}")


if __name__ == "__main__":
    main()
