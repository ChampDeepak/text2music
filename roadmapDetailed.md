# roadmapDetailed.md — Task-by-Task Execution Plan

> **Before executing any task, read `context.md` in full.** It defines the data model, hypotheses, hygiene rules, and directory structure that every task assumes.
>
> Each task block below is **self-contained**. It lists prerequisites, inputs, step-by-step actions, expected outputs, and done-when criteria. The agent should be able to execute any task by reading `context.md` + the relevant task block, with no extra search.

---

## Task index

| # | Task | Day | Outputs |
|---|---|---|---|
| 1 | Project scaffolding | 3 | directory tree, `requirements.txt`, empty `manifest.csv` |
| 2 | Curate the 40-prompt set | 3 | `prompts.json` |
| 3 | Smoke-test environment (MusicGen + CLAP) | 3 | one demo wav, one CLAP embedding |
| 4 | Implement `generate.py` | 4 | working script, 3-prompt smoke output |
| 5 | Run full C0 + C1 generation | 5 | 1,440 (or 1,600 incl. C0) wavs in `audio/` |
| 6 | Implement `embed.py` | 6 | working script, embeddings for C0+C1 |
| 7 | Implement `metrics.py` (D_*, Q_*) | 6 | `metrics_long.csv` for C0+C1 (400 rows) |
| 8 | Design + freeze C2 meta-prompt | 7 | `meta_prompt.txt` |
| 9 | Run C2 generation | 8 | 160 wavs + embeddings + metrics_long rows for C2 |
| 10 | (optional) Run C3 generation | 9 | C3 audio + metrics |
| 11 | Implement `src/stats.py::bootstrap_ci` | 6 | shared utility |
| 12 | Test H1 (4 sub-tests) | 8 | `data/h1_results.json` |
| 13 | Test H2 (3 layers) | 8 | `data/h2_results.json` |
| 14 | Build `metrics_summary.csv` | 9 | 11-row table with CIs |
| 15 | Build Pareto plot | 9 | `figs/pareto.pdf` |
| 16 | Build qualitative panel | 10 | `figs/qualitative_panel.pdf` |
| 17 | Run human eval | 10 | `data/human_eval_ratings.csv` |
| 18 | Paper draft v1 | 11 | `paper/paper.tex` |
| 19 | Verify every numeric claim | 12 | `paper.tex` v2; the human writes limitations |
| 20 | Reproducibility + AI Involvement checklists | 13 | `paper/reproducibility.md`, `paper/ai_involvement.md` |
| 21 | Repo packaging + Zenodo upload | 14 | public repo + DOI |
| 22 | OpenReview submission | 15 | submission confirmation |

---

## Task 1 — Project scaffolding

**Goal:** Create the canonical directory tree and pin the dependency set.

**Prerequisites:** none.

**Inputs:** `context.md` §6 (canonical directory layout).

**Steps:**
1. Create the directories listed in `context.md` §6 (`src/`, `audio/`, `embeddings/`, `data/`, `figs/`, `tables/`, `paper/`, `notebooks/`).
2. Create an empty `manifest.csv` with the column headers from `context.md` §5.1 (no rows yet).
3. Write `requirements.txt` with pinned versions for: `torch==2.1.2`, `torchaudio==2.1.2`, `audiocraft==1.3.0`, `transformers==4.40.0`, `laion-clap==1.1.6`, `librosa==0.10.1`, `numpy==1.26.4`, `scipy==1.11.4`, `pandas==2.2.0`, `matplotlib==3.8.0`, `seaborn==0.13.0`, `anthropic==0.25.0`, `tqdm==4.66.0`. Confirm versions against current Colab T4 compatibility before locking.
4. Create a stub `notebooks/reproduce.ipynb` (one markdown cell stating "regenerates all figures and tables from scratch").
5. Create a stub `paper/ai_involvement.md` with sections "What the AI did", "What the human did", "What the human reviewed and approved" — populate as work proceeds.
6. Initialize a git repo. First commit: scaffolding only.

**Outputs:** directory tree + `requirements.txt` + empty `manifest.csv` + stub notebook + stub `ai_involvement.md`.

**Done when:** `tree -L 2` matches §6 of `context.md`. `pip install -r requirements.txt` succeeds inside a fresh venv (or Colab cell).

---

## Task 2 — Curate the 40-prompt set

**Goal:** Produce the frozen `prompts.json` covering 4 axes × 10 prompts.

**Prerequisites:** Task 1.

**Inputs:** `context.md` §4 (prompt axes).

**Steps:**
1. Draft 10 prompts per axis: genre-only, genre+mood, genre+instrumentation, free-form descriptive.
2. Sanity-check each prompt:
   - English, < 30 words.
   - No proper nouns (no artist names, no song titles).
   - Specific enough to constrain MusicGen but not redundant.
3. Assign deterministic IDs `p01`–`p40` (axis-1: p01–p10, axis-2: p11–p20, etc.).
4. Save as `prompts.json`:
   ```json
   [
     {"prompt_id": "p01", "axis": "genre", "text": "lo-fi hip hop beat"},
     ...
   ]
   ```
5. **Human curation step:** the human author reviews the full list and signs off. Log approval in `paper/ai_involvement.md`.

**Outputs:** `prompts.json` (40 entries) — frozen. Do not modify after this point without resetting downstream artifacts.

**Done when:** `prompts.json` has 40 entries with valid axis labels and unique IDs, and the human has signed off.

---

## Task 3 — Smoke-test environment (MusicGen + CLAP)

**Goal:** Confirm the Colab environment can run MusicGen-medium and LAION-CLAP end-to-end on one prompt.

**Prerequisites:** Task 1.

**Inputs:** `requirements.txt`.

**Steps:**
1. In `notebooks/reproduce.ipynb`, add a "smoke test" section:
   - Install from `requirements.txt`.
   - Load `facebook/musicgen-medium` via `audiocraft.MusicGen.get_pretrained`.
   - Generate one 10-second clip from "lo-fi hip hop beat" with default params and a fixed seed.
   - Save to `audio/smoke/test.wav`.
   - Load `laion/clap-htsat-unfused`, embed the wav, embed the text prompt, print cosine similarity.
2. Confirm GPU memory and runtime: ~30s/clip on T4 is acceptable; > 60s means switch to MusicGen-small for smoke and revisit.
3. Pin the exact commit SHAs of MusicGen and CLAP in the manifest schema (`model_version`, `clap_version`).
4. Log the smoke test outputs (audio path + cosine number) in `paper/ai_involvement.md`.

**Outputs:** `audio/smoke/test.wav`, one printed cosine number.

**Done when:** the notebook runs end-to-end without error and produces a non-empty wav and a finite cosine similarity.

---

## Task 4 — Implement `generate.py`

**Goal:** A single CLI script that generates audio for any (prompt, condition, sample_id) tuple, deterministically, and updates the manifest.

**Prerequisites:** Task 3.

**Inputs:** `prompts.json`, `requirements.txt`.

**Steps:**
1. Define CLI: `python -m src.generate --prompts prompts.json --condition <C0|C1_t<x>_c<y>|C2|C3> --samples 4 --manifest data/manifest.csv --audio-dir audio/`.
2. For each (prompt, sample_id):
   - Compute `seed = hash((prompt_id, condition, sample_id)) & 0x7FFFFFFF`.
   - Set seeds in `random`, `numpy`, `torch`, `torch.cuda`.
   - Call MusicGen with the condition's params (temp, cfg, top_k=250 unless overridden).
   - For C2: use the expanded prompt text from `data/expansions.csv` instead of the base prompt; record both in the manifest.
   - Save audio to `audio/{condition}/{prompt_id}/{sample_id}.wav`.
   - Append a row to `manifest.csv` with all columns from §5.1.
3. **Idempotency:** if the audio file already exists and the manifest row already exists, skip — do not regenerate. This is critical for resuming after a Colab disconnect.
4. **Failure handling:** on exception, log `failed=True` + `failure_reason` in the manifest. Continue with remaining samples.
5. Smoke-test by generating C0 for the first 3 prompts only (12 clips). Verify manifest rows + audio files. Confirm reproducibility: rerun with the same args; nothing should be regenerated.

**Outputs:** `src/generate.py`, 12 smoke-test wavs, 12 manifest rows.

**Done when:** smoke test produces 12 valid wavs, all logged in the manifest, and a rerun produces no new files (idempotent).

---

## Task 5 — Run full C0 + C1 generation

**Goal:** Generate all C0 and C1 audio (160 + 1,440 = 1,600 clips, with the (1.0, 3.0) cell deduplicated as noted in `context.md` §4).

**Prerequisites:** Task 4 passing smoke test.

**Inputs:** `prompts.json`, `src/generate.py`.

**Steps:**
1. Run C0: `python -m src.generate --prompts prompts.json --condition C0 --samples 4`.
2. Loop over the 9 C1 cells (3 temps × 3 cfgs). For the cell `(temp=1.0, cfg=3.0)`: instead of regenerating, write manifest rows that reference the C0 audio paths under condition label `C1_t1.0_c3.0`. For all other cells: generate normally.
3. Monitor GPU usage; if Colab disconnects, restart and rerun — `generate.py` is idempotent, so it resumes.
4. Sanity-check counts: after this task, `manifest.csv` should have 160 (C0) + 8 × 40 × 4 = 1,280 (new C1) + 160 (deduplicated C1_t1.0_c3.0 rows) = 1,600 rows for C0+C1.

**Outputs:** ~1,440 new wav files; 1,600 total C0+C1 manifest rows.

**Done when:** `manifest.csv` row counts match the expected breakdown above and no rows have `failed=True` (or, if some do, < 5% and the reasons are logged).

---

## Task 6 — Implement `embed.py`

**Goal:** Compute CLAP audio embeddings for every clip and CLAP text embeddings for every prompt.

**Prerequisites:** Task 5.

**Inputs:** `manifest.csv`, audio files.

**Steps:**
1. Define CLI: `python -m src.embed --manifest data/manifest.csv --embeddings-dir embeddings/`.
2. For each manifest row not yet embedded:
   - Load audio at the model's expected sample rate (48kHz for LAION-CLAP).
   - Compute audio embedding; save as `.npz` at `embeddings/{condition}/{prompt_id}/{sample_id}.npz`.
   - Update the manifest row's `embedding_path` column.
3. Separately compute text embeddings for the 40 base prompts AND for the C2 expanded prompts. Save to `embeddings/text/{prompt_id}.npz` (base) and `embeddings/text/{prompt_id}_C2_{sample_id}.npz` (expansions).
4. Idempotent: skip if the npz already exists.
5. Smoke-test on C0 only first; verify embedding shape is (1, 512) (or whatever LAION-CLAP returns — confirm and document).

**Outputs:** `src/embed.py`, ~1,760 audio embeddings, ~200 text embeddings (40 base + 160 C2 expansions once C2 is generated).

**Done when:** every non-failed manifest row has a valid `embedding_path` and the file exists with the expected shape.

---

## Task 7 — Implement `metrics.py` (D_*, Q_*)

**Goal:** From embeddings, compute `D_CLAP`, `D_chroma`, `D_tempo`, `Q_CLAP` per (prompt, condition). Output `metrics_long.csv`.

**Prerequisites:** Task 6.

**Inputs:** `manifest.csv`, embeddings, audio files.

**Steps:**
1. Define CLI: `python -m src.metrics --manifest data/manifest.csv --out data/metrics_long.csv`.
2. For each (prompt, condition) group of 4 samples:
   - Load the 4 CLAP audio embeddings.
   - **D_CLAP:** compute the 6 pairwise cosine similarities, take the mean. (One scalar.)
   - **D_chroma:** load the 4 wavs, compute `librosa.feature.chroma_cqt` per clip, average over time to get a 12-dim vector per clip, take mean of 6 pairwise cosines. (One scalar.)
   - **D_tempo:** estimate BPM per clip via `librosa.beat.beat_track`; compute std of the 4 BPM values. (One scalar.)
   - **Q_CLAP:** load the text embedding (the *base* prompt for C0/C1, the *base* prompt for C2 too — we measure faithfulness to the user's stated intent, not to the expansion). Compute cosine between text and each of 4 audio embeddings; average. (One scalar.)
3. Write one row per (prompt, condition) to `metrics_long.csv` with columns from §5.2.
4. Sanity-check: 40 prompts × 11 conditions = 440 rows once C2 is in.
5. Verify D_CLAP values are in [0, 1] (typical CLAP cosines), D_chroma in [-1, 1] (chroma can be negative), D_tempo ≥ 0, Q_CLAP in [0, 1].

**Outputs:** `src/metrics.py`, `data/metrics_long.csv` (400 rows initially for C0+C1, 440 after C2).

**Done when:** `metrics_long.csv` has the right row count, no NaNs, value ranges as above. The "Q_CLAP for C2 uses base prompt embedding" decision is documented in the script's docstring.

---

## Task 8 — Design and freeze the C2 meta-prompt

**Goal:** A single Claude meta-prompt that takes one user prompt and returns 4 stylistically-divergent rewrites that preserve the user's stated intent.

**Prerequisites:** Task 2 (frozen prompts).

**Inputs:** `prompts.json`.

**Steps:**
1. Draft a meta-prompt with these constraints:
   - Input: one user prompt (free text).
   - Output: JSON list of exactly 4 rewrites.
   - Each rewrite preserves the **core intent** (genre/mood) but varies along **at least one** of: instrumentation, era/decade, tempo range, mood subtype, production style.
   - Rewrites are mutually distinct on at least 2 axes.
   - No rewrite mentions specific artists or songs.
   - Each rewrite is a single sentence, < 30 words.
2. Iterate manually on 3 prompts from `prompts.json` (one genre-only, one genre+mood, one free-form). Adjust meta-prompt until all 3 produce 4 distinct, intent-preserving rewrites.
3. Freeze the meta-prompt verbatim in `meta_prompt.txt`. Do not modify after this point — it is published verbatim in the paper appendix.
4. Document the iteration history (versions, what changed, why) in `paper/ai_involvement.md`.

**Outputs:** `meta_prompt.txt`, expansion examples for the 3 test prompts.

**Done when:** the human author reviews and signs off on the frozen meta-prompt.

---

## Task 9 — Run C2 generation

**Goal:** Generate all 160 C2 audio clips using LLM-expanded prompts.

**Prerequisites:** Task 4, Task 8.

**Inputs:** `prompts.json`, `meta_prompt.txt`, `src/generate.py`.

**Steps:**
1. Write `src/expand.py`:
   - Reads `prompts.json`.
   - For each prompt, calls Claude API with `meta_prompt.txt` to get 4 rewrites.
   - Saves to `data/expansions.csv` with columns: `prompt_id`, `sample_id`, `expanded_text`. 40 × 4 = 160 rows.
   - Logs the API request/response in `data/expansion_log.jsonl` for full reproducibility.
   - Uses `claude-opus-4-7` (or whatever model the human selects), temperature 0.7, max_tokens 800.
2. Run expansion: `python -m src.expand`.
3. Run generation: `python -m src.generate --condition C2 --samples 4` — `generate.py` reads from `expansions.csv` for C2.
4. Run embedding: `python -m src.embed`.
5. Run metrics: `python -m src.metrics`.
6. Sanity-check: 160 new manifest rows, 160 new embeddings, 40 new metrics_long rows.

**Outputs:** `data/expansions.csv`, `data/expansion_log.jsonl`, 160 wavs, 160 embeddings, 40 metrics rows.

**Done when:** `metrics_long.csv` now has 440 rows (or fewer if some failed; investigate any failures).

---

## Task 10 — (Optional) Run C3 generation

**Goal:** Combine C2 prompt expansion with the best C1 (temp, cfg) cell.

**Prerequisites:** Task 9, Task 14 (need the C1 summary to identify the "best" cell).

**Inputs:** `data/expansions.csv`, `data/metrics_summary.csv`.

**Steps:**
1. Identify the C1 cell that maximizes a chosen objective. Default: highest Q_CLAP among cells with D_CLAP below the median C1 cell's D_CLAP. (Document this rule.)
2. Run `src.generate --condition C3 --samples 4` with that cell's (temp, cfg) and using the C2 expansions.
3. Run embed + metrics.
4. Skip this task if behind schedule.

**Outputs:** 160 C3 wavs + embeddings + 40 metrics rows.

**Done when:** `metrics_long.csv` has 480 rows OR the task is explicitly skipped (record the skip in `paper/ai_involvement.md`).

---

## Task 11 — Implement `src/stats.py`

**Goal:** Shared statistical utilities used by Tasks 12, 13, 14.

**Prerequisites:** Task 7.

**Inputs:** none beyond the conceptual specs in `context.md` §3.

**Steps:**
1. Implement `bootstrap_ci(values, n_boot=10000, ci=0.95, seed=42)`:
   - Resample `values` with replacement `n_boot` times.
   - Return `(mean, ci_low, ci_high)` using the percentile method.
2. Implement `paired_bootstrap_ci(a, b, n_boot=10000, ci=0.95, seed=42)`:
   - For paired data; resample row indices, return CI on `mean(a - b)`.
3. Implement `wilcoxon_signed_rank(diffs, alternative='less')`:
   - Wrap `scipy.stats.wilcoxon`.
4. Implement `spearman_with_p(x, y)` — wrap `scipy.stats.spearmanr`.
5. Implement `pareto_frontier(points)`:
   - Input: list of (D_CLAP, Q_CLAP) tuples.
   - Output: subset of points not dominated by any other (low D_CLAP, high Q_CLAP = better).
6. Implement `dominates_frontier(c2_point, frontier_points)`:
   - Returns True iff no `f` in `frontier_points` has `f.D_CLAP <= c2_point.D_CLAP AND f.Q_CLAP >= c2_point.Q_CLAP`.
7. Add unit tests in `tests/test_stats.py`. Cover trivial cases (all-equal data, single-point frontier).

**Outputs:** `src/stats.py`, `tests/test_stats.py`.

**Done when:** unit tests pass; functions are importable and documented.

---

## Task 12 — Test H1 (4 sub-tests)

**Goal:** Run the four pre-registered H1 tests and write results to `data/h1_results.json`.

**Prerequisites:** Task 7 (metrics_long for C0+C1), Task 11 (stats utilities).

**Inputs:** `data/metrics_long.csv` rows for C0 and C1 (40 + 360 = 400 rows).

### Layer-by-layer execution

This task has four independent sub-tests. Run all four; the JSON output records all four regardless of pass/fail.

#### H1a — Baseline similarity is high (D_CLAP ≥ 0.85 at C0)

1. Filter `metrics_long.csv` to `condition == "C0"` → 40 D_CLAP values.
2. Compute `bootstrap_ci(values, n_boot=10000)` → `(mean, ci_low, ci_high)`.
3. **Pass:** `ci_low >= 0.85`. **Fail:** otherwise. Record either way.

#### H1b — Increasing temperature monotonically decreases D_CLAP

1. Filter `metrics_long.csv` to `condition` starting with `C1_` → 360 rows.
2. Extract `temp` and `D_CLAP` columns.
3. Compute `spearman_with_p(temp, D_CLAP)` → `(rho, p)` across all 360 rows.
4. **Pass:** `rho < 0 AND p < 0.05`.
5. Also compute per-cfg Spearman (3 numbers, one per cfg ∈ {3.0, 2.0, 1.0}, each over 120 rows). Record all three for the paper.
6. Sanity check: also compute the 3 cell-mean triples and verify monotonic non-increase visually. (Eyeball check, not a test — record the means.)

#### H1c — Decreasing CFG monotonically decreases D_CLAP

1. Same filter as H1b.
2. Compute `spearman_with_p(cfg, D_CLAP)` across the 360 rows.
3. **Pass:** `rho > 0 AND p < 0.05` (lower cfg → lower D_CLAP, so cfg and D_CLAP move together → positive ρ).
4. Also compute per-temp Spearman (3 numbers). Record.

#### H1d — Trade-off exists (quality cost is real)

1. Same filter.
2. Compute `spearman_with_p(D_CLAP, Q_CLAP)` across the 360 rows.
3. **Pass:** `rho > 0 AND p < 0.05` (more diverse = lower D_CLAP = lower Q_CLAP — both are similarities so they correlate positively).
4. **Important:** the *direction* of this test depends on the convention. D_CLAP lower = more diverse. Q_CLAP higher = better. If diversity costs quality, then high-D_CLAP (less diverse) coincides with high-Q_CLAP (better) → positive ρ. Document this carefully in the test's docstring.

### Aggregation

Write `data/h1_results.json`:

```json
{
  "H1a": {"mean": ..., "ci_low": ..., "ci_high": ..., "pass": true/false},
  "H1b": {"rho": ..., "p": ..., "pass": ..., "per_cfg": {"3.0": ..., "2.0": ..., "1.0": ...}, "cell_means": [...]},
  "H1c": {"rho": ..., "p": ..., "pass": ..., "per_temp": {...}},
  "H1d": {"rho": ..., "p": ..., "pass": ...},
  "H1_overall": "confirmed" | "partial" | "disconfirmed"
}
```

**H1 overall:**
- "confirmed" if all 4 pass.
- "partial" if H1a passes and ≥ 2 of {H1b, H1c, H1d} pass.
- "disconfirmed" otherwise.

**Outputs:** `data/h1_results.json`.

**Done when:** the JSON file exists, all 4 sub-tests have numeric results, and the overall verdict is recorded.

---

## Task 13 — Test H2 (3 layers)

**Goal:** Run the three pre-registered H2 tests and write results to `data/h2_results.json`.

**Prerequisites:** Task 7 (full `metrics_long.csv` with C0, C1, C2), Task 11 (stats utilities).

**Inputs:** `data/metrics_long.csv` — all 440 rows.

### Layer-by-layer execution

Layers run in order. If Layer 1 fails (C2 not visually outside the frontier), record the failure but **still run Layers 2 and 3** for completeness — the paper benefits from full reporting.

#### Layer 1 — Visual Pareto check

1. Compute condition-level means across the 40 prompts:
   - For each of {C0, C1×9, C2}: `mean_D = mean(D_CLAP)`, `mean_Q = mean(Q_CLAP)`. → 11 (D, Q) points.
2. Compute the Pareto frontier of the C0+C1 set (10 points) using `pareto_frontier`.
3. Check whether C2's point `dominates_frontier` the frontier set.
4. Record:
   - The 11 mean points.
   - The frontier subset.
   - Whether C2 dominates: True / False.
5. **Note on orientation:** lower D_CLAP and higher Q_CLAP are both good. C2 dominates iff no frontier point has `D ≤ C2.D AND Q ≥ C2.Q`.

#### Layer 2 — Closest-quality-match paired Wilcoxon

1. Compute mean `Q_CLAP` for each of the 9 C1 cells across 40 prompts.
2. Find the C1 cell `c*` whose mean Q_CLAP is closest (in absolute distance) to C2's mean Q_CLAP.
3. Build a 40-row paired table:

   | prompt_id | D_CLAP_C2 | D_CLAP_c* | delta = C2 - c* |
   |---|---|---|---|

4. Run `wilcoxon_signed_rank(deltas, alternative='less')` (one-sided: C2 has *lower* D_CLAP than c*).
5. Compute median delta and `paired_bootstrap_ci(D_CLAP_C2, D_CLAP_c*)`.
6. Record:
   - Identity of `c*` (its temp, cfg).
   - The Q gap between C2 and c* (smaller is better; if > 0.02, flag in the paper).
   - Wilcoxon W statistic, p-value.
   - Median delta and 95% CI.
   - **Pass:** `p < 0.05 AND median_delta < 0`.

#### Layer 3 — Bootstrap dominance probability

This is the strongest test. The bootstrap operates on the **already-computed `metrics_long.csv`** — no audio is regenerated. (See the agent's existing understanding of why this is cheap.)

```
Set seed = 42 for reproducibility.
B = 10000
dominance_count = 0
for b in 1..B:
    Sample 40 prompt_ids from {p01..p40} with replacement.
    For each condition (C0, C1×9, C2):
        Look up the D_CLAP and Q_CLAP of the resampled prompts in metrics_long.csv.
        Compute mean_D and mean_Q over those 40 (with possible duplicates).
    Build the C0+C1 frontier from the 10 (mean_D, mean_Q) points.
    Test: does C2's mean point dominate that frontier?
    If yes: dominance_count += 1
dominance_prob = dominance_count / B
```

Record:
- `dominance_prob`.
- **Pass:** `dominance_prob >= 0.95`.

### Aggregation

Write `data/h2_results.json`:

```json
{
  "layer1_visual": {
    "condition_means": {"C0": [D, Q], "C1_t1.0_c3.0": [D, Q], ..., "C2": [D, Q]},
    "frontier_conditions": ["C1_t1.0_c3.0", ...],
    "c2_dominates": true/false
  },
  "layer2_paired": {
    "matched_c1_cell": "C1_t1.2_c2.0",
    "q_gap": 0.012,
    "wilcoxon_W": ..., "wilcoxon_p": ...,
    "median_delta": ..., "delta_ci": [low, high],
    "pass": true/false
  },
  "layer3_bootstrap": {
    "n_boot": 10000,
    "dominance_prob": 0.97,
    "pass": true/false
  },
  "H2_overall": "confirmed" | "matches_c1" | "disconfirmed"
}
```

**H2 overall:**
- "confirmed" if all 3 layers pass.
- "matches_c1" if Layer 1 passes but not all of {2, 3}, OR if dominance_prob is in [0.50, 0.95]. Frame as "two roads to the same frontier" per the §3 outcome table.
- "disconfirmed" if Layer 1 fails or dominance_prob < 0.50.

**Outputs:** `data/h2_results.json`.

**Done when:** the JSON exists with all 3 layer results and the overall verdict.

---

## Task 14 — Build `metrics_summary.csv`

**Goal:** Produce the 11-row publication table with bootstrap CIs for every metric.

**Prerequisites:** Task 7 (metrics_long with all 440 rows), Task 11 (bootstrap_ci), Task 17 (human eval — optional; if not done, leave Q_human columns blank).

**Inputs:** `data/metrics_long.csv`, `data/human_eval_ratings.csv` (if available).

**Steps:**
1. Group `metrics_long.csv` by `condition`. For each metric in {D_CLAP, D_chroma, D_tempo, Q_CLAP}:
   - Run `bootstrap_ci(values, n_boot=10000, seed=42)` on the 40 per-prompt values.
2. For Q_human: aggregate the human Likert ratings per condition and bootstrap.
3. Write `data/metrics_summary.csv` with columns: `condition`, then `<metric>_mean`, `<metric>_ci_low`, `<metric>_ci_high` for each of 5 metrics.
4. Order rows: C0, C1_t1.0_c3.0, ..., C1_t1.5_c1.0, C2, (C3 if present).

**Outputs:** `data/metrics_summary.csv`.

**Done when:** 11 rows × 16 columns (1 condition + 5 metrics × 3 CI fields), no NaNs except possibly Q_human if eval not yet done.

---

## Task 15 — Build the Pareto plot

**Goal:** A single-panel scatter plot showing C0, C1 cells, and C2 in (D_CLAP, Q_CLAP) space, with the Pareto frontier drawn.

**Prerequisites:** Task 14.

**Inputs:** `data/metrics_summary.csv`, `data/h2_results.json`.

**Steps:**
1. Implement `src/plot.py::plot_pareto`:
   - x-axis: D_CLAP (label: "Inter-sample CLAP similarity (lower = more diverse)").
   - y-axis: Q_CLAP (label: "Text-audio CLAP alignment (higher = better)").
   - Plot 9 C1 cells as one marker style (e.g., gray circles, sized by cfg, hue by temp).
   - Plot C0 as a distinct marker (e.g., black square).
   - Plot C2 as a distinct, prominent marker (e.g., red star).
   - Draw the C0+C1 Pareto frontier as a connecting line through frontier points.
   - Add 95% CI error bars on every point (from `metrics_summary.csv`).
   - Annotate frontier points with their (temp, cfg) values.
2. Save as `figs/pareto.pdf` and `figs/pareto.png` (300 dpi).

**Outputs:** `figs/pareto.pdf`, `figs/pareto.png`.

**Done when:** the plot is readable, points are correctly placed, frontier is clearly drawn, C2 is visually distinguishable, and the orientation matches the axis labels.

---

## Task 16 — Build the qualitative panel

**Goal:** A 3-prompt × 2-condition (C0 vs C2) grid of spectrograms + chroma plots, with audio links.

**Prerequisites:** Task 5, Task 9.

**Inputs:** `manifest.csv`, audio files.

**Steps:**
1. Pick 3 prompts: one where C2 dominates strongly, one where C2 ≈ C0, one where C0 wins (use `metrics_long.csv` to identify).
2. For each prompt × condition, load all 4 wavs.
3. For each wav, plot mel-spectrogram and chroma (`librosa.display.specshow`).
4. Lay out as a 3×8 grid: 3 prompts × (4 C0 + 4 C2 spectrograms).
5. Add audio file paths or QR-coded links to a public audio listing page.
6. Save as `figs/qualitative_panel.pdf`.

**Outputs:** `figs/qualitative_panel.pdf`.

**Done when:** spectrograms are readable and the visual difference between C0 and C2 is apparent for the dominance case.

---

## Task 17 — Run human eval

**Goal:** 4 raters × 60 stratified clips × 1–5 Likert "does this match the prompt?".

**Prerequisites:** Task 5, Task 9.

**Inputs:** `manifest.csv`, audio files.

**Steps:**
1. Stratified sample: 60 clips covering all 11 conditions and at least 6 prompts. Ensure each (condition, prompt) appears at most twice.
2. Generate `data/human_eval_form.csv` with columns: `clip_id`, `audio_path`, `prompt_text`, `rating_1_to_5`. Conditions are **not** revealed to raters.
3. Distribute to 4 raters (the human author, one collaborator, two friends). Ratings are independent.
4. Collect into `data/human_eval_ratings.csv` with `clip_id`, `rater_id`, `rating`.
5. Compute inter-rater agreement (Krippendorff's α or simple Pearson). Record in the paper.

**Outputs:** `data/human_eval_form.csv`, `data/human_eval_ratings.csv`.

**Done when:** 4 ratings × 60 clips = 240 ratings collected, no missing values.

---

## Task 18 — Paper draft v1

**Goal:** First complete draft of the paper.

**Prerequisites:** Tasks 12, 13, 14, 15, 16, 17.

**Inputs:** all artifacts above.

**Steps:**
1. Read the official CAISC LaTeX template from ./submissionTemplate/caisc_2026.tex. Do not modify class/style files.
2. Fill in `paper/paper.tex`:
   - Abstract (lead with the H2 verdict per the outcome table).
   - Introduction (problem, claim, contributions).
   - Method (cite `context.md` §4, `meta_prompt.txt`, prompt set).
   - Results (Pareto plot, summary table, H1 results, H2 results — pull every number from the JSON files; do not retype).
   - Discussion.
   - **Limitations: leave a placeholder; the human writes this.**
   - Reproducibility statement (point to `paper/reproducibility.md`).
   - AI Involvement statement (point to `paper/ai_involvement.md`).
3. Bib file (`refs.bib`) — cite MusicGen, LAION-CLAP, CFG, min-p, diverse beam search.
4. Compile; fix all warnings.

**Outputs:** `paper/paper.tex`, compiled PDF.

**Done when:** PDF compiles cleanly, every numeric claim has a CSV/JSON source, limitations placeholder is clearly marked.

---

## Task 19 — Verify every numeric claim

**Goal:** Every number in the paper traces to `metrics_long.csv`, `metrics_summary.csv`, `h1_results.json`, or `h2_results.json`. The human writes the limitations section.

**Prerequisites:** Task 18.

**Inputs:** `paper.tex`, all data artifacts.

**Steps:**
1. Implement `tools/verify_numbers.py`:
   - Parses `paper.tex` for all numeric literals.
   - For each number, search the data artifacts for a match (within 1e-3 tolerance).
   - Flag any number with no match.
2. Run; resolve every flag. Either fix the number or add a clear source comment in the .tex.
3. **Human writes the limitations section.** The agent must not draft it. The human's text is committed to `paper.tex`.
4. Compile again; review.

**Outputs:** `paper.tex` v2 with verified numbers + human-written limitations.

**Done when:** `verify_numbers.py` exits 0 (no unmatched numbers) and the limitations section is in the human's voice.

---

## Task 20 — Reproducibility + AI Involvement checklists

**Goal:** Complete CAISC's required disclosures.

**Prerequisites:** Task 19.

**Steps:**
1. `paper/reproducibility.md`: walk through each item in `roadmap.md` §9. Tick each.
2. `paper/ai_involvement.md`: by this point, the file has been logged throughout. Now finalize: write a top-level summary, tabulate per-task what the AI did vs. the human did vs. what the human reviewed.
3. Both files are referenced from the paper.

**Outputs:** finalized `paper/reproducibility.md`, `paper/ai_involvement.md`.

**Done when:** both files are complete and accurately reflect the work.

---

## Task 21 — Repo packaging + Zenodo upload

**Goal:** Public, citable artifact.

**Prerequisites:** Task 20.

**Steps:**
1. Public GitHub repo. Push everything except `audio/` (too large) and any private credentials.
2. Audio dataset → Zenodo (or HuggingFace Datasets) with a CC-BY license. Get a DOI.
3. Cite the DOI in the paper and in `README.md`.
4. Test reproducibility from a fresh Colab: clone repo, run `notebooks/reproduce.ipynb`, confirm it regenerates `figs/pareto.pdf` end-to-end. (May skip the full audio regeneration if it's too slow; document the shortcut.)

**Outputs:** public repo URL, Zenodo DOI.

**Done when:** an external reviewer could clone the repo and reproduce the Pareto plot from the published data without any private inputs.

---

## Task 22 — OpenReview submission

**Goal:** Submit by May 15, 2026, 23:59 AoE.

**Prerequisites:** Task 21.

**Steps:**
1. Log into OpenReview at https://openreview.net/group?id=CAISc/2026.
2. Select the **Verifiable Problems** track.
3. Fill: title, abstract, authors (humans first, AI involvement disclosed in the field), keywords, archival status.
4. Upload PDF and supplementary zip (code, manifest, summary CSV, JSON results, meta-prompt).
5. Link the public GitHub repo and Zenodo DOI.
6. Confirm the AI Involvement and Reproducibility checklists are attached.
7. Submit. Save the confirmation.

**Outputs:** OpenReview submission confirmation.

**Done when:** confirmation email received before deadline.

---

## How to fall back if behind schedule

Per `roadmap.md` §10, drop in this order:
1. Task 10 (C3)
2. Stable Audio comparison (already deferred)
3. Reduce Task 17 to 2 raters
4. Drop chroma + tempo metrics (keep CLAP only) — affects Tasks 7, 14, 15
5. Drop the free-form prompt axis (keep 3 axes × 10) — affects Task 2

Never drop: H1 + H2 testing (Tasks 12, 13), Pareto plot (Task 15), reproducibility checklist (Task 20).
