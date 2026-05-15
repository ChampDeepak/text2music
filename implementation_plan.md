# Implementation Plan: Hypothesis Testing & Paper Compilation

## Overview

The audio dataset is complete — 11 conditions × 40 prompts × 4 samples = **1,760 WAV files** are on disk.
The remaining work is a six-step pipeline that takes raw audio → statistical results → figures → LaTeX paper.

**Central question:** *How do we maximize diversity without destroying audio quality?*

---

## Open Questions

> [!IMPORTANT]
> **Q1 — Python environment**: Do you want to run the pipeline locally (using `.venv` in the workspace) or on Colab/Kaggle? This affects where `laion-clap` is loaded from and whether GPU is available for embedding extraction.  Answer : run locally, my machine has gpu.

> [!IMPORTANT]
> **Q2 — Manifest existence**: There is no `data/manifest.csv` yet. Should I auto-build it from the audio folder structure + `prompts.json`, or do you have a manifest from the Kaggle run that I should import first?  Answer : auto-build it from the audio folder structure + `prompts.json`.

> [!IMPORTANT]
> **Q3 — C1 / C0 deduplication**: Per `context.md §4`, the `C1_t1.0_c1.5` cell shares audio with `C0`. Should the manifest point both condition labels to the same WAV files (single physical copy, two rows), or did the Kaggle notebooks generate separate copies?  Answer : kaggle just generated c0 and then manually I created new folder for C1_t1.0_c1.5 and copied the c0 files into it and changed the names of the files from c0 to C1_t1.0_c1.5. So it's just copies, not separate files.

> [!IMPORTANT]
> **Q4 — Deadline**: Submission is due **today, 15 May 2026 23:59 AoE**. AoE = UTC-12, so you have ~16 hours. The plan below is sequenced to produce a submittable PDF as fast as possible. Should I prioritize speed (skip secondary metrics D_chroma / D_tempo, write paper skeleton now) or completeness (all four metrics + full stats)?  Answer: prioritize robustness and completeness of the paper. If secondary metrics are important for completeness, then include them. otherwise skip them.

---

## Proposed Pipeline

---

### Step 0 — Data Audit & Manifest Construction

#### [NEW] `src/build_manifest.py`

Walks `audio/` to verify all 1,760 files exist and constructs `data/manifest.csv`.

- Reads `prompts.json` for `prompt_id`, `prompt_text`, `axis`, `c2_expansions`
- Encodes condition from directory name (e.g. `C1_t1.2_c1.0` → `temp=1.2, cfg=1.0`)
- Assigns deterministic `seed = hash((prompt_id, condition, sample_id)) % 2**31`
- Handles the C0/C1_t1.0_c1.5 alias correctly (two rows, same `audio_path`)
- Outputs `data/manifest.csv` with all columns from `context.md §5.1`

**Verification:** Row count = 40 × 11 × 4 = 1,760. Zero `failed=True` rows if all files exist.

---

### Step 1 — CLAP Embedding Extraction

#### [NEW] `src/embed.py`

Loads `laion/clap-htsat-unfused` and extracts:
- **Audio embeddings**: one 512-d vector per WAV → saved as `embeddings/<condition>/<prompt_id>/<sample_id>.npz`
- **Text embeddings**: one 512-d vector per unique `prompt_text` and per `expanded_prompt_text` (C2) → saved as `embeddings/text/<prompt_id>.npz` and `embeddings/text_c2/<prompt_id>_<sample_id>.npz`
- Updates `manifest.csv` with `embedding_path` column

**CLI:** `python src/embed.py --manifest data/manifest.csv`

**Performance note:** 1,760 audio embeddings on CPU takes ~30–90 min. On T4 GPU ~5 min. For local run, can be batched; key outputs (text embeddings, a small sample) can be verified first.

---

### Step 2 — Metric Computation

#### [NEW] `src/metrics.py`

For each `(prompt_id, condition)` group of 4 samples, computes:

| Metric | Formula |
|---|---|
| `D_CLAP` | mean of 6 pairwise cosine similarities among the 4 audio CLAP embeddings |
| `Q_CLAP` | mean cosine(text_embed, audio_embed) over 4 samples — for C2 uses expanded prompt text |
| `D_chroma` | mean of 6 pairwise cosines of chroma CQT features (`librosa`) |
| `D_tempo` | std of BPM estimates over 4 samples (`librosa.beat.beat_track`) |

Outputs:
- `data/metrics_long.csv` — 440 rows (40 × 11)
- `data/metrics_summary.csv` — 11 rows (one per condition, with mean ± 95% CI)

**CLI:** `python src/metrics.py --manifest data/manifest.csv`

---

### Step 3 — H1 Statistical Tests

#### [NEW] `src/stats.py`

Implements all pre-registered tests for H1 and H2 (see §7.3 of context).

**H1 sub-tests** (operate on `metrics_long.csv`):

| Test | Method | Pass criterion |
|---|---|---|
| C0 (H1.C0) | 95% bootstrap CI on `D_CLAP` for C0 rows (40 values) | lower bound ≥ 0.85 |
| H1.C1a | Spearman ρ(temp, D_CLAP) across 360 C1 rows | ρ < 0, p < 0.05 |
| H1.C1b | Spearman ρ(cfg, D_CLAP) across 360 C1 rows | ρ > 0, p < 0.05 |
| H1.C1c | Spearman ρ(D_CLAP, Q_CLAP) across 360 C1 rows | ρ > 0, p < 0.05 |

**H2 sub-tests:**

| Layer | Method |
|---|---|
| Layer 1 (visual) | Pareto frontier of C0+C1 in (D_CLAP, Q_CLAP) space; check if C2 mean is strictly above-left |
| Layer 2 (paired) | Match C2 to closest-Q_CLAP C1 cell per prompt; Wilcoxon signed-rank on D_CLAP (40 pairs) |
| Layer 3 (bootstrap) | 10,000 resamples of 40 prompts; fraction where C2 strictly dominates C0+C1 frontier |

**Outputs:** `data/h1_results.json`, `data/h2_results.json`

**CLI:** `python src/stats.py --metrics data/metrics_long.csv --summary data/metrics_summary.csv`

---

### Step 4 — Figures

#### [NEW] `src/plot.py`

**Figure 1 — Pareto Plot** (the key visual, ~half a column):
- X-axis: `D_CLAP` (lower = more diverse), Y-axis: `Q_CLAP` (higher = better quality)
- Points: one per condition, colored by condition type (C0=gray, C1=blue gradient, C2=orange)
- Error bars: 95% bootstrap CI from `metrics_summary.csv`
- Pareto frontier of C0+C1 drawn as a step line
- C2 point labeled; dominance arrow if H2 confirmed

**Figure 2 — H1 Heatmap** (optional, fits in half a column):
- 3×3 grid: temp × cfg, cell color = mean D_CLAP across C1 conditions

**Outputs:** `figs/pareto_plot.pdf`, `figs/h1_heatmap.pdf`

---

### Step 5 — LaTeX Tables

#### [NEW] `src/make_tables.py`

Generates `tables/metrics_summary_table.tex` — the 11-row publication table of mean ± CI for all four metrics, formatted with `booktabs` for direct inclusion in the paper.

---

### Step 6 — Paper (CAISC LaTeX Template)

#### [NEW] `paper/paper.tex`

Follows the `caisc_2026.tex` template exactly. Structure:

| Section | Content |
|---|---|
| **Abstract** | 1 paragraph: problem, method (11 conditions, CLAP metrics), result (H1/H2 verdict), contribution |
| **1. Introduction** | Motivation, gap (no Pareto char. exists), contributions, paper org |
| **2. Related Work** | Text-to-music models (MusicGen, HeartMuLa), diversity metrics, CFG/sampling, prompt engineering |
| **3. Method** | HeartMuLa model, C0/C1/C2 conditions, metrics (D_CLAP, Q_CLAP, D_chroma, D_tempo), experimental design |
| **4. Results** | H1 results (4 sub-tests, heatmap), H2 results (3 layers, Pareto plot), summary table |
| **5. Discussion** | Interpretation, practical implications, outcome framing (per §3 outcome table) |
| **Limitations** | Written by human author |
| **References** | HeartMuLa, CLAP, MusicGen, CFG papers |
| **Appendix** | C2 meta-prompt verbatim, full metric tables, seed/reproducibility details |
| **AI Involvement Checklist** | Filled per CAISC requirements |
| **Reproducibility Checklist** | Filled per CAISC requirements |

#### [NEW] `paper/refs.bib`

BibTeX entries for: HeartMuLa paper (`2601.10547v2.pdf` is already in repo), LAION-CLAP, MusicGen, librosa, CFG (Ho et al. 2022), and the dataset DOI.

#### [NEW] `paper/ai_involvement.md`

CAISC-required AI disclosure log.

---

## Execution Order & Time Estimates

> [!WARNING]
> **Today's deadline is 23:59 AoE.** The critical path is: embed → metrics → stats → paper. Figures and tables are parallel tasks.

```
Step 0: build_manifest.py         ~5 min
Step 1: embed.py                  ~30–90 min (CPU) / ~5 min (GPU)  ← BOTTLENECK
Step 2: metrics.py                ~10 min
Step 3: stats.py                  ~5 min (including bootstrap)
Step 4: plot.py                   ~5 min
Step 5: make_tables.py            ~2 min
Step 6: paper.tex (writing)       ~60–90 min
         pdflatex compile          ~5 min
```

**Suggested parallelism:** Start paper skeleton writing during embedding extraction.

---

## Verification Plan

### Automated Checks
- `build_manifest.py` asserts row count = 1,760 and zero missing files
- `metrics.py` asserts 440 rows in `metrics_long.csv`, 11 rows in `metrics_summary.csv`
- `stats.py` writes structured JSON with explicit `passed: true/false` per sub-test
- Every number in `paper.tex` is pulled from CSV/JSON (no inline hardcoding)

### Manual Checks
- Inspect Pareto plot visually to confirm C2 position relative to C0+C1 frontier
- Verify bootstrap CI widths are plausible (should be narrow given 40 prompts)
- Read abstract to confirm outcome framing matches actual test results (per §3 outcome table)
- Compile PDF and verify page count ≤ 8 (content) + unlimited (references/checklists)

### Pre-Submission
- `pdffonts paper.pdf` — confirm Type 1 / TrueType only, no Type 3
- Checklist completeness — both CAISC checklists filled, no `\answerTODO{}` remaining
- OpenReview upload: title, abstract, PDF, supplementary ZIP
