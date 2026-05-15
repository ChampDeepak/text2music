# context.md — Static Project Context

> **Read this file first, every time, before executing any task in `roadmapDetailed.md`.**
> It tells you (the AI agent) what the project is, what the data looks like, and what hygiene rules apply to every task. The roadmap tells you *what to do this turn*. Context tells you *what's true across all turns*.

---

## 1. Paper Identity

- **Working title:** *Reducing Inter-Sample Similarity in Text-to-Music Generation: A Pareto Characterization of Decoding Knobs vs. LLM-Mediated Prompt Expansion*
- **Target venue:** CAISC 2026 (Conference For AI Scientists)
- **Submission deadline:** May 15, 2026, 23:59 AoE
- **Submission portal:** OpenReview — https://openreview.net/group?id=CAISc/2026
- **Track:** Verifiable Problems (we publish code + seeds + audio + numeric metrics)
- **Status:** archival
- **Stance:** inference-time only, black-box use of all models, no training, reproducible on free Colab T4.

---

## 2. The Problem (one paragraph)

Open text-to-music models (HeartMuLa) produce audibly similar outputs when sampled multiple times from the same prompt. There is no published Pareto characterization of the diversity–quality trade-off in music generation, and practitioners tune sampling knobs (temperature, classifier-free guidance, top-k) blindly. We (a) measure where HeartMuLa sits on this Pareto frontier and (b) test whether a simple training-free intervention — using an LLM to expand one prompt into N stylistically-divergent sub-prompts — pushes the frontier outward.

---

## 3. Hypotheses (frozen — do not modify without explicit user approval)

### H1 — Characterization

Under default settings, HeartMuLa's inter-sample CLAP-embedding cosine similarity for fixed prompts is **high (≥ 0.85)**, and reducing classifier-free-guidance (CFG) and increasing sampling temperature **monotonically reduces** this similarity at a measurable cost to text-audio CLAP alignment ("quality").

**H1 is confirmed iff all four hold:**
1. C0 mean D_CLAP has a 95% bootstrap CI whose lower bound ≥ 0.85.
2. Spearman ρ(temp, D_CLAP) < 0 with p < 0.05 across the 360 C1 rows.
3. Spearman ρ(cfg, D_CLAP) > 0 with p < 0.05 across the 360 C1 rows.
4. Spearman ρ(D_CLAP, Q_CLAP) > 0 with p < 0.05 across the 360 C1 rows (trade-off exists).

### H2 — Intervention (the headline contribution)

LLM-mediated prompt expansion (C2) **strictly dominates** decoding-parameter tuning (C1) on the diversity–quality Pareto frontier — i.e., at any given Q_CLAP, C2 achieves lower D_CLAP than the best C1 cell.

**H2 is confirmed iff all three hold:**
1. **Layer 1 (visual):** C2's mean point lies strictly above-and-to-the-left of the C0+C1 Pareto frontier in (D_CLAP, Q_CLAP) space (lower D_CLAP, higher Q_CLAP).
2. **Layer 2 (paired test):** Wilcoxon signed-rank test of D_CLAP between C2 and the closest-quality-matched C1 cell across 40 prompts gives p < 0.05 in the C2-better direction.
3. **Layer 3 (bootstrap):** ≥ 95% of 10,000 bootstrap resamples of the 40 prompts show C2 strictly dominating the C0+C1 frontier.

### Outcome handling (pre-committed — publish whichever you observe)

| Outcome | Framing |
|---|---|
| H2 confirmed | Lead with it in the abstract. |
| C2 matches C1 (no dominance) | "Two roads to the same frontier; prompt expansion is preferable for interpretability and composability." |
| C2 worse than C1 | Negative result: "prompt expansion underperforms decoding tuning — cautionary finding for LLM-orchestration trend." |
| All conditions look similar | Measurement paper: "CLAP-based diversity metrics are insensitive to HeartMuLa perturbations within explored range." |

---

## 4. Method At-a-Glance

- **Model:** HeartMuLa-oss-3B (3B params) via `heartlib` on Colab T4. ~10s clips.
- **Prompts:** 40 prompts spanning 4 axes (10 each): genre-only, genre+mood, genre+instrumentation, free-form descriptive.
- **Samples per (prompt, condition):** N = 4.
- **Conditions:**
  - **C0** — HeartMuLa paper defaults (temp=1.0, top_k=50, cfg=1.5). 40 prompts × 4 = 160 clips.
  - **C1** — decoding sweep over (temp ∈ {1.0, 1.2, 1.5}) × (cfg ∈ {1.5, 1.0, 0.5}). 9 cells. 40 × 9 × 4 = 1,440 clips.
  - **C2** — LLM prompt expansion. Each prompt → 4 stylistically-divergent rewrites (one Claude API call per prompt). Each rewrite generates one sample using C0 decoding params. 40 × 4 = 160 clips.
  - **C3 (stretch)** — C2 expansion + best (temp, cfg) cell from C1. 40 × 4 = 160 clips.
- **Total audio:** ~1,760 clips (or 1,920 with C3). ~4 hrs GPU time.
- **Note on C0/C1 overlap:** the (temp=1.0, cfg=1.5) cell of C1 has the same parameters as C0. Decision: keep them as separate condition labels in the data but reuse the audio (record the same audio paths under both `condition=C0` and `condition=C1_t1.0_c1.5`). Save the 160 clips once. Document this in the manifest.

### Metrics (recap)

| Symbol | What it measures | Direction |
|---|---|---|
| `D_CLAP` | mean pairwise cosine of CLAP audio embeddings across the 4 samples per prompt | lower = more diverse |
| `D_chroma` | mean pairwise cosine of chroma features (`librosa.feature.chroma_cqt`) | lower = more diverse |
| `D_tempo` | std of estimated BPM across the 4 samples (`librosa.beat.beat_track`) | higher = more diverse |
| `Q_CLAP` | mean CLAP text-audio cosine between prompt and each generated clip | higher = better |


---

## 5. Data Model (canonical — every task respects this)

The pipeline produces three layered artifacts. Each task either consumes or produces one of these.

### 5.1 Manifest (`manifest.csv`) — one row per audio clip

| column | type | example |
|---|---|---|
| `prompt_id` | str | `p07` |
| `prompt_text` | str | `"melancholic synthwave"` |
| `condition` | str | `C0`, `C1_t1.2_c1.0`, `C2`, `C3` |
| `temp` | float | `1.0` |
| `cfg` | float | `1.5` |
| `top_k` | int | `50` |
| `top_p` | float (nullable) | `null` |
| `expanded_prompt_text` | str (nullable) | the C2 rewrite, else null |
| `sample_id` | int | `0`, `1`, `2`, `3` |
| `seed` | int | `1234567` |
| `audio_path` | str | `audio/C0/p07/0.wav` |
| `embedding_path` | str | `embeddings/C0/p07/0.npz` |
| `duration_s` | float | `10.0` |
| `model_version` | str | `benjiaiplayground/HeartMuLa-oss-3B-bf16@<commit>` |
| `clap_version` | str | `laion/clap-htsat-unfused@<commit>` |

This is the source of truth. Every clip lives here. **Never delete a row; mark `failed=True` if a clip is bad.**

### 5.2 Per-prompt-per-condition metrics (`metrics_long.csv`) — one row per (prompt, condition)

For C0+C1+C2(+C3), exactly:

| column | example |
|---|---|
| `prompt_id` | `p07` |
| `condition` | `C1_t1.2_c1.0` |
| `temp` | `1.2` |
| `cfg` | `1.0` |
| `D_CLAP` | `0.842` |
| `D_chroma` | `0.71` |
| `D_tempo` | `4.3` |
| `Q_CLAP` | `0.32` |

40 prompts × 11 conditions (C0 + 9 C1 + C2) = **440 rows**. The 6 internal pairwise comparisons inside D_CLAP/D_chroma have already been averaged away — they do **not** persist as rows.

This is the table the bootstrap operates on.

### 5.3 Per-condition summary (`metrics_summary.csv`) — one row per condition

| column | example |
|---|---|
| `condition` | `C2` |
| `D_CLAP_mean` | `0.762` |
| `D_CLAP_ci_low` | `0.741` |
| `D_CLAP_ci_high` | `0.783` |
| ... (same for D_chroma, D_tempo, Q_CLAP) |

11 rows × 5 metrics × 3 columns (mean, ci_low, ci_high) = the publication table.

---

## 6. Directory Structure (canonical)

```
CAISC/
├── caisc.md                      # conference info (read-only)
├── roadmap.md                    # original high-level roadmap (read-only, kept for reference)
├── roadmapDetailed.md            # task-by-task plan (the agent's instruction set)
├── context.md                    # this file — read first, every task
├── prompts.json                  # 40 prompts, frozen on Day 3
├── meta_prompt.txt               # frozen Claude meta-prompt for C2 expansion
├── requirements.txt              # pinned package versions
├── README.md                     # public-facing repo readme (built late)
├── notebooks/
│   └── reproduce.ipynb           # end-to-end Colab notebook
├── src/
│   ├── generate.py               # audio generation
│   ├── embed.py                  # CLAP embedding
│   ├── metrics.py                # D_*, Q_* computation
│   ├── stats.py                  # H1 + H2 statistical tests
│   └── plot.py                   # Pareto figure + qualitative panels
├── audio/                        # generated wavs, organized by condition/prompt_id
├── embeddings/                   # CLAP audio + text embeddings (npz)
├── data/
│   ├── manifest.csv              # source of truth (one row per clip)
│   ├── metrics_long.csv          # 440 rows
│   ├── metrics_summary.csv       # 11 rows
│   ├── h1_results.json           # H1 test outputs (4 sub-tests)
│   ├── h2_results.json           # H2 test outputs (3 layers)
│   ├── human_eval_form.csv       # blank rating template
│   └── human_eval_ratings.csv    # filled, anonymized
├── figs/                         # Pareto plot, qualitative panels
├── tables/                       # LaTeX-ready tables
└── paper/
    ├── paper.tex
    ├── refs.bib
    └── ai_involvement.md         # CAISC-required disclosure
```

---

## 7. Universal Hygiene Rules (apply to every task — never skip)

These rules are non-negotiable. They exist because the paper's value depends on reproducibility, and any deviation forces a redo.

### 7.1 Reproducibility

1. **Pin every version.** `requirements.txt` lists exact versions of `torch`, `audiocraft`, `transformers`, `laion-clap`, `librosa`, `numpy`, `scipy`, `pandas`. No `>=`, no `~=`. After install, run `pip freeze > requirements.lock.txt` and commit both.
2. **Lock seeds at every level.** Each clip has a deterministic seed = `hash((prompt_id, condition, sample_id))` mod 2³¹. Store the seed in the manifest. Setting only `torch.manual_seed` is insufficient — also set `random`, `numpy.random`, and `torch.cuda.manual_seed_all`. For audiocraft, pass the generator explicitly.
3. **Manifest is append-only.** Never overwrite a row. If a regeneration is needed, add a new row with `regenerated_from=<old_id>` rather than mutating.
4. **Every numeric claim in the paper traces to `metrics_long.csv` or `metrics_summary.csv`.** No standalone numbers. The verification step in Task 18 enforces this.
5. **No silent retries.** If a generation fails, log it in the manifest with `failed=True` and a `failure_reason`. Don't quietly resample.

### 7.2 Code

1. **`src/` is the only place that holds runnable logic.** Notebooks call into `src/`; they don't redefine functions.
2. **One responsibility per script.** `generate.py` only generates; `metrics.py` only computes metrics; `stats.py` only runs hypothesis tests. No mixing.
3. **All scripts read from and write to canonical paths** (see §6). No ad-hoc directories.
4. **All scripts accept a `--manifest` argument** and update it. Never write artifacts without a corresponding manifest update.

### 7.3 Statistics

1. **Always report mean ± 95% bootstrap CI.** B = 10,000 resamples, percentile method. Implement once in `src/stats.py::bootstrap_ci`; reuse everywhere.
2. **Pre-registered tests only.** H1 has 4 tests, H2 has 3 layers. No additional tests added post-hoc unless explicitly disclosed as "exploratory" in the paper.
3. **No p-hacking.** If a test fails, the §3 outcome table tells you how to frame it. Do not search for an alternative metric or subset that "works."

### 7.4 Honesty

1. **The user (human author) writes the limitations section.** The agent never writes limitations.
2. **The agent never invents numbers.** If a number is unavailable (e.g., "we ran 10,000 bootstraps"), the agent runs the computation, never estimates.
3. **Negative results are first-class.** If H1 or H2 disconfirms, write the paper as a negative-result paper without softening.

---

## 8. CAISC-Specific Hygiene Rules

CAISC explicitly values AI-augmented empirical work *and* explicitly polices reproducibility. Follow these:

1. **AI Involvement checklist (required):** Maintain `paper/ai_involvement.md` from Day 1. Every task that uses Claude/Claude Code logs (a) what was done by the AI, (b) what was done by the human, (c) what was reviewed and approved by the human. Final paper includes this verbatim.
2. **Reproducibility checklist (required):** §9 of the original `roadmap.md` enumerates the items. Maintain `paper/reproducibility.md` and tick items as completed.
3. **Verifiable artifact (required for our track):** the GitHub repo + `notebooks/reproduce.ipynb` + the public audio dataset (HuggingFace or Zenodo) constitute the verifiable artifact. The notebook must regenerate every figure and table from scratch given GPU access.
4. **OpenReview submission:** title, abstract, PDF, supplementary zip. PDF uses the official CAISC LaTeX template (linked from the Call for Papers). Submit by 23:59 AoE on May 15, 2026.
5. **Public release:** repo public on day of submission. Audio dataset on Zenodo or HuggingFace Datasets with a stable DOI. Cite the DOI in the paper.
6. **AI authorship disclosure:** CAISC accepts AI-as-primary-author. Our paper has human primary authors with AI as collaborator — state this explicitly.
7. **Meta-prompt verbatim:** the C2 expansion meta-prompt is published verbatim in the appendix and as `meta_prompt.txt` in the repo.

---

## 9. How to Use This File

When the user says *"do task N of roadmapDetailed.md"*:

1. **Read this entire file first** (you're doing that now).
2. **Open `roadmapDetailed.md` and locate Task N.** Each task is self-contained: it lists Goal, Inputs, Steps, Outputs, and Done-when criteria.
3. **Verify Inputs exist** before starting. If a prerequisite task hasn't been completed, surface that to the user before proceeding.
4. **Execute the Steps in order.** Apply the universal hygiene rules in §7 throughout.
5. **At the end, confirm the Done-when criteria are met** and report what artifacts were produced.

Tasks are numbered in dependency order. You can run independent tasks in parallel (e.g., Task 6 and Task 7 if both have their inputs ready), but do not skip ahead.
