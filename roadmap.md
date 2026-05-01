# Roadmap — Reducing Inter-Sample Similarity in Text-to-Music Generation

**Target venue:** CAISC 2026 (deadline May 15, 2026 — ~15 days)
**Time budget:** 2 people × 1–2 hrs/day × 15 days ≈ 45–60 person-hours
**Stance:** Inference-time, black-box, no model training. Reproducible on free Colab.

---

## 1. Problem Statement

Open text-to-music models (MusicGen, Stable Audio Open) produce audibly similar outputs when sampled multiple times from the same prompt. Users perceive this as "low creativity." We do not know which knobs (sampling parameters, classifier-free guidance scale, prompt expansion strategy) most efficiently trade quality for diversity, and there is no clean Pareto characterization of that trade-off for music generation.

We will (a) measure where MusicGen sits on the diversity–quality Pareto frontier under standard settings, and (b) propose a simple, training-free intervention that pushes that frontier outward.

---

## 2. Hypothesis

> **H1 (characterization):** Under default settings, MusicGen's inter-sample CLAP-embedding cosine similarity for fixed prompts is high (≥ 0.85 on average), and reducing classifier-free-guidance (CFG) scale and increasing sampling temperature monotonically reduces this similarity at a measurable cost to text-audio CLAP alignment ("quality").
>
> **H2 (intervention):** Using an LLM (Claude) to expand a single user prompt into N semantically-faithful but stylistically-divergent sub-prompts — each conditioning one sample — reduces inter-sample CLAP similarity *more* than naive temperature/CFG tuning at the same quality level. That is, LLM-based prompt expansion strictly dominates sampling-parameter tuning on the diversity–quality Pareto frontier.

The contribution is the first quantified Pareto curve for MusicGen diversity–quality, plus evidence that prompt-level intervention beats decoding-level intervention.

---

## 3. Reading List (budget: ~3 hours total, prioritized)

Read these in order. Stop at the **STOP** lines if you're short on time — everything past them is nice-to-have.

### 3a. Concepts you actually need (~15 min, no NN internals required)

You are using every model as a black box. You do not need to know what a neural network is, what backprop is, or what attention is. You need fluency in five concepts. Skim Wikipedia / a blog post for any that are unfamiliar:

- **Autoregressive generation** — model predicts next token, samples one, appends, repeats. That's the whole loop.
- **Temperature** — scales logits before sampling. Higher = flatter distribution = more random = more diverse but lower quality.
- **Top-k / top-p (nucleus) sampling** — restrict sampling to the top-k or top-p% most likely tokens. Lower values = more deterministic.
- **Embedding** — a vector representation of audio or text. You compare two embeddings with cosine similarity. That's all CLAP gives you.
- **Classifier-Free Guidance (CFG)** — explained properly in §3b below; for now, intuition: knob that trades prompt-adherence for diversity.

That's the entire conceptual prerequisite. Move on.

### 3b. Core technical (must read) — ~60 min
- **MusicGen paper** — Copet et al., "Simple and Controllable Music Generation": https://arxiv.org/abs/2306.05284. Read sections 1, 2, 3 (architecture), and the *generation* details. Note: MusicGen is autoregressive on EnCodec tokens with classifier-free guidance.
- **MusicGen model card / repo** — https://huggingface.co/facebook/musicgen-medium and https://github.com/facebookresearch/audiocraft. Skim the inference API; confirm that `temperature`, `top_k`, `top_p`, `cfg_coef` are exposed.
- **Classifier-Free Guidance** — Ho & Salimans, https://arxiv.org/abs/2207.12598. Read the abstract + section explaining what CFG does. You only need the intuition: higher CFG = stronger prompt adherence = lower diversity.

### 3c. Evaluation — ~30 min
- **LAION-CLAP** — https://arxiv.org/abs/2211.06687 and https://github.com/LAION-AI/CLAP. CLAP gives you (i) audio embeddings (for diversity) and (ii) text-audio similarity (for quality). This is your measurement instrument; you must understand what it does and its known limitations.

### 3d. Diversity & sampling (skim) — ~30 min
- **Mode collapse in generative models** — search "mode collapse generative models" on arXiv; read any one short overview.
- **Min-p sampling** — search arXiv for "Min P Sampling" (Nguyen et al., 2024). It's a recent, simple alternative to top-p that's cheap to add as a baseline.
- **Diverse beam search** (Vijayakumar et al.) — abstract only. Useful framing for "explicit diversity at decode time."

**STOP**. Beyond this is rabbit-hole territory.

### 3e. CAISC-specific
- Re-read `caisc.md` and the CAISC Call for Papers. Note the **Verifiable Problems track** — your paper fits there if you publish code + seeds + audio samples + numeric metrics.

---

## 4. Approach / Methodology

### 4.1 Model

- **Primary:** MusicGen-medium (1.5B params) via the `transformers` or `audiocraft` library on free Colab T4. Generates ~10s clips fast enough for hundreds of samples in a few hours.
- **Skip** MusicGen-large (slow on free GPU) and Stable Audio Open (different architecture — comparison is a stretch goal, not a primary result, easy to do for others once done for the one model).

### 4.2 Prompt Set

Build **40 prompts** spanning 4 axes (10 each):
1. Genre-only ("lo-fi hip hop beat")
2. Genre + mood ("melancholic synthwave")
3. Genre + instrumentation ("acoustic folk with banjo and harmonica")
4. Free-form descriptive ("a song that feels like watching rain through a train window")

Why 40, not 100: 40 × 4 samples × 3 conditions × ~30s/sample ≈ 4 hours of GPU. Fits free Colab.

### 4.3 Conditions

For each prompt, generate **N = 4 samples** under each of:

| Condition | Description |
|---|---|
| **C0 — Baseline** | Default MusicGen settings (temp=1.0, top_k=250, cfg=3.0). |
| **C1 — Decoding sweep** | Grid over (temp ∈ {1.0, 1.2, 1.5}, cfg ∈ {3.0, 2.0, 1.0}). 9 cells. |
| **C2 — Prompt expansion (ours)** | One Claude API call per prompt asks for N=4 stylistically-divergent rewrites that preserve the user's intent (e.g., vary instrumentation, era, tempo, mood-subtype). Each rewrite generates one sample. Decoding params held at C0 baseline. |
| **C3 — Combined (stretch)** | C2 prompt expansion + best (temp, cfg) cell from C1. |

C1 sweep is what gives you the Pareto frontier. C2 is your proposed method. C3 tests if they compose.

### 4.4 Metrics

**Diversity (lower = more diverse):**
- `D_CLAP` = mean pairwise cosine similarity of LAION-CLAP audio embeddings, averaged across the 4 samples per prompt, then averaged over prompts.
- `D_chroma` = mean pairwise cosine of chroma features (captures harmonic diversity; `librosa.feature.chroma_cqt`).
- `D_tempo` = std of estimated BPM across the 4 samples (`librosa.beat.beat_track`).

**Quality (higher = better):**
- `Q_CLAP` = mean CLAP text-audio cosine similarity between prompt and generated audio.
- `Q_human` = small human eval (you, your friend, 2 others): rate "does this match the prompt?" on 1–5 Likert for a stratified subsample of 60 clips.

Report **mean ± 95% bootstrap CI** for everything. No statistical test, no claim.

### 4.5 Experimental Pipeline

```
prompts.json
   │
   ▼
[generate.py] ── per-prompt × per-condition → audio/{cond}/{prompt_id}/{sample_id}.wav
   │
   ▼
[embed.py] ── CLAP audio + text embeddings → embeddings/*.npz
   │
   ▼
[metrics.py] ── compute D_*, Q_* with bootstrap CIs → results.csv
   │
   ▼
[plot.py] ── Pareto scatter (D_CLAP vs Q_CLAP), table → figs/, tables/
```

Lock seeds at every step. Save prompt → audio → embedding mapping in a single manifest.

### 4.6 What Claude Code does vs. what you do

- **Claude Code:** writes generate/embed/metrics/plot scripts, bootstraps the Colab notebook, drafts the paper LaTeX, computes statistics, builds figures.
- **You:** lock the hypothesis (don't let it drift), curate the 40 prompts, do the human eval honestly, **read every numeric claim in the paper and verify it against the CSV**, write the limitations section in your own voice.

Disclose all of this in the AI Involvement checklist. CAISC actively wants this.

---

## 5. Innovation / Novelty

You are *not* claiming a new architecture, new loss, or SOTA result. The contribution is:

1. **First quantified diversity–quality Pareto curve for MusicGen** under standard inference knobs. Practitioners currently tune these blindly.
2. **A simple, training-free, LLM-mediated prompt-expansion method** (C2) that we hypothesize dominates decoding-level interventions on the Pareto frontier.
3. **A reproducible benchmark** — 40-prompt set, full code, seeds, audio, embeddings released. Future work can plug in new models/methods and measure improvement directly.

Why this is novel enough for a first-edition workshop venue:
- Most diversity work targets text or images; music-specific characterization is sparse.
- Prompt-expansion-as-diversity is conceptually simple but, as far as we know, not formally evaluated for music against decoding-parameter baselines.
- The CAISC venue explicitly values rigorous, AI-augmented empirical work over architectural novelty.

Why it is *not* over-claimed: you are not saying creativity = low CLAP similarity. You are saying low CLAP similarity is a *necessary* condition for perceived creative variety, and you measure that one thing well.

---

## 6. Expected Outcomes / Results

A successful submission contains all of:

1. **Pareto plot** — x-axis `D_CLAP` (diversity), y-axis `Q_CLAP` (quality). Each (temp, cfg) cell is a point. Your C2 method appears as a separate point (or points if you do C3) ideally above-and-to-the-right of the C1 frontier.
2. **Quantitative table** — rows = conditions, columns = `D_CLAP`, `D_chroma`, `D_tempo`, `Q_CLAP`, `Q_human`, all with 95% CIs.
3. **Qualitative panel** — 3 case studies showing one prompt × C0 vs. C2, with spectrograms and a link to audio. Reviewers (AI agents) cannot listen, but spectrograms + chroma plots make the difference visible.
4. **Limitations section** — explicitly state: CLAP is imperfect; small N; one model; one language; human eval is small and not blinded across conditions; "creativity" is broader than diversity.

### Result outcomes and how to handle each

| Outcome | What it means | What to do |
|---|---|---|
| **C2 dominates C1 on Pareto** | Hypothesis confirmed. | Lead with this in abstract. |
| **C2 matches C1 (no dominance)** | Prompt expansion is *equivalent* to decoding tuning, not better. | Still publishable — frame as "two roads to the same frontier; prompt expansion is preferable because it's interpretable and composable with future models." |
| **C2 worse than C1** | Decoding tuning wins. | Still a valid negative result: "prompt expansion underperforms simple temperature/CFG tuning — a cautionary finding for the LLM-orchestration trend." This is honest and CAISC-appropriate. |
| **All conditions look similar** | Likely measurement issue or insufficient prompt diversity. | Investigate before submitting; if unresolvable, submit as a *measurement* paper: "CLAP-based diversity metrics are insensitive to MusicGen perturbations within the explored range." |

**Plan to publish whichever of these you observe.** Pre-committing to publish the negative result protects you from p-hacking and makes the paper stronger.

---

## 7. Risks and Mitigations

| Risk | Probability | Mitigation |
|---|---|---|
| Free Colab GPU quota exhausted | Medium | Two Google accounts; reduce to N=3 samples per prompt if needed; cache aggressively. |
| CLAP doesn't discriminate (all numbers ~equal) | Medium | Add chroma + tempo metrics as backup (already in plan); add small human eval. |
| Scope creep into adding more models | High | **Hard rule:** MusicGen-medium only until paper draft v1 is done. Stable Audio is appendix-only, time permitting. |
| Hypothesis disconfirmed at day 12 | Medium | Outcome table in §6 already covers this — every result is publishable. |
| Claude API cost for prompt expansion | Low | 40 prompts × 1 expansion call ≈ trivial. Budget < $5. |
| Paper writing takes longer than 3 days | High | Start LaTeX scaffold on day 4, not day 11. Fill in placeholder numbers; replace as results land. |

---

## 8. Day-by-Day Micro-plan

| Day | Task | Output artifact |
|---|---|---|
| 1 | Reading §3b + §3c | Notes file |
| 2 | Reading §3a (skim) + §3d; finalize §2 hypothesis paragraph in writing | `hypothesis.md` (frozen) |
| 3 | Curate 40 prompts; set up Colab + MusicGen + CLAP install | `prompts.json`, working notebook |
| 4 | Write `generate.py`; smoke-test on 3 prompts × C0 | First audio out |
| 5 | Run full C0 + C1 generation (longest GPU day) | All baseline + sweep audio |
| 6 | Write `embed.py` + `metrics.py`; compute C0/C1 metrics | First Pareto plot draft |
| 7 | Design C2 prompt-expansion meta-prompt; iterate on 3 prompts manually | Frozen meta-prompt |
| 8 | Run full C2 generation + metrics | C2 numbers in CSV |
| 9 | (Optional) C3 combined run + metrics; otherwise buffer | C3 numbers or rest day |
| 10 | Human eval (60 clips, 4 raters) | Likert CSV |
| 11 | Paper draft v1 — intro, method, results, figures (Claude Code drafts) | `paper.tex` v1 |
| 12 | Verify every numeric claim against CSV; write limitations section yourselves | `paper.tex` v2 |
| 13 | Polish, related work, reproducibility checklist, AI involvement checklist | `paper.tex` v3 |
| 14 | Buffer — fix whatever broke; final read-through; package code repo | GitHub repo public |
| 15 | Submit on OpenReview | Submission confirmation |

**Day 3 is the load-bearing day.** If the hypothesis isn't frozen by end of day 2, the rest of the plan slips.

---

## 9. Reproducibility Checklist (CAISC requires this)

- [ ] Public GitHub repo with all code
- [ ] `requirements.txt` with pinned versions
- [ ] Colab notebook that reproduces from scratch
- [ ] All 40 prompts in `prompts.json`
- [ ] All seeds logged per generation
- [ ] All generated audio uploaded (HuggingFace Datasets or Zenodo)
- [ ] `results.csv` raw + aggregated
- [ ] Human eval form template + anonymized ratings
- [ ] Claude API meta-prompt for expansion published verbatim
- [ ] AI Involvement checklist completed honestly

---

## 10. What to Drop if You Fall Behind

In order of what to cut first:
1. C3 combined condition
2. Stable Audio comparison
3. Human eval expansion beyond 4 raters
4. Chroma/tempo metrics (keep CLAP)
5. Free-form prompt axis (keep 3 axes × 10)

Do **not** cut: the C0/C1 Pareto, the C2 method, limitations section, reproducibility artifacts.

---

## 11. First Concrete Action

Today (or tomorrow), do exactly this and nothing else:
1. Read MusicGen abstract + §3 (45 min).
2. Open Colab, run the 5-line MusicGen quickstart from the model card, generate one 10-second clip from any prompt.
3. Confirm you can call the LAION-CLAP model and get an embedding from a `.wav`.

If both work, the rest of the plan is mechanical. If either fails, that's your day-1 problem to solve before anything else.
