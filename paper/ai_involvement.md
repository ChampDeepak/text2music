# AI Involvement Log — CAISc 2026 Submission

**Paper:** Reducing Inter-Sample Similarity in Text-to-Music Generation: A Pareto Characterization of Decoding Knobs vs. LLM-Mediated Prompt Expansion

**Human author:** Deepak Panchal (kartavya.panchal@scalerailabs.com)  
**AI system:** Claude Code (claude-sonnet-4-6), Anthropic  

---

## Task-by-task log

| Task | Human | AI | Review/Approval |
|---|---|---|---|
| Problem formulation | Deepak identified the inter-sample similarity gap | — | Human |
| Hypothesis formulation | Deepak proposed H1, H2 structure | Claude helped formalize sub-tests and Pareto framing | Human approved all criteria before data generation |
| Prompt set (40 prompts) | Deepak wrote all 40 prompts | — | Human |
| C2 meta-prompt | Deepak wrote the meta-prompt template | — | Human |
| C2 expansion (40 API calls) | — | Claude API (frontier LLM) generated 4 expansions per prompt | Human reviewed random sample of expansions |
| Audio generation (Kaggle) | Deepak ran generation notebook | — | Human |
| `src/build_manifest.py` | — | Claude Code | Human verified row count and column names |
| `src/embed.py` | — | Claude Code | Human reviewed before running |
| `src/metrics.py` | — | Claude Code | Human reviewed before running |
| `src/stats.py` | — | Claude Code | Human reviewed test implementation against pre-registered criteria |
| `src/plot.py` | — | Claude Code | Human inspected figures |
| `src/make_tables.py` | — | Claude Code | Human reviewed LaTeX output |
| `src/gen_numbers.py` | — | Claude Code | Human verified macro values against JSON |
| `paper/paper.tex` (all except Limitations) | — | Claude Code | Human reviewed full paper draft |
| `paper/paper.tex` (Limitations section) | Deepak | — | Human |
| `paper/refs.bib` | — | Claude Code | Human verified all citations |

---

## Declaration

The primary intellectual contributions — the research question, the hypothesis structure, the prompt design, and the interpretation of results — were made by the human author. Claude Code (claude-sonnet-4-6) served as an AI collaborator responsible for all pipeline implementation and paper drafting, with all outputs reviewed and approved by the human author before use.

This disclosure will be included verbatim in the paper's AI Involvement Checklist section.
