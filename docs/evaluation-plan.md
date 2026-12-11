# Evaluation Plan

Every number in this file is a **TARGET**. Measured results replace these only
in the README results table after Week 3, and the doc then reports measured
values with the target alongside.

## 1. The three arms

| Arm | Model | Weights | Evidence access | Prompt |
|---|---|---|---|---|
| A. Base | Llama-3.1-8B-Instruct | untuned | full contract, truncated | 3-shot |
| B. RAG | Llama-3.1-8B-Instruct | untuned | top-6 retrieved chunks | 3-shot + context |
| C. Fine-tuned | Llama-3.1-8B + QLoRA | adapted | full contract, truncated | 0-shot (trained format) |

A and C share truncation; B shares the base model. Confounds are reported, not
hidden: B sees less of each contract (retrieval window), A/C see truncated
documents; the truncated-vs-full split is reported per arm.

## 2. Domain metrics (CUAD test split, 55 contracts)

- **Per-class F1** across all 34 categories (P/R/F1/support), plus macro and
  micro. Scoring = span+label match with IoU >= 0.5 on char intervals
  (`eval_domain/span_metrics.py`, pure Python, unit-tested).
- **Span+label exact match rate** (stricter: normalized boundary equality).
  TARGET >= 0.30 for C.
- **Abstention precision/recall**: correct `No Response` on categories with no
  gold span. TARGET: precision >= 0.85 for C; A is expected to over-flag.
- **Hallucination rate**: snippets not found in the source document. TARGET < 2%.
- **Macro-F1 targets**: C >= 0.40, B >= 0.30 (stretch), A >= 0.25. High-risk
  class subset F1: C >= 0.50.
- **Transfer**: ContractNLI (600 contracts, unseen source) document-level
  accuracy for A vs C. TARGET: C >= A (no negative transfer).

## 3. Forgetting metrics

Frozen before/after the SFT run on the identical base model:

- **LegalBench subset** (12 tasks, chosen to exclude CUAD-overlapping tasks;
  list pinned in `eval_general/legalbench_tasks.py`): target mean accuracy
  delta <= **3 percentage points**, no single task < -8pp.
- **IFEval** (instruction-following, lm-eval-harness): delta <= **2pp**.
- **LEDGAR retention probe** (50 held-out provisions, provision-type accuracy):
  reported as in-domain *positive* transfer signal, no threshold.
- Method: same harness, same seeds, greedy decoding; `forgetting/report.py`
  emits the delta table; both runs logged with git SHA + dataset hashes.

## 4. Cost analysis

Per 1,000 documents (34-category pass, measured tokens in/out and wall-clock):

- **Tokens/doc**: TARGET <= 8k (1-pass multi-category stretch <= 1k).
- **Self-hosted FT (demo hardware)**: t3.micro CPU int4 on the 3.8B fallback:
  latency-limited demo; report real p50/p95, cost = $0 within free tier,
  upgrade price cited from public on-demand rates (no fabricated numbers).
- **Hosted API baseline**: same task priced at the provider's current
  per-1M-token rates at run time; the comparison table records the rate source
  and date rather than hardcoded dollars.
- **Training cost**: 0 dollars, N GPU-hours on Kaggle quota (recorded).

## 5. Error analysis protocol

150 sampled outputs (50 FP / 50 FN / 50 TP) adjudicated against a written
rubric; expected failure modes enumerated in README (boundary drift, adjacent
IP-category confusion, missed abstention, truncation loss, hallucinated spans).
Each case tagged; tag frequencies go in `docs/error-analysis.md`.

## 6. Reproducibility rules

- Everything eval-related is CPU-runnable in CI with fixture data; no CI job
  ever loads a checkpoint.
- `models/` and `data/` are gitignored; result JSONs under `results/` are
  committed with run metadata (config, seed, dataset hash, git SHA).
- Statistical honesty: 55 test contracts is small; report bootstrap CIs over
  documents for headline F1 numbers (target: 1000 resamples).
