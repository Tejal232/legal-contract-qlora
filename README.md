# Legal Contract QLoRA: Clause Extraction and Risk Flagging (Portfolio Project 7)

> An 8B instruct LLM QLoRA-fine-tuned on CUAD to extract risky clauses from commercial contracts, benchmarked three ways against its untuned base model and a matched RAG baseline, with a formal catastrophic-forgetting audit and an inference-cost analysis - built end to end on $0 of compute.

## Problem statement, target user, business impact

Contract risk review eats 60-90 minutes of junior-associate time per contract, and missed clauses (unlimited grants, auto-renewing evergreen terms, change-of-control consent traps) become direct financial liability. Target user: **licensed attorneys and in-house counsel at small/mid firms** needing a review-assistance triage tool with verbatim span citations, not a legal-advice product. Business impact: 20-40x faster first-pass review, consistent coverage of all 34 CUAD risk categories, and a documented cost comparison (fine-tuned self-hosted model vs. per-token API spend) - the tradeoff analysis L4 work is judged on.

## Why this is L4-level

- **Three-way controlled comparison** (fine-tuned vs. untuned base vs. RAG) on identical test data, prompts, and span-scoring code - isolates *what fine-tuning buys* instead of demoing a model in a vacuum.
- **Catastrophic-forgetting analysis** on held-out general and legal benchmarks, quantified as pre/post deltas, not hand-waving.
- **Hard $0 compute engineering**: QLoRA fit inside 2x16GB T4 ceilings with stated parameter counts, quantization, sequence length, and batch strategy - a real constraints-driven design exercise.
- Honest error analysis, deployment cost model, and an unauthorized-practice-of-law (UPL) product boundary. Juniors ship a notebook; L4s ship a measurement system with guardrails.

## Datasets

All verified, all public, all free:

| Dataset | Use | Size | Canonical URL |
|---|---|---|---|
| **CUAD v1** (NeurIPS 2021, Hendrycks et al., arXiv:2103.06268) | Primary: clause extraction + risk flagging, 34 categories rated High/Medium/Low risk | 510 contracts, 13,000+ expert annotations | https://github.com/The-Atticus-Project/cuad , https://huggingface.co/datasets/theatticusproject/cuad-qa , https://www.atticusprojectai.org/cuad/ |
| **LEDGAR** (LREC 2020) | Auxiliary provision classification, RAG corpus augmentation | ~80k provisions from SEC filings | https://huggingface.co/datasets/coastalcph/lex_glue (subset: ledgar) |
| **ContractNLI** (Koreeda & Manning, EMNLP 2021) | Held-out risk-flagging transfer eval | 600 contracts | https://stanfordnlp.github.io/contract-nli/ |
| **LegalBench** (NeurIPS 2023) | Held-out *legal generality* slice for the forgetting audit | 162 tasks | https://huggingface.co/datasets/nguha/legalbench , https://github.com/HazyResearch/legalbench |

CUAD is distributed under The Atticus Project's dataset terms; the repo README records license review before any commercial framing. Splitting is **by contract ID** (400/55/55 train/val/test) so no contract straddles splits.

## Labeling plan

No new annotation is required or affordable: CUAD is expert-labeled (attorneys from the Atticus Project), LEDGAR labels derive from SEC filing taxonomies. The labeling budget goes to **QA and output adjudication**: (1) map CUAD's 34 categories to High/Medium/Low tiers using the dataset's own ratings, reconciled against the official `categories.csv` at download time (never hardcoded from memory); (2) convert CUAD char offsets into the official `cuad-qa` instruction/response SFT format; (3) manually adjudicate **150 sampled test outputs** (50 FP / 50 FN / 50 TP) against a written rubric, logged in `docs/error-analysis.md` - the qualitative half of the eval. Ambiguous category definitions are reported, not silently relabeled.

## System architecture

```mermaid
flowchart LR
  subgraph DATA["Data (local)"]
    A[CUAD 510 contracts + labels] --> B[normalize text, char offsets]
    B --> C[per-category instruction pairs, 4096-token window]
    C --> D[contract-ID split 400/55/55]
  end
  subgraph GPU["QLoRA training (Kaggle T4 x2 / Colab T4)"]
    D --> E[8B base 4-bit NF4 + LoRA r=64, grad ckpt, bs=1 x ga=16]
    E --> F[adapter -> HuggingFace Hub]
  end
  subgraph EVAL["Three-way eval (free tier / local Docker)"]
    F --> G[domain: span+label F1 on CUAD test]
    H[untuned base model] --> G
    I[RAG: Chroma + bge-small + same base] --> G
    F --> J[general: LegalBench subset + IFEval pre/post]
    H --> J
    G --> K[forgetting + cost report]
    J --> K
  end
  subgraph DEPLOY["Deploy (AWS free tier)"]
    F --> L[FastAPI service, Docker, int4 CPU inference]
    L --> M[S3 uploads, CloudWatch logs]
  end
```

Pipeline: one instruction per risk category per contract (CUAD's native format, text truncated to the context window); the model emits verbatim span snippets or "No Response", matched back to character offsets and scored. The RAG baseline feeds the **same untuned base model** top-k retrieved passages per category instruction - so the comparison isolates fine-tuning, not prompting or retrieval quality.

## Tech stack

Python 3.11, PyTorch, Hugging Face (transformers, peft, trl, bitsandbytes, datasets), Chroma + sentence-transformers (RAG), FastAPI, Docker, GitHub Actions, AWS. lm-evaluation-harness for the general slice. Orchestration is Makefile + scripts - deliberately no managed MLOps platform (cost).

## Models, baselines, and rationale for each

- **Fine-tuned (primary): Llama-3.1-8B-Instruct, 8.03B params, QLoRA.** Exact fit spec for one 16GB T4: 4-bit NF4 + double-quantized weights (~4.4GB) + LoRA adapters r=64/alpha=128 on q/k/v/o_proj (~260M trainable params) + AdamW 8-bit paged optimizer + gradient checkpointing + `max_seq_length=4096`, per-device batch 1 x gradient accumulation 16, fp16 compute (T4 lacks bf16), SDPA attention (no flash-attn on Turing). Peak VRAM ~13-15GB, inside 16GB. **OOM fallback: Phi-3.5-mini 3.8B @ 4096** (documented downgrade, same harness).
- **Baseline (a) - untuned base**: same Llama-3.1-8B-Instruct, same few-shot prompt, no adapter.
- **Baseline (b) - RAG**: same untuned base + per-contract Chroma index (bge-small-en-v1.5 embeddings, top-6 chunks of 512 tokens).
- **Why**: CUAD-style extraction is a *format-and-taxonomy* problem - the model must internalize 34 category semantics and emit consistent structured spans for any contract; RAG supplies evidence but cannot teach output schema or the tier vocabulary. **Expectation: fine-tuned wins per-class F1 (TARGET: ~0.45-0.55 macro-F1 on High-risk classes vs. base ~0.25-0.35, RAG ~0.30-0.40); RAG wins on rarely-annotated categories and citation faithfulness; base loses both.** Expected forgetting is small (LoRA touches few effective weights) - TARGET <=3pp LegalBench subset and <=2pp IFEval drop; a larger drop is itself a reportable finding.

## Evaluation metrics, error analysis, success targets

All numbers below are **TARGETS, never achieved results**.

- **Domain**: per-class F1 over 34 CUAD categories (P/R/F1 + support), macro and micro; span+label match at IoU >= 0.5 on char intervals; abstention precision on "No Response". TARGET: macro-F1 >= 0.40, High-risk F1 >= 0.50, exact match >= 0.30, abstention precision >= 0.85.
- **Transfer**: ContractNLI document-level accuracy, fine-tuned vs. base, to show domain gains are not overfit to CUAD phrasing. TARGET: no regression vs. base.
- **Forgetting**: before/after fine-tuning on (i) a fixed 12-task LegalBench subset (contract-overlapping tasks excluded) and (ii) IFEval via lm-eval-harness, plus 50 held-out LEDGAR provisions as an in-domain retention probe. TARGET: deltas <= 3pp / <= 2pp.
- **Cost**: tokens in+out per document and wall-clock latency per system; fine-tuned self-hosted (CPU int4 on EC2 micro = $0 in free tier; GPU $/hr for the upgrade path) vs. hosted API baseline. TARGET: <= 8k tokens/document; cost/1k docs reported as FT $X vs. API $Y.
- **Error analysis**: the 150-adjudicated-output rubric; expected failure modes: boundary drift, adjacent IP-category confusion, missed abstention on clean contracts, truncation loss past 4096 tokens, hallucinated spans (caught by the source-text match check).

## Deployment design

FastAPI service in Docker: `POST /v1/analyze` (contract text or S3 pointer) -> per-category spans + risk tiers + citations; async job pattern (SQS-compatible queue locally, API returns job ID) because a 34-pass extraction per contract is minutes, not milliseconds. Serving at $0: CPU int4 (llama.cpp/GGUF path for the fallback model, or HF int4 on EC2 t3.micro-class only for demos - honestly labeled as latency-limited demo hardware, 750 hrs/mo free-tier ceiling for 12-month accounts; newer accounts use the $100 credit model - verify at signup). S3: 5GB storage / 20k GET / 2k PUT per month. CloudWatch: 5GB logs ingestion. DynamoDB: 25GB free, stores job metadata. Lambda (1M req / 400k GB-s free): queue glue only - never runs the model. API Gateway: free request tier, verify ceiling at signup. **Anything GPU (training, real-time 8B inference) exceeds every AWS free tier and runs in Kaggle/Colab instead; upgrade path is one documented switch: ECS Fargate or SageMaker `ml.g5.2xlarge` (~$0.72-1.09/hr, pay-as-you-go, off by design at $0).** Monitoring: structured JSON logs, per-request latency histogram, span-parse failure rate, weekly drift check re-scoring 20 frozen contracts against stored outputs.

## Risks, failure modes, mitigations

- **UPL / legal-advice risk (product boundary, not just model risk)**: output is positioned as *attorney review assistance*; every span carries a verbatim quote for human verification; the API response includes `requires_human_review: true`; README and API docs state the tool gives no legal advice. This framing is deliberate portfolio signal.
- **CUAD truncation**: contracts run to 100+ pages; a 4096-token window sees only part. Mitigations: per-category windowing, a truncated-vs-full F1 split reported per arm, and the RAG baseline as the retrieval-native counterpoint (part of why we compare).
- **Overfitting 400 training contracts**: mitigations - contract-level splits, 1 epoch, dropout 0.05, eval on unseen-source ContractNLI.
- **Free-compute fragility**: Kaggle sessions end, quotas reset weekly (30h), disk is ephemeral. Mitigation: adapters pushed to HF Hub every 200 steps, resumable script, Colab smoke run before any long run.
- **Label noise / category confusion**: report per-class F1 (not just macro) so weak classes stay visible; the error rubric names confusable pairs.
- **Forgetting larger than expected**: the eval exists to measure it; mitigations ready (lower LR, fewer steps, mix 10% general instruction data into SFT).
- **Model-quality ceiling**: 8B will not match frontier models; the deliverable is the *comparison methodology and cost analysis*, not SOTA claims.

## Week-by-week plan (5 weeks, solo)

- **Week 1 - Foundations and eval-first**: CUAD + LEDGAR + ContractNLI download and license check; contract-ID splits; chunking and SFT converters (`src/legal_qlora/data/`); **span-metrics and per-class F1 done with passing tests before any model runs**; zero-shot eval of untuned base on the test split (baseline (a) complete); Docker + CI green.
- **Week 2 - RAG baseline and first training**: RAG index + pipeline (`rag_baseline/`), run baseline (b); QLoRA smoke on Colab T4 (~30 min, verify no OOM); full Kaggle run (2xT4, ~6-9h, within weekly quota); adapter to HF Hub.
- **Week 3 - Three-way domain eval + forgetting**: fine-tuned model on CUAD test; comparison table; pre/post LegalBench subset + IFEval; ContractNLI transfer; begin 150-output adjudication.
- **Week 4 - Cost analysis + API**: tokens/doc and latency sweeps, cost-per-1k-docs model with named free-tier ceilings and upgrade prices; FastAPI service + async job flow; Docker image serving the int4 fallback on CPU; free-tier EC2 demo with S3 input and CloudWatch logs.
- **Week 5 - Hardening and write-up**: finish error analysis; README results table (measured vs. target); docs final; Makefile one-command reproduction; repo hygiene, LICENSE, contribution guide; draft resume bullets from measured numbers; submit.

## Repository layout

```
legal-contract-qlora/
├── README.md
├── docs/{architecture.md, evaluation-plan.md}
├── src/legal_qlora/
│   ├── data/          # loaders, splits, chunking, SFT prep, risk schema
│   ├── finetune/      # QLoRA configs + trainable script (Kaggle/Colab)
│   ├── rag_baseline/  # embeddings, Chroma index, retriever, RAG pipeline
│   ├── infer/         # prompts, span parsing, pluggable engines
│   ├── eval_domain/   # span+label F1, abstention, comparison tables
│   ├── eval_general/  # LegalBench subset + IFEval via lm-eval-harness
│   ├── forgetting/    # pre/post delta reports
│   └── api/           # FastAPI service, schemas, async job stub
├── tests/             # metric/parser/API tests, CPU-only, CI-safe
├── notebooks/         # kaggle/colab entry notebooks (thin wrappers)
├── data/ (gitignored) ├── models/ (gitignored) ├── docker-compose.yml, Dockerfile, Makefile, .env.example
```

## Resume bullets

- Fine-tuned an 8B LLM with QLoRA (4-bit NF4, r=64) on 510 CUAD contracts across 34 risk categories on $0 free-tier GPU compute, and designed a controlled three-way benchmark (base vs. RAG vs. fine-tuned) with span-level F1, abstention scoring, and a ContractNLI transfer check; [fill measured macro-F1 uplift vs. base and RAG after Week 3 - never pre-claim].
- Quantified catastrophic forgetting (pre/post LegalBench subset + IFEval deltas) and inference economics (tokens/doc, cost per 1k docs, free-tier-vs-GPU deployment boundary) for a self-hosted legal-review API hardened against UPL risk with verbatim span citations and mandatory human-review flags.

## Stretch goals

1. Multi-category batched extraction (one pass over all 34 categories) to cut cost ~20x vs. 34 passes.
2. Long-context experiment: 16-32k windows on the 3.8B model via gradient accumulation in chunks.
3. Mix 10% general instruction data into SFT and show the forgetting/cost tradeoff it buys.
4. Manual comparison against public Harvey Labs leaderboard outputs (harveylabs.ai) - included only as external, non-verified reference; do not quote as dataset.
5. ONNX/GGUF int4 quantization sweep for the deployment cost table.
6. Fine-tuned + RAG hybrid (retrieve then extract) to test whether they stack.
