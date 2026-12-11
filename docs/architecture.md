# Architecture

This document expands the README's System architecture section. All performance
numbers referenced are TARGETS defined in `evaluation-plan.md`, never measurements.

## 1. Data flow

```
CUAD zip (github/The-Atticus-Project/cuad)  ->  raw/{train,val,test}/<doc_id>.txt + labels.csv
LEDGAR (HF coastalcph/lex_glue, subset "ledgar") -> provisions.jsonl
ContractNLI (stanfordnlp.github.io/contract-nli) -> test-only, never used for training
```

- `src/legal_qlora/data/load.py` downloads/normalizes CUAD into per-document
  text plus `(doc_id, category, start, end, text)` span records, keyed by the
  official CSV files. Char offsets are authoritative; text snippets are derived.
- `src/legal_qlora/data/prep.py` builds instruction pairs in the official
  cuad-qa style: one sample = (category instruction, contract text truncated to
  `max_seq_length`, response = verbatim span snippets or `No Response`).
- Splitting is **by contract ID** (400/55/55). Deterministic seed; the split
  manifest is written to disk and hashed so eval runs are reproducible.

## 2. Training path (free compute)

Primary: **Kaggle Notebooks, GPU T4 x2** (2x16GB), 30h/week quota, session cap
~12h, P100 retired 2026-09-15 so plan on T4s. Fallbacks: **Google Colab free
T4** (16GB, best-effort hours, sessions cut - use for smoke runs only) and
**HuggingFace ZeroGPU** free credits (small monthly quota, verify current
grants at runtime). Hard rule: nothing trains on AWS - no GPU instance is in
any free tier (SageMaker/EC2 GPU is pay-as-you-go).

QLoRA budget (T4 16GB, fp16 since Turing lacks bf16 kernels):

| Component | Spec | Footprint |
|---|---|---|
| Base model | Llama-3.1-8B-Instruct, 8.03B params | 4-bit NF4 + double-quant ≈ 4.4 GB |
| LoRA | r=64, alpha=128, dropout 0.05, q/k/v/o_proj | ≈ 260M trainable params |
| Optimizer | AdamW 8-bit, paged | ~5 GB peak-capped |
| Activations | grad checkpointing ON, bs=1, ga=16, seq=4096 | ~4-6 GB |

Total ≈ 13-15 GB < 16 GB. OOM fallback ladder: (1) seq 2048, (2) LoRA r=32,
(3) switch base to Phi-3.5-mini 3.8B and re-record all three arms on the same
base for comparability. Training ≈ 1 epoch, lr 2e-4 cosine, warmup 5%.
Adapters checkpoint to HF Hub every 200 steps (ephemeral notebook disk).

## 3. Inference and eval paths

Three arms share `infer/engine.py` abstractions:

- **FT**: base + merged-or-adapter LoRA, greedy/temp-0 decoding, 512 max new tokens.
- **Base**: same weights, few-shot prompt (3 examples from train split).
- **RAG**: Chroma index per contract (bge-small-en-v1.5, 512-token chunks,
  top-6 retrieval per category) -> same untuned base + retrieved context.

Span scoring: model output snippets are matched back to document char offsets
(longest exact substring; near-matches via token overlap), then scored with
IoU>=0.5 against gold spans per `eval_domain/span_metrics.py`. Unmatchable
snippets count as hallucinations (precision penalty) and are logged.

## 4. Forgetting audit

Same checkpoint, two worlds: before SFT and after SFT, run
`eval_general/run_general_eval.py` on a frozen 12-task LegalBench subset and
IFEval (lm-evaluation-harness), plus an LEDGAR retention probe.
`forgetting/report.py` computes per-task deltas and flags threshold breaches.

## 5. Deployment topology (AWS, $0)

```
client -> API Gateway (free request tier)
       -> Lambda (glue only; 1M req + 400k GB-s/mo)
       -> SQS-compatible queue (1M msgs/mo)
       -> EC2 t3.micro (750 h/mo, 12-mo accounts; $100-credit model otherwise)
            Docker: FastAPI + int4 CPU engine (3.8B fallback model for the demo)
       -> S3 (5 GB, 20k GET, 2k PUT) contracts; DynamoDB (25 GB) job state
       -> CloudWatch (5 GB logs) latency/failure metrics
```

Local Docker substitutes where free tier is insufficient: GPU inference and
training -> **local Docker + Kaggle/Colab** (no AWS substitute exists at $0);
ECR image storage has no meaningful free tier -> build locally, push the demo
image to Docker Hub free plan; managed vector DB -> in-container Chroma.
Upgrade path (documented, not executed at $0): ECS Fargate service +
`ml.g5.2xlarge` SageMaker endpoint (~$0.72-1.09/hr) behind the same API schema;
the FastAPI engine interface is the seam - swap `CpuInt4Engine` for
`SagemakerEndpointEngine` and nothing above `api/` changes.

## 6. Monitoring and failure handling

Structured JSON logs (request id, doc id, tokens in/out, latency, per-category
abstention). Alert-able counters: span-parse failure rate, hallucination rate,
p95 latency. Weekly frozen-set drift check: 20 contracts re-scored against
stored outputs; diff > threshold -> investigate before trusting the endpoint.
