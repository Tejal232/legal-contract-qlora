"""Pinned general-benchmark task set (forgetting audit, docs/evaluation-plan.md §3).

IMPORTANT - anti-fabrication rule: the task ids below use the
lm-evaluation-harness `legal_bench_*` naming for LegalBench subtasks we are
confident exists as families (IRAC, overruling, hypothesis entailment,
citation duration). Before the Week 3 runs, reconcile this list against
`python -m lm_eval --tasks list | grep legal_bench_` and IFEval ids, and PR
the corrected 12-task pin. Never invent an id to make the list round out.

Selection criteria for the final 12: exclude CUAD/contract-span-overlapping
tasks (so we measure forgetting, not domain transfer), cover legal reading
comprehension + rule application + instruction following (IFEval), and keep
total runtime <= 2 GPU-hours (fits weekly free quota twice: pre + post).
"""

from __future__ import annotations

LEGALBENCH_TASK_CANDIDATES: tuple[str, ...] = (
    # Verify exact ids against lm-eval task registry at runtime.
    "legal_bench_irac_issue",
    "legal_bench_irac_rule",
    "legal_bench_irac_holding",
    "legal_bench_irac_premise",
    "legal_bench_overruling",
    "legal_bench_hypothesis_contradiction_entailment",
    "legal_bench_citation_duration_prediction",
)

IFEVAL_TASK_IDS: tuple[str, ...] = (
    "ifeval",  # google instruction-following eval, present in lm-eval registry
)

LEDGAR_PROBE_N = 50  # held-out provision-classification retention probe
