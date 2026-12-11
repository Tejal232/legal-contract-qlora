"""Three-arm domain evaluation runner (CUAD test split).

Working: comparison-table formatting over stored result JSONs. TO IMPLEMENT
(Weeks 2-3): the model-running loop itself, which is thin once infer/engine.py,
infer/prompts.py, and eval_domain/span_metrics.py exist - for each test doc and
each category: build_prompt(arm) -> engine.generate -> resolve_snippets ->
collect (doc, category, interval, is_pred) records -> per_class_f1.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from legal_qlora.eval_domain.span_metrics import PRF, macro_micro

ARMS = ("ft", "base", "rag")


def run_arm(arm: str, split: str, measure_cost: bool) -> dict[str, PRF]:
    """Execute one arm over the eval split.

    TO IMPLEMENT (Week 2-3): instantiate the arm's engine
    (infer.engine.TransformersEngine for ft/base; add
    rag_baseline.retriever.ContractIndex context for rag), iterate the test
    docs, and accumulate span records for per_class_f1. When measure_cost,
    also record sum(tokens_in+tokens_out)/doc and wall-clock p50/p95 for the
    cost-per-1k-docs table (docs/evaluation-plan.md §4).
    """
    raise SystemExit(f"implement run_arm({arm}) in Week 2-3; glue below is ready")


def format_table(results: dict[str, dict[str, tuple[float, float, float, int]]]) -> str:
    """Render per-class comparison from {arm: {class: (p, r, f1, support)}}.

    Pure formatting - genuinely working and tested via a small fixture.
    """
    classes = sorted({c for r in results.values() for c in r})
    header = ["class", "support"] + [f"{a}_F1" for a in results]
    lines = ["\t".join(header)]
    for c in classes:
        row = [c, str(next(iter(results.values())).get(c, (0, 0, 0, 0))[3])]
        for arm in results:
            f1 = results[arm].get(c, (0, 0, 0, 0))[2]
            row.append(f"{f1:.3f}")
        lines.append("\t".join(row))
    return "\n".join(lines)


def main(arm: str, split: str, out: str, measure_cost: bool = False) -> None:
    if arm in ARMS:
        f1s = run_arm(arm, split, measure_cost)
        payload = {
            "arm": arm,
            "split": split,
            "per_class": {c: v.__dict__ for c, v in f1s.items()},
            "macro_micro": dict(zip(("macro", "micro"), macro_micro(f1s), strict=False)),
        }
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_text(json.dumps(payload, indent=2), encoding="utf-8")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--arm", choices=ARMS, required=True)
    p.add_argument("--split", default="test")
    p.add_argument("--out", required=True)
    p.add_argument("--measure-cost", action="store_true")
    a = p.parse_args()
    main(a.arm, a.split, a.out, a.measure_cost)
