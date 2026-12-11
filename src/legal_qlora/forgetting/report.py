"""Forgetting report: fully working pure functions + CLI (`make forgetting`).

Reads results/general_pre.json and results/general_post.json (schema produced
by eval_general.run_general_eval) and emits the delta table with threshold
verdicts from docs/evaluation-plan.md §3. Deltas are percentage points on the
harness's primary metric; the report NEVER rounds a breach away.
"""

from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

# Targets (percentage points) - from the evaluation plan, not achieved results.
MEAN_LEGBENCH_MAX_DROP_PP = 3.0
SINGLE_TASK_MAX_DROP_PP = 8.0
IFEVAL_MAX_DROP_PP = 2.0


@dataclass(frozen=True)
class TaskDelta:
    task: str
    pre: float
    post: float
    delta_pp: float  # (post - pre) * 100; negative = forgetting


def compute_deltas(pre: dict[str, float], post: dict[str, float]) -> list[TaskDelta]:
    """Join on task ids; tasks missing on either side raise (no silent drops)."""
    missing = (set(pre) ^ set(post))
    if missing:
        raise ValueError(f"task sets differ, refusing to report partial: {sorted(missing)}")
    return [
        TaskDelta(t, pre[t], post[t], (post[t] - pre[t]) * 100.0)
        for t in sorted(pre)
    ]


def verdict(deltas: list[TaskDelta]) -> dict[str, object]:
    """Threshold checks; 'breached' lists failing task groups."""
    leg = [d for d in deltas if d.task.startswith("legal_bench_")]
    ife = [d for d in deltas if d.task.startswith("ifeval")]
    mean_leg = sum(d.delta_pp for d in leg) / len(leg) if leg else 0.0
    worst = min(deltas, key=lambda d: d.delta_pp).delta_pp if deltas else 0.0
    mean_ife = sum(d.delta_pp for d in ife) / len(ife) if ife else 0.0
    breached: list[str] = []
    if mean_leg < -MEAN_LEGBENCH_MAX_DROP_PP:
        breached.append("legalbench_mean_drop")
    if worst < -SINGLE_TASK_MAX_DROP_PP:
        breached.append("single_task_drop")
    if mean_ife < -IFEVAL_MAX_DROP_PP:
        breached.append("ifeval_drop")
    return {
        "legalbench_mean_delta_pp": round(mean_leg, 2),
        "ifeval_mean_delta_pp": round(mean_ife, 2),
        "worst_single_task_delta_pp": round(worst, 2),
        "targets": {
            "legalbench_mean_max_drop_pp": MEAN_LEGBENCH_MAX_DROP_PP,
            "single_task_max_drop_pp": SINGLE_TASK_MAX_DROP_PP,
            "ifeval_max_drop_pp": IFEVAL_MAX_DROP_PP,
        },
        "breached": breached,
        "per_task": [d.__dict__ for d in deltas],
    }


def main(pre_path: str, post_path: str, out_path: str) -> None:
    pre = json.loads(Path(pre_path).read_text(encoding="utf-8"))["scores"]
    post = json.loads(Path(post_path).read_text(encoding="utf-8"))["scores"]
    report = verdict(compute_deltas(pre, post))
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "per_task"}, indent=2))
    if report["breached"]:
        print("FORGETTING THRESHOLD BREACHED:", report["breached"],
              "- apply mitigations (lower LR / fewer steps / mix general data).")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--pre", required=True)
    p.add_argument("--post", required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    main(a.pre, a.post, a.out)
