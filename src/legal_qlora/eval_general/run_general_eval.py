"""Run the frozen general benchmark before/after SFT.

Produces results/general_pre.json / general_post.json consumed by
forgetting/report.py. lm-eval runs on CPU (slow, free) or in the same Kaggle
quota; stage must be recorded per docs/evaluation-plan.md §3 (same seeds,
greedy decoding, git SHA + dataset hashes in metadata).
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

from legal_qlora.eval_general.legalbench_tasks import IFEVAL_TASK_IDS, LEGALBENCH_TASK_CANDIDATES


def lm_eval_command(model_id: str, tasks: list[str], out_dir: Path) -> list[str]:
    """Construct the harness command (pure function; unit-tested shape)."""
    return [
        "python", "-m", "lm_eval",
        "--model", "hf",
        "--model_args", f"pretrained={model_id},load_in_4bit=True",
        "--tasks", ",".join(tasks),
        "--batch_size", "auto",
        "--output_path", str(out_dir),
    ]


def run_lm_eval(model_id: str, tasks: list[str], out_dir: Path) -> dict[str, float]:
    """Invoke lm-eval-harness and collect primary metrics per task.

    TO IMPLEMENT (Week 3): parse the harness results JSON under out_dir, pick
    the configured primary metric per task (acc for multiple choice, f1 where
    the task defines one), and return {task_id: score}. If a pinned task id is
    missing from the registry, ABORT loudly - do not silently drop it.
    """
    cmd = lm_eval_command(model_id, tasks, out_dir)
    print("command:", " ".join(cmd))
    cp = subprocess.run(cmd, check=False)  # noqa: S603 - fixed argv, no shell
    if cp.returncode != 0:
        raise SystemExit("lm-eval not runnable here (Week 3 env); no scores fabricated")
    return {}


def main(model_id: str, stage: str, out: str, adapter: str | None = None) -> None:
    assert stage in ("pre", "post"), "stage must be pre or post SFT"
    tasks = list(LEGALBENCH_TASK_CANDIDATES) + list(IFEVAL_TASK_IDS)
    target = Path(out)
    scores = run_lm_eval(adapter or model_id, tasks, target.parent)
    if scores:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(
            json.dumps({"stage": stage, "model": adapter or model_id, "scores": scores}, indent=2),
            encoding="utf-8",
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default="meta-llama/Llama-3.1-8B-Instruct")
    p.add_argument("--adapter", default=None, help="only for --stage post")
    p.add_argument("--stage", choices=("pre", "post"), required=True)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    main(a.model_id, a.stage, a.out, a.adapter)
