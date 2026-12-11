"""Behavior: forgetting report joins, flags breaches, refuses partial task sets."""

import pytest

from legal_qlora.forgetting.report import TaskDelta, compute_deltas, verdict


def test_deltas_in_percentage_points() -> None:
    pre = {"legal_bench_overruling": 0.80, "ifeval": 0.75}
    post = {"legal_bench_overruling": 0.78, "ifeval": 0.75}
    deltas = compute_deltas(pre, post)
    by = {d.task: d for d in deltas}
    assert by["legal_bench_overruling"].delta_pp == pytest.approx(-2.0)
    assert by["ifeval"].delta_pp == pytest.approx(0.0)


def test_task_set_mismatch_refuses_silent_drop() -> None:
    with pytest.raises(ValueError):
        compute_deltas({"a": 1.0}, {"a": 1.0, "b": 0.5})


def test_breach_on_single_task_drop() -> None:
    deltas = [TaskDelta("legal_bench_overruling", 0.9, 0.80, -10.0)]
    v = verdict(deltas)
    assert "single_task_drop" in v["breached"]  # -10pp exceeds 8pp target
    assert v["worst_single_task_delta_pp"] == -10.0


def test_within_targets_reports_no_breach() -> None:
    deltas = [
        TaskDelta("legal_bench_irac_rule", 0.70, 0.685, -1.5),
        TaskDelta("legal_bench_irac_holding", 0.60, 0.58, -2.0),
        TaskDelta("ifeval", 0.75, 0.74, -1.0),
    ]
    v = verdict(deltas)
    assert v["breached"] == []
    assert v["legalbench_mean_delta_pp"] == pytest.approx(-1.75)
