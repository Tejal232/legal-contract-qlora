"""Behavior: span matching is IoU-greedy, per-class, with abstention stats."""

from legal_qlora.eval_domain.span_metrics import (
    abstention_stats,
    iou,
    macro_micro,
    per_class_f1,
    score_doc,
)


def test_iou_basic() -> None:
    assert iou((0, 10), (0, 10)) == 1.0
    assert iou((0, 10), (10, 20)) == 0.0
    assert abs(iou((0, 10), (5, 15)) - 5 / 15) < 1e-9


def test_partial_overlap_counts_tp_only_if_iou_ge_threshold() -> None:
    gold = [("Non-Competitive", (0, 100))]
    # (0,60) vs (0,100): IoU = 60/100 = 0.6 >= 0.5 -> TP
    tp, fp, fn = score_doc(gold, [("Non-Competitive", (0, 60))], 0.5)
    assert (tp, fp, fn) == (1, 0, 0)
    # (0,40) vs (0,100): IoU = 0.4 < 0.5 -> FP + FN
    assert score_doc(gold, [("Non-Competitive", (0, 40))], 0.5) == (0, 1, 1)


def test_wrong_label_never_matches() -> None:
    tp, fp, fn = score_doc(
        [("Exclusive License", (0, 50))], [("Non-Competitive", (0, 50))], 0.5
    )
    assert (tp, fp, fn) == (0, 1, 1)


def test_duplicate_predictions_penalized_by_greedy_matching() -> None:
    gold = [("Cap on Liability", (0, 40))]
    pred = [("Cap on Liability", (0, 40)), ("Cap on Liability", (0, 40))]
    assert score_doc(gold, pred, 0.5) == (1, 1, 0)


def test_matching_never_crosses_documents() -> None:
    records = [
        ("docA", "X", (0, 10), False),
        ("docB", "X", (0, 10), True),
    ]
    f1s = per_class_f1(records, 0.5)
    assert f1s["X"].tp == 0 and f1s["X"].fp == 1 and f1s["X"].fn == 1


def test_macro_micro_aggregation() -> None:
    records = [
        ("d1", "A", (0, 10), False), ("d1", "A", (0, 10), True),
        ("d1", "B", (20, 30), False),  # missed
    ]
    f1s = per_class_f1(records, 0.5)
    macro, micro = macro_micro(f1s)
    assert f1s["A"].f1 == 1.0 and f1s["B"].f1 == 0.0
    assert 0.0 < macro == 0.5 and 0.0 < micro < 1.0


def test_abstention_precision_and_recall() -> None:
    cases = [
        ("d1", "A", True, True),    # correctly abstained (TP)
        ("d1", "B", True, False),   # missed abstention (FN)
        ("d2", "C", False, True),   # wrongly abstained (FP)
        ("d2", "D", False, False),  # correctly flagged (TN)
    ]
    prf = abstention_stats(cases)
    assert prf.tp == 1 and prf.fn == 1 and prf.fp == 1
    assert abs(prf.precision - 0.5) < 1e-9 and abs(prf.recall - 0.5) < 1e-9
