"""Span-level scoring: complete, pure-Python, unit-tested (tests/test_span_metrics.py).

Gold and prediction are intervals (start, end, category) over the same
document. A prediction is a TP iff same category and IoU >= threshold (0.5,
docs/evaluation-plan.md §2) with an *unused* gold span (greedy by IoU, ties
break deterministically). Greedy matching penalizes duplicate spam, matching
CUAD leaderboard conventions loosely; we report the convention in README rather
than claim official CUAD scoring parity.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

Interval = tuple[int, int]


def iou(a: Interval, b: Interval) -> float:
    inter = min(a[1], b[1]) - max(a[0], b[0])
    if inter <= 0:
        return 0.0
    union = max(a[1], b[1]) - min(a[0], b[0])
    return inter / union


def exact_boundary_match(a: Interval, b: Interval) -> bool:
    return a == b


@dataclass
class PRF:
    precision: float
    recall: float
    f1: float
    tp: int
    fp: int
    fn: int
    support: int  # gold count


def _prf(tp: int, fp: int, fn: int) -> PRF:
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return PRF(p, r, f, tp, fp, fn, tp + fn)


def score_doc(
    gold: Iterable[tuple[str, Interval]],
    pred: Iterable[tuple[str, Interval]],
    iou_threshold: float = 0.5,
    exact: bool = False,
) -> tuple[int, int, int]:
    """Greedy IoU (or exact-boundary) matching for one document -> (tp, fp, fn)."""
    golds = list(gold)
    preds = list(pred)
    # Candidate pairs sorted by (-quality, gold_idx, pred_idx) for determinism.
    cands: list[tuple[float, int, int]] = []
    for gi, (gc, gs) in enumerate(golds):
        for pi, (pc, ps) in enumerate(preds):
            if gc != pc:
                continue
            q = 1.0 if exact_boundary_match(gs, ps) else iou(gs, ps)
            ok = q >= iou_threshold if not exact else q >= 1.0
            if ok:
                cands.append((q, gi, pi))
    cands.sort(key=lambda t: (-t[0], t[1], t[2]))
    used_g, used_p = set(), set()
    for _, gi, pi in cands:
        if gi in used_g or pi in used_p:
            continue
        used_g.add(gi)
        used_p.add(pi)
    tp = len(used_g)
    return tp, len(preds) - tp, len(golds) - tp


def per_class_f1(
    records: Iterable[tuple[str, str, Interval, int]],
    # (doc_id, category, interval, is_prediction) - interleaved gold/pred stream
    iou_threshold: float = 0.5,
    exact: bool = False,
) -> dict[str, PRF]:
    """Per-category F1 grouped by doc first so matching never crosses documents."""
    gold_by: dict[tuple[str, str], list[Interval]] = defaultdict(list)
    pred_by: dict[tuple[str, str], list[Interval]] = defaultdict(list)
    cats: set[str] = set()
    for doc_id, cat, span, is_pred in records:
        cats.add(cat)
        (pred_by if is_pred else gold_by)[(doc_id, cat)].append(span)
    agg: dict[str, list[int]] = {c: [0, 0, 0] for c in cats}
    for (doc_id, cat) in set(gold_by) | set(pred_by):
        tp, fp, fn = score_doc(
            [(cat, s) for s in gold_by.get((doc_id, cat), [])],
            [(cat, s) for s in pred_by.get((doc_id, cat), [])],
            iou_threshold,
            exact,
        )
        agg[cat][0] += tp
        agg[cat][1] += fp
        agg[cat][2] += fn
    return {c: _prf(*v) for c, v in agg.items()}


def macro_micro(f1s: dict[str, PRF]) -> tuple[float, float]:
    """Macro = unweighted mean of class F1; micro = pooled P/R then F1."""
    if not f1s:
        return 0.0, 0.0
    macro = sum(v.f1 for v in f1s.values()) / len(f1s)
    tp = sum(v.tp for v in f1s.values())
    fp = sum(v.fp for v in f1s.values())
    fn = sum(v.fn for v in f1s.values())
    return macro, _prf(tp, fp, fn).f1


def abstention_stats(
    cases: Iterable[tuple[str, str, bool, bool]],
    # (doc_id, category, gold_should_abstain, model_abstained)
) -> PRF:
    """'No Response' correctness; positive class = the model should abstain.

    precision: when the model abstains, was the category truly absent?
    recall:    of the truly-absent categories, how many did it abstain on?
    """
    tp = fp = fn = tn = n = 0
    for _doc, _cat, should, did in cases:
        n += 1
        if should and did:
            tp += 1
        elif not should and did:
            fp += 1
        elif should and not did:
            fn += 1
        else:
            tn += 1
    prf = _prf(tp, fp, fn)
    return PRF(prf.precision, prf.recall, prf.f1, tp, fp, fn, n)


def bootstrap_ci(
    f1s_by_resample: list[dict[str, PRF]], metric: str = "macro", n_cis: float = 0.95
) -> tuple[float, float]:
    """Percentile CI for macro F1 across bootstrap document resamples."""
    vals = [macro_micro(f)[0] if metric == "macro" else macro_micro(f)[1] for f in f1s_by_resample]
    vals.sort()
    lo = vals[max(0, int((1 - n_cis) / 2 * len(vals)))]
    hi = vals[min(len(vals) - 1, int((1 + n_cis) / 2 * len(vals)) - 1)]
    return lo, hi
