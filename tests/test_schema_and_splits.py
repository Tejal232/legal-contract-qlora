"""Behavior: schema offset validation, risk-tier fallback, split determinism/exclusivity."""

import pytest

from legal_qlora.data.load import split_for_doc
from legal_qlora.data.schema import ClauseSpan, RiskTier, is_no_response, risk_tier_for


def test_clause_span_rejects_inverted_offsets() -> None:
    with pytest.raises(ValueError):
        ClauseSpan(doc_id="d", category="X", start=50, end=50)


def test_risk_tier_prefers_official_map_then_falls_back_never_guesses() -> None:
    official = {"Exclusive License": RiskTier.HIGH, "Some Low Thing": RiskTier.LOW}
    assert risk_tier_for("Some Low Thing", official) == RiskTier.LOW
    assert risk_tier_for("Unlimited Grant", None) == RiskTier.HIGH  # static fallback
    assert risk_tier_for("Never-Heard-Of-It", official) == RiskTier.UNCLASSIFIED


def test_no_response_detection_ignores_whitespace() -> None:
    assert is_no_response("  No Response\n")
    assert not is_no_response("No Response per Section 12")


def test_splits_deterministic_and_all_three_populated() -> None:
    docs = [f"contract-{i}" for i in range(510)]
    first = {d: split_for_doc(d) for d in docs}
    second = {d: split_for_doc(d) for d in docs}
    assert first == second, "same seed must reproduce the split"
    counts = {"train": 0, "val": 0, "test": 0}
    for s in first.values():
        counts[s] += 1
    # 400/55/55 target: allow hash noise on 510 docs but not a collapsed split
    assert counts["train"] > 300 and counts["val"] > 20 and counts["test"] > 20
