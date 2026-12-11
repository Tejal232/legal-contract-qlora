"""Prompt construction and response -> span resolution.

Both are pure functions and genuinely working; the eval harnesses and the API
share them so arm-vs-arm differences come only from the model, not the glue.

System/prompt conventions follow the cuad-qa task definition (one category per
pass; response = verbatim snippets or 'No Response'). Snippets are located
back in the document by exact substring search (all occurrences, deduped by
overlap); near-miss handling is a Week 3 TO IMPLEMENT noted below.
"""

from __future__ import annotations

import re

from legal_qlora.data.prep import instruction_for, response_to_snippets
from legal_qlora.data.schema import ClauseSpan, RiskTier

_WS = re.compile(r"\s+")


def build_prompt(
    category: str,
    contract_text: str,
    arm: str = "ft",
    few_shot_block: str = "",
    rag_context: str = "",
) -> str:
    """Assemble the model input for one (category, contract) pass.

    arm="ft": instruction+input only (training format).
    arm="base": 3-shot examples prepended (few_shot_block from fixtures).
    arm="rag": retrieved chunks as a context block before the instruction.
    """
    parts: list[str] = []
    if arm == "rag" and rag_context:
        parts.append("Relevant excerpts from the contract:\n" + rag_context + "\n")
    if arm == "base" and few_shot_block:
        parts.append(few_shot_block.strip() + "\n")
    parts.append(instruction_for(category))
    parts.append("\nContract:\n" + contract_text)
    return "\n".join(parts)


def resolve_snippets(
    doc_id: str,
    doc_text: str,
    category: str,
    response: str,
    risk_tier: RiskTier = RiskTier.UNCLASSIFIED,
) -> tuple[list[ClauseSpan], list[str]]:
    """Map model snippets back to character offsets in the source document.

    Returns (spans, hallucinated_snippets). Exact match: every non-overlapping
    occurrence becomes a span (CUAD annotators mark repeated clauses). A
    snippet not found in the text is recorded as a hallucination and excluded
    from spans - this is the docs/evaluation-plan.md §2 hallucination metric.

    TO IMPLEMENT (Week 3, only if recall collapses on whitespace noise):
    normalized-text fallback matching (collapse runs of whitespace on both
    sides before searching) - keep it behind a flag so scores are comparable.
    """
    snippets = response_to_snippets(response)
    if not snippets:
        return [], []

    spans: list[ClauseSpan] = []
    hallucinations: list[str] = []
    occupied: list[tuple[int, int]] = []
    for snip in snippets:
        needle = _WS.sub(" ", snip).strip()
        if not needle:
            continue
        found = _find_all_normalized(doc_text, needle, occupied)
        if not found:
            hallucinations.append(snip)
            continue
        for start, end in found:
            occupied.append((start, end))
            spans.append(
                ClauseSpan(
                    doc_id=doc_id,
                    category=category,
                    start=start,
                    end=end,
                    text=doc_text[start:end],
                    risk_tier=risk_tier,
                )
            )
    spans.sort(key=lambda s: s.start)
    return spans, hallucinations


def _find_all_normalized(
    doc_text: str, needle: str, occupied: list[tuple[int, int]]
) -> list[tuple[int, int]]:
    """Locate `needle` allowing whitespace collapse; skip overlap with occupied."""
    results: list[tuple[int, int]] = []
    idx = 0
    n_first = needle.split(" ", 1)[0]
    while True:
        pos = doc_text.find(n_first, idx)
        if pos < 0:
            break
        end = _match_normalized(doc_text, pos, needle)
        idx = pos + 1
        if end is None:
            continue
        if any(not (end <= s or pos >= e) for s, e in occupied):
            continue
        results.append((pos, end))
    return results


def _match_normalized(doc_text: str, start: int, needle: str) -> int | None:
    """Greedy word-by-word match from `start`, whitespace-insensitive."""
    i = start
    words = needle.split(" ")
    for wi, word in enumerate(words):
        # skip whitespace
        while i < len(doc_text) and doc_text[i].isspace():
            i += 1
        if doc_text[i:i + len(word)] != word:
            return None
        i += len(word)
        if wi < len(words) - 1:
            # require the gap to be pure whitespace
            j = i
            while j < len(doc_text) and doc_text[j].isspace():
                j += 1
            if j == i:
                return None  # words must be separated
            i = j
    return i
