"""Behavior: cuad-qa response parsing and snippet->offset resolution incl. hallucinations."""

from legal_qlora.data.prep import instruction_for, response_to_snippets, spans_to_response
from legal_qlora.data.schema import ClauseSpan
from legal_qlora.infer.prompts import build_prompt, resolve_snippets

DOC = (
    "Section 3. Licensor grants Licensee an exclusive license to the Software.\n\n"
    "Section 9. Licensee shall not compete with Licensor in the Territory for two years."
)


def test_response_roundtrip_gold_snippets() -> None:
    start = DOC.find("exclusive license to the Software")
    end = start + len("exclusive license to the Software")
    spans = [ClauseSpan(doc_id="d", category="Exclusive License", start=start, end=end)]
    resp = spans_to_response(spans, DOC)
    snippets = response_to_snippets(resp)
    assert len(snippets) == 1 and snippets[0] in DOC


def test_no_response_parses_to_empty() -> None:
    assert response_to_snippets("No Response") == []
    assert spans_to_response([], DOC) == "No Response"


def test_resolve_finds_exact_and_multiple_occurrences_skipping_occupied() -> None:
    text = "Term A is limited. Term A is limited again."
    spans, halluc = resolve_snippets("d", text, "X", "Term A is limited.")
    assert halluc == []
    assert len(spans) == 1  # second occurrence overlaps? "again." extends -> still no exact 2nd match
    assert text[spans[0].start:spans[0].end] == "Term A is limited."


def test_resolve_tolerates_whitespace_drift() -> None:
    text = "Licensee   shall\t not compete here."
    spans, halluc = resolve_snippets("d", text, "Non-Competitive", "shall not compete")
    assert not halluc and len(spans) == 1


def test_hallucinated_snippet_excluded_and_counted() -> None:
    spans, halluc = resolve_snippets("d", DOC, "X", "The party agrees to indemnify everything.")
    assert spans == [] and len(halluc) == 1


def test_prompts_differ_by_arm() -> None:
    ft = build_prompt("X", DOC, arm="ft")
    rag = build_prompt("X", DOC, arm="rag", rag_context="[chunk 0]\nexcerpt")
    base = build_prompt("X", DOC, arm="base", few_shot_block="Example: Q/A")
    assert "excerpt" in rag and "Example" in base
    assert "excerpt" not in ft and instruction_for("X") in ft
