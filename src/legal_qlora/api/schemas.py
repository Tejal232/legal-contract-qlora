"""API request/response schemas (pydantic v2).

`requires_human_review` is a constant true by product design, not model
confidence: the tool is attorney review assistance, never legal advice
(README Risks §UPL). The field exists so downstream clients cannot silently
drop the human from the loop.
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from legal_qlora.data.schema import ClauseSpan


class AnalyzeRequest(BaseModel):
    doc_id: str = Field(min_length=1, max_length=128)
    text: str = Field(min_length=20, description="Full contract text; S3 pointer variant added in Week 4")
    categories: list[str] | None = Field(
        default=None, description="Limit to a category subset; default = all CUAD categories"
    )


class AnalyzeResponse(BaseModel):
    doc_id: str
    spans: list[ClauseSpan]
    abstained_categories: list[str]
    hallucination_count: int
    tokens_in: int
    tokens_out: int
    requires_human_review: bool = True
    disclaimer: str = (
        "Automated clause-detection assistance for licensed attorneys. "
        "Not legal advice. Verify every flag against the source text."
    )
