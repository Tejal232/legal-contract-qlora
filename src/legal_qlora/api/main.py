"""FastAPI app factory.

Working today: /health, and a synchronous /v1/analyze against an injected
engine (EchoEngine default, so the container starts and tests pass with no
weights). Week 4: swap in CpuInt4Engine, add S3-pointer inputs, move long jobs
behind the queue pattern in docs/architecture.md §5 (34 category passes make
this request minutes-slow, so production returns a job id and GET /v1/jobs/{id}).
"""

from __future__ import annotations

import logging
import os

from fastapi import FastAPI

from legal_qlora.api.schemas import AnalyzeRequest, AnalyzeResponse
from legal_qlora.infer.engine import EchoEngine, Engine
from legal_qlora.infer.prompts import build_prompt, resolve_snippets


def create_app(engine: Engine | None = None, categories: list[str] | None = None) -> FastAPI:
    """Build the service around a pluggable engine (the free-tier seam)."""
    app = FastAPI(
        title="legal-contract-qlora",
        description="CUAD clause extraction / risk flagging as attorney review assistance.",
    )
    resolved_engine: Engine = engine or EchoEngine()
    resolved_categories: list[str] = categories or ["Unlimited Grant"]
    log = logging.getLogger("legal_qlora.api")
    logging.basicConfig(level=os.getenv("LOG_LEVEL", "INFO"))

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok", "engine": resolved_engine.name}

    @app.post("/v1/analyze", response_model=AnalyzeResponse)
    def analyze(req: AnalyzeRequest) -> AnalyzeResponse:
        cats = req.categories or resolved_categories
        spans = []
        abstained: list[str] = []
        halluc = 0
        tok_in = tok_out = 0
        for cat in cats:
            prompt = build_prompt(cat, req.text, arm="ft")
            raw, tin, tout = resolved_engine.generate(prompt)
            tok_in += tin
            tok_out += tout
            doc_spans, phantom = resolve_snippets(req.doc_id, req.text, cat, raw)
            if not doc_spans and not phantom:
                abstained.append(cat)
            halluc += len(phantom)
            spans.extend(doc_spans)
        log.info(
            '{"doc_id": "%s", "cats": %d, "spans": %d, "halluc": %d, "tokens": %d}',
            req.doc_id, len(cats), len(spans), halluc, tok_in + tok_out,
        )
        return AnalyzeResponse(
            doc_id=req.doc_id,
            spans=spans,
            abstained_categories=abstained,
            hallucination_count=halluc,
            tokens_in=tok_in,
            tokens_out=tok_out,
        )

    return app


app = create_app()
