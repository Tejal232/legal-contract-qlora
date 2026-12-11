"""Pluggable inference engines for the three eval arms and the API.

The `Engine` protocol is the seam documented in docs/architecture.md §5:
swapping CpuInt4Engine for a SageMaker endpoint changes nothing above this
module. All torch/transformers imports are lazy so CI never installs them.
"""

from __future__ import annotations

from typing import Protocol

from legal_qlora.data.schema import ClauseSpan, RiskTier, risk_tier_for


class Engine(Protocol):
    """Generates a raw response string for one (category, prompt) pass."""

    name: str

    def generate(self, prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        """Return (text, tokens_in, tokens_out)."""
        ...


class TransformersEngine:
    """Base or fine-tuned (adapter) arm on GPU/notebook via HF transformers.

    Working shell: builds a 4-bit model once and greedy-generates. TO VERIFY
    against the pinned template when wiring the FT arm: apply the chat/
    instruction formatting used at training time exactly (a template mismatch
    here silently destroys most of the fine-tuned model's F1).
    """

    def __init__(self, model_id: str, adapter_repo: str | None = None) -> None:
        self.model_id = model_id
        self.adapter_repo = adapter_repo
        self._model = None
        self._tok = None

    def _lazy_build(self) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

        if self._tok is None:
            self._tok = AutoTokenizer.from_pretrained(self.model_id)
        if self._model is None:
            bnb = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True,
            )
            self._model = AutoModelForCausalLM.from_pretrained(
                self.model_id, quantization_config=bnb, device_map="auto",
            )
            if self.adapter_repo:
                from peft import PeftModel

                self._model = PeftModel.from_pretrained(self._model, self.adapter_repo)
                self._model = self._model.merge_and_unload()

    def generate(self, prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        import torch

        self._lazy_build()
        enc = self._tok(prompt, return_tensors="pt").to(self._model.device)
        with torch.no_grad():
            out = self._model.generate(
                **enc, max_new_tokens=max_new_tokens, do_sample=False
            )
        new = out[0][enc["input_ids"].shape[1]:]
        return self._tok.decode(new, skip_special_tokens=True), enc["input_ids"].shape[1], new.shape[0]


class CpuInt4Engine:
    """API-serving engine for the $0 demo (llama.cpp GGUF int4, small model).

    TO IMPLEMENT (Week 4): wrap llama-cpp-python or an HTTP call to a sidecar;
    keep int4 quantization and record tokens/sec for the cost table. Not used
    in eval (eval must use the same engine family across arms).
    """

    name = "cpu-int4"

    def __init__(self, gguf_path: str) -> None:
        self.gguf_path = gguf_path

    def generate(self, prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        raise NotImplementedError("Week 4 task; protocol identical across engines.")


class EchoEngine:
    """Deterministic fake used in tests and API smoke runs."""

    name = "echo"

    def __init__(self, canned: str = "No Response") -> None:
        self.canned = canned

    def generate(self, prompt: str, max_new_tokens: int = 512) -> tuple[str, int, int]:
        return self.canned, len(prompt) // 4, max_new_tokens // 8


def analyze_contract(
    engine: Engine,
    doc_id: str,
    doc_text: str,
    categories: list[str],
    tier_map: dict[str, RiskTier] | None = None,
    max_new_tokens: int = 512,
) -> list[ClauseSpan]:
    """One pass per category: prompt -> generate -> resolve spans.

    Shared by eval_domain.run_domain_eval and api.main. Returns spans only;
    callers that need abstention/hallucination stats should call
    infer.prompts.resolve_snippets per category themselves (used in eval).
    """
    from legal_qlora.infer.prompts import build_prompt, resolve_snippets

    spans: list[ClauseSpan] = []
    for cat in categories:
        prompt = build_prompt(cat, doc_text, arm="ft")
        raw, _, _ = engine.generate(prompt, max_new_tokens)
        tier = risk_tier_for(cat, tier_map)
        s, _halluc = resolve_snippets(doc_id, doc_text, cat, raw, tier)
        spans.extend(s)
    return spans
