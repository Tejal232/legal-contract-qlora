"""QLoRA SFT entrypoint for CUAD (run: `make train` inside Kaggle/Colab).

Heavy imports (torch/transformers/peft/trl) are deferred into main() so this
module stays importable in CPU CI. The scaffold below is complete except for
the SFTTrainer wiring noted in TO IMPLEMENT comments; the config side is real
(configs.QLoRATrainConfig is the exact budget from docs/architecture.md §2).
"""

from __future__ import annotations

import argparse
from dataclasses import replace

from legal_qlora.finetune.configs import QLoRATrainConfig


def load_dataset_pair(cfg: QLoRATrainConfig):
    """Load train/val JSONL into HF datasets with columns instruction/input/output.

    Returns (train_ds, val_ds). Uses datasets.load_dataset('json', ...) - a
    working thin wrapper; format_map to a single 'text' field happens in
    main() via trl's SFTConfig dataset_text_field or a formatting function.
    """
    from datasets import load_dataset

    ds = load_dataset(
        "json",
        data_files={"train": cfg.train_jsonl, "validation": cfg.val_jsonl},
    )
    return ds["train"], ds["validation"]


def build_model(cfg: QLoRATrainConfig):
    """4-bit NF4 base model + LoRA adapters. Returns (model, tokenizer)."""
    import torch
    from peft import LoraConfig, TaskType, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    bnb = BitsAndBytesConfig(
        load_in_4bit=cfg.load_in_4bit,
        bnb_4bit_quant_type=cfg.bnb_4bit_quant_type,
        bnb_4bit_compute_dtype=getattr(torch, cfg.bnb_4bit_compute_dtype),
        bnb_4bit_use_double_quant=cfg.bnb_4bit_use_double_quant,
    )
    tok = AutoTokenizer.from_pretrained(cfg.model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        cfg.model_id, quantization_config=bnb, device_map="auto",
        # SDPA; NOT flash-attn (unsupported on Turing)
        attn_implementation="sdpa",
    )
    # TO IMPLEMENT: model.enable_input_require_grads() when grad ckpt + LoRA clash,
    # and prepare_model_for_kbit_training(model, use_gradient_checkpointing=True).
    peft_cfg = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=cfg.lora_r,
        lora_alpha=cfg.lora_alpha,
        lora_dropout=cfg.lora_dropout,
        target_modules=list(cfg.lora_target_modules),
    )
    return get_peft_model(model, peft_cfg), tok


def main(cfg: QLoRATrainConfig, max_steps: int | None = None, push: str | None = None) -> None:
    """Assemble SFTTrainer and run. `--smoke` (max_steps=20) validates no OOM.

    TO IMPLEMENT (Week 2, ~1 day, the code above removes all other risk):
    - trl.SFTConfig with cfg fields + completion-only loss mask via
      DataCollatorForCompletionOnlyMLM(response_template=None; the CUAD-qa
      response starts after the instruction/input header - pin the exact
      template in a constant and test its tokenization);
    - DDP across the 2xT4 (accelerate launch) OR single T4 + larger ga;
    - push adapters (NOT base weights) to `push` hub repo every save_steps
      using trl/transformers push_to_hub on the PEFT model;
    - log tokens/sec and peak VRAM (torch.cuda.max_memory_allocated) into
      results/train_meta.json for the cost analysis.
    """
    train_ds, val_ds = load_dataset_pair(cfg)
    model, tok = build_model(cfg)
    print(f"trainable params on {len(train_ds)} examples; val {len(val_ds)}")
    raise NotImplementedError(
        "SFTTrainer wiring is the Week 2 task; build_model/load_dataset_pair are done."
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--smoke", action="store_true", help="20-step Colab validation run")
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--push-adapter", default=None, help="HF hub repo for adapter checkpoints")
    p.add_argument("--model-id", default=None, help="override base model (OOM rung 3)")
    a = p.parse_args()
    cfg = QLoRATrainConfig()
    if a.model_id:
        cfg = replace(cfg, model_id=a.model_id)
    main(cfg, max_steps=20 if a.smoke else a.max_steps, push=a.push_adapter)
