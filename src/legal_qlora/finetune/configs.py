"""Exact QLoRA hyperparameters sized for 2x16GB T4 (docs/architecture.md §2).

Single source of truth; the training script and any notebook both import these.
All values are the Week 2 plan, revisited only with a recorded reason.
"""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class QLoRATrainConfig:
    model_id: str = "meta-llama/Llama-3.1-8B-Instruct"
    fallback_model_id: str = "microsoft/Phi-3.5-mini-instruct"  # OOM ladder rung 3
    train_jsonl: str = "data/processed/train.jsonl"
    val_jsonl: str = "data/processed/val.jsonl"
    output_dir: str = "checkpoints/cuad-qlora"
    hub_adapter_repo: str | None = None

    # Quantization (T4 = Turing: fp16 compute, no bf16; NF4 weights)
    fp16: bool = True
    bf16: bool = False
    load_in_4bit: bool = True
    bnb_4bit_compute_dtype: str = "float16"
    bnb_4bit_quant_type: str = "nf4"
    bnb_4bit_use_double_quant: bool = True

    # LoRA: r=64/alpha=128 ~= 260M trainable params on an 8B model
    lora_r: int = 64
    lora_alpha: int = 128
    lora_dropout: float = 0.05
    lora_target_modules: tuple[str, ...] = ("q_proj", "k_proj", "v_proj", "o_proj")

    # Batch/sequence budget: peak ~13-15GB on one 16GB T4 (2xT4 => DDP or ga split)
    max_seq_length: int = 4096
    per_device_train_batch_size: int = 1
    gradient_accumulation_steps: int = 16
    gradient_checkpointing: bool = True
    optim: str = "paged_adamw_8bit"

    num_train_epochs: float = 1.0
    learning_rate: float = 2e-4
    lr_scheduler_type: str = "cosine"
    warmup_ratio: float = 0.05
    logging_steps: int = 10
    save_steps: int = 200  # ephemeral notebook disk -> frequent adapter pushes
    seed: int = 23

    # OOM ladder (apply in order, record which rung was taken):
    # 1) max_seq_length 2048  2) lora_r 32  3) fallback_model_id (3.8B)
    oom_ladder: tuple[str, ...] = field(default=("seq=2048", "r=32", "phi-3.5-mini"))
