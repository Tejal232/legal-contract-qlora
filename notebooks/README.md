# Notebooks (thin wrappers, run in free GPU environments only)

- `kaggle_qlora.ipynb` (create Week 2): mount datasets from the CUAD Kaggle
  mirror or pip-download into `/kaggle/working`, run
  `python -m legal_qlora.finetune.qlora_train` with GPU T4 x2 accelerator,
  push adapter to HF Hub. 30h/week quota, ~12h session cap.
- `colab_smoke.ipynb` (create Week 1): `!nvidia-smi` to confirm T4, run
  `make smoke-train` (20 steps) to validate the VRAM budget before spending
  Kaggle quota. Do not attempt full training on Colab free tier.
- Keep notebooks thin: all logic lives in `src/legal_qlora/finetune/`.
  Nothing here is executed by CI.
