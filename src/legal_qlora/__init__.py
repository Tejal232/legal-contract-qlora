"""Legal Contract QLoRA: CUAD clause extraction and risk flagging.

Modules:
    data          CUAD loading, contract-ID splits, chunking, SFT prep, risk schema
    finetune      QLoRA configs and the trainable script (run on Kaggle/Colab only)
    rag_baseline  embedding store + retriever for the RAG comparison arm
    infer         prompts, span parsing, pluggable inference engines
    eval_domain   CUAD span+label F1, abstention, comparison tables
    eval_general  LegalBench subset + IFEval harness runner (forgetting audit)
    forgetting    pre/post delta reporting
    api           FastAPI review-assistance service
"""

__version__ = "0.1.0"
