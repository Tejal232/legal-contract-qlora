"""RAG retriever: pluggable embedder + cosine top-k over chunked contracts.

Design: `Embedder` is an interface. Production arm uses
sentence-transformers/all-MiniLM or bge-small-en-v1.5 (verified model ids on
HuggingFace); CI and unit tests use `HashingEmbedder`, a working
feature-hashing bag-of-words embedder so retrieval logic is genuinely tested
without downloading models. Chroma is the store when installed; otherwise
in-memory numpy (still $0, still local Docker).
"""

from __future__ import annotations

import argparse
import hashlib
import math
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

from legal_qlora.data.chunking import Chunk, chunk_document

EMB_DIM = 256


class Embedder(Protocol):
    name: str

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Return one unit-norm vector per text."""
        ...


class HashingEmbedder:
    """Deterministic feature-hashing embedder (no model download).

    Tokenizes on word boundaries, hashes (word, dim) pairs into EMB_DIM bins
    with signed counts, L2-normalizes. Weak but real: lexical overlap between
    query and chunk dominates cosine, which is enough to validate the pipeline.
    """

    name = "hashing-256"

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        out: list[list[float]] = []
        for t in texts:
            vec = [0.0] * EMB_DIM
            for tok in t.lower().split():
                h = int(hashlib.md5(tok.encode()).hexdigest()[:8], 16)
                bin_idx = h % EMB_DIM
                sign = 1.0 if (h >> 9) & 1 else -1.0
                vec[bin_idx] += sign
            norm = math.sqrt(sum(v * v for v in vec)) or 1.0
            out.append([v / norm for v in vec])
        return out


class SentenceTransformerEmbedder:
    """Production embedder. Lazy import so CI never pulls torch.

    TO IMPLEMENT fully: choose bge-small-en-v1.5 (33M params, CPU-fast),
    normalize=True, batch_size 64; cache embeddings per (doc_id, chunk_idx,
    embedder.name) in Parquet so eval reruns are free.
    """

    name = "bge-small-en-v1.5"

    def __init__(self, model_id: str = "BAAI/bge-small-en-v1.5") -> None:
        self.model_id = model_id

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        from sentence_transformers import SentenceTransformer

        m = SentenceTransformer(self.model_id)
        return m.encode(list(texts), normalize_embeddings=True).tolist()


@dataclass
class ScoredChunk:
    chunk: Chunk
    score: float


def cosine_top_k(
    query_vec: Sequence[float],
    doc_vecs: Sequence[Sequence[float]],
    chunks: Sequence[Chunk],
    k: int = 6,
) -> list[ScoredChunk]:
    """Pure-Python top-k cosine retrieval (unit-norm inputs => dot product)."""
    scored = [
        ScoredChunk(c, sum(a * b for a, b in zip(query_vec, v, strict=True)))
        for c, v in zip(chunks, doc_vecs, strict=True)
    ]
    scored.sort(key=lambda s: s.score, reverse=True)
    return scored[:k]


class ContractIndex:
    """Per-contract chunk index; build once per document at eval time."""

    def __init__(self, embedder: Embedder | None = None) -> None:
        self.embedder = embedder or HashingEmbedder()
        self._chunks: list[Chunk] = []
        self._vecs: list[list[float]] = []

    def add_document(self, doc_id: str, text: str) -> None:
        chunks = chunk_document(doc_id, text)
        self._chunks.extend(chunks)
        self._vecs.extend(self.embedder.embed([c.text for c in chunks]))

    def retrieve(self, query: str, k: int = 6) -> list[ScoredChunk]:
        qv = self.embedder.embed([query])[0]
        return cosine_top_k(qv, self._vecs, self._chunks, k)

    def context_for(self, query: str, k: int = 6, max_chars: int = 9000) -> str:
        """Render retrieved chunks into the RAG arm's prompt context block.

        Pieces are added best-first; the final piece is truncated (not dropped)
        so a budget always yields provenance-tagged context when the index is
        non-empty.
        """
        parts: list[str] = []
        budget = max_chars
        for sc in self.retrieve(query, k):
            header = f"[chunk {sc.chunk.index}, chars {sc.chunk.start}-{sc.chunk.end}]\n"
            room = budget - len(header)
            if room <= 0:
                break
            body = sc.chunk.text[:room]
            parts.append(header + body)
            budget -= len(header) + len(body)
        return "\n---\n".join(parts)


def main(build: bool = False, contract_dir: str = "data/cuad/test") -> None:
    """CLI: `docker compose --profile rag run rag-index` pre-warms Chroma.

    TO IMPLEMENT (Week 2): persist ContractIndex vectors into Chroma at
    $CHROMA_DIR (chromadb.PersistentClient), one collection per split; the
    in-memory path above is the default so evals are deterministic and cheap.
    """
    if build:
        d = Path(contract_dir)
        n = len(list(d.glob("*.txt"))) if d.exists() else 0
        print(f"would index {n} docs from {d} (Chroma persistence TODO); "
              "in-memory index works today via ContractIndex")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--build", action="store_true")
    p.add_argument("--contract-dir", default="data/cuad/test")
    a = p.parse_args()
    main(a.build, a.contract_dir)
