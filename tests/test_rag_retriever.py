"""Behavior: cosine top-k retrieves lexically relevant chunks; index is per-doc."""

from legal_qlora.rag_baseline.retriever import ContractIndex, HashingEmbedder, cosine_top_k


def test_topk_prefers_query_like_chunk() -> None:
    doc = (
        "Section 1. Fees are payable net 30 days in USD per the schedule below.\n\n"
        "Section 2. The licensee may not sublicense the software to any third party.\n\n"
        "Section 3. Either party may terminate on 60 days written notice.\n\n"
        "Section 4. Insurance requirements: commercial general liability of one million dollars."
    )
    idx = ContractIndex(HashingEmbedder())
    idx.add_document("d1", doc)
    hits = idx.retrieve("sublicense software third party", k=2)
    assert hits, "index must return chunks"
    assert any("sublicense" in h.chunk.text.lower() for h in hits[:1] + hits[1:2])


def test_context_block_respects_budget() -> None:
    doc = ("Alpha beta gamma. " * 200 + "\n\n" + "Delta epsilon zeta. " * 200)
    idx = ContractIndex(HashingEmbedder())
    idx.add_document("d2", doc)
    ctx = idx.context_for("delta epsilon", k=4, max_chars=1500)
    assert len(ctx) <= 1500
    assert "chunk" in ctx  # chunk provenance headers present for citation tracing


def test_cosine_top_k_sorts_desc_and_truncates() -> None:
    vecs = [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0]]
    from legal_qlora.data.chunking import Chunk

    chunks = [Chunk("d", i, f"c{i}", 0, 1) for i in range(3)]
    hits = cosine_top_k([1.0, 0.0], vecs, chunks, k=2)
    assert [h.chunk.index for h in hits] == [0, 1]
    assert hits[0].score >= hits[1].score
