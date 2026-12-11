"""Behavior: chunk_document covers every source char, is deterministic, and ordered."""

from legal_qlora.data.chunking import chunk_document

DOC = ("Alpha clause text. " * 50 + "\n\n" + "Beta provision body. " * 80 + "\n\n"
       + "Gamma section tail. " * 30)


def test_every_word_covered_and_texts_are_exact_substrings() -> None:
    chunks = chunk_document("d1", DOC, max_chars=400)
    assert len(chunks) > 1, "long doc must produce multiple chunks"
    for c in chunks:
        assert DOC[c.start:c.end] == c.text  # offsets faithful
    covered = bytearray(len(DOC))
    for c in chunks:
        for i in range(c.start, c.end):
            covered[i] = 1
    import re

    for m in re.finditer(r"\S+", DOC):  # every non-whitespace char in a chunk
        assert all(covered[i] for i in range(m.start(), m.end()))


def test_chunks_ordered_and_nonzero_overlap() -> None:
    chunks = chunk_document("d1", DOC, max_chars=300, overlap_ratio=0.2)
    starts = [c.start for c in chunks]
    assert starts == sorted(starts)
    assert [c.index for c in chunks] == list(range(len(chunks)))
    shared = sum(
        max(0, min(a.end, b.end) - max(a.start, b.start))
        for a, b in zip(chunks, chunks[1:], strict=False)
    )
    assert shared > 0, "overlap_ratio=0.2 must produce boundary overlap"


def test_deterministic() -> None:
    a = chunk_document("d1", DOC, max_chars=250)
    b = chunk_document("d1", DOC, max_chars=250)
    assert [(c.start, c.end, c.text) for c in a] == [(c.start, c.end, c.text) for c in b]


def test_empty_doc_no_chunks() -> None:
    assert chunk_document("d0", "   \n\n  ") == []
