from __future__ import annotations

from backend.core.document_sync import (
    assign_document_chunk_identity,
    build_ingestion_trace_id,
    build_processing_fingerprint,
    compute_file_sha256,
)
from backend.core.ingestion import Chunk, ChunkMetadata
from backend.core.retrieval import BM25Index


def _chunk(index: int = 0, level: str = "parent") -> Chunk:
    return Chunk(
        chunk_id="random",
        text="document content",
        metadata=ChunkMetadata(
            filename="guide.txt",
            file_type="txt",
            chunk_index=index,
            page=None,
            section_title=None,
            start_char=0,
            end_char=16,
            token_count=2,
            parent_id=None,
            chunk_level=level,
        ),
    )


def test_compute_file_sha256_uses_file_bytes(tmp_path):
    path = tmp_path / "guide.txt"
    path.write_bytes(b"hello world")

    assert compute_file_sha256(path) == (
        "b94d27b9934d3e08a52e52d7da7dabfac484efe37a5380ee9088f7ace2efcde9"
    )


def test_processing_fingerprint_changes_with_embedding_or_chunking():
    base = build_processing_fingerprint("embed-v1", 768, "fixed", 512, 64, 2048)

    assert base != build_processing_fingerprint("embed-v2", 768, "fixed", 512, 64, 2048)
    assert base != build_processing_fingerprint("embed-v1", 768, "fixed", 256, 64, 2048)


def test_ingestion_trace_id_is_stable_per_document_and_distinct_between_documents():
    first = build_ingestion_trace_id("parent-trace", 7)

    assert first == build_ingestion_trace_id("parent-trace", 7)
    assert first != build_ingestion_trace_id("parent-trace", 8)
    assert len(first) == 32


def test_assign_document_chunk_identity_is_stable_and_sets_metadata():
    first = [_chunk(0), _chunk(1, "child")]
    second = [_chunk(0), _chunk(1, "child")]

    assign_document_chunk_identity(first, document_id=7, version=3, content_hash="abc")
    assign_document_chunk_identity(second, document_id=7, version=3, content_hash="abc")

    assert [chunk.chunk_id for chunk in first] == [
        "doc-7:v3:parent:000000",
        "doc-7:v3:child:000001",
    ]
    assert [chunk.chunk_id for chunk in first] == [chunk.chunk_id for chunk in second]
    assert first[0].metadata.source_doc_id == 7
    assert first[0].metadata.document_version == 3
    assert first[0].metadata.content_hash == "abc"


def test_bm25_add_chunks_upserts_existing_chunk_id():
    index = BM25Index()
    index.add_chunks([("doc-1:v1:parent:000000", "old text", {"version": 1})])
    index.add_chunks([("doc-1:v1:parent:000000", "new text", {"version": 1})])

    assert index.size == 1
    assert index._chunk_texts == ["new text"]
