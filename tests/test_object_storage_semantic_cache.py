import asyncio
from pathlib import Path

import pytest

from backend.core.object_storage import FilesystemObjectStorage, S3ObjectStorage, safe_object_key
from backend.core.semantic_cache import SemanticAnswerCache
from backend.core.access_control import RetrievalSecurityContext
from backend.core.rag_graph import semantic_cache_lookup_node


class FakeEmbeddingService:
    async def embed_query(self, text):
        normalized = text.casefold()
        if "reset" in normalized or "password" in normalized:
            return [1.0, 0.0]
        return [0.0, 1.0]


class FakeS3Client:
    def __init__(self):
        self.objects = {}

    def upload_file(self, source, bucket, key, ExtraArgs=None):
        self.objects[(bucket, key)] = Path(source).read_bytes()

    def download_file(self, bucket, key, target):
        Path(target).write_bytes(self.objects[(bucket, key)])

    def head_object(self, Bucket, Key):
        if (Bucket, Key) not in self.objects:
            raise KeyError(Key)

    def delete_object(self, Bucket, Key):
        self.objects.pop((Bucket, Key), None)


def test_filesystem_object_storage_roundtrip_and_traversal_guard(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("hello", encoding="utf-8")
    storage = FilesystemObjectStorage(tmp_path / "objects")
    uri = storage.put_file(source, "tenant-1/kb-2/uploads/doc.txt")
    assert storage.exists(uri)
    with storage.materialize(uri) as local_path:
        assert local_path.read_text(encoding="utf-8") == "hello"
    storage.delete(uri)
    assert not storage.exists(uri)
    with pytest.raises(ValueError):
        safe_object_key("tenant-1", "../secret")


def test_s3_object_storage_roundtrip_uses_scoped_key(tmp_path):
    source = tmp_path / "source.txt"
    source.write_text("hello", encoding="utf-8")
    client = FakeS3Client()
    storage = S3ObjectStorage("rag", prefix="prod", client=client)
    uri = storage.put_file(source, "tenant-1/kb-2/doc.txt")
    assert uri == "s3://rag/prod/tenant-1/kb-2/doc.txt"
    assert storage.exists(uri)
    with storage.materialize(uri) as local_path:
        assert local_path.read_text(encoding="utf-8") == "hello"
    storage.delete(uri)
    assert not storage.exists(uri)


def test_semantic_cache_matches_paraphrase_and_isolates_namespace(tmp_path):
    cache = SemanticAnswerCache(FakeEmbeddingService(), {
        "enabled": True,
        "db_path": str(tmp_path / "semantic.db"),
        "threshold": 0.9,
        "ttl_seconds": 60,
    })
    asyncio.run(cache.set("tenant:1:kb:7:user:2", "pipeline-a", "reset password", {"answer": "A"}))
    hit = asyncio.run(cache.get("tenant:1:kb:7:user:2", "pipeline-a", "password reset steps"))
    assert hit["answer"] == "A"
    assert hit["semantic_cache_score"] == 1.0
    assert asyncio.run(cache.get("tenant:1:kb:7:user:3", "pipeline-a", "password reset")) is None
    assert asyncio.run(cache.get("tenant:1:kb:7:user:2", "pipeline-b", "password reset")) is None
    assert cache.invalidate_namespace("tenant:1:kb:7") == 1


def test_semantic_lookup_short_circuits_standard_but_not_agentic(tmp_path):
    cache = SemanticAnswerCache(FakeEmbeddingService(), {
        "enabled": True,
        "db_path": str(tmp_path / "semantic.db"),
        "threshold": 0.9,
    })
    context = RetrievalSecurityContext(tenant_id=1, user_id=2, allowed_kb_ids=(7,))
    components = {"semantic_cache": cache, "cache_signature": "pipeline-a"}
    standard = {
        "question": "reset password",
        "search_query": "reset password",
        "security_context": context,
        "rag_mode": "standard",
        "strategy": "auto",
        "top_k": None,
    }
    namespace = context.cache_scope
    signature = "pipeline-a:mode=standard:backend=retrieval-pipeline:agent=standard:tools=:strategy=auto:top_k=None"
    asyncio.run(cache.set(namespace, signature, "reset password", {
        "answer": "A", "answer_mode": "extractive", "citations": [{"citation_id": "cite-1"}],
    }))
    hit = asyncio.run(semantic_cache_lookup_node(standard, components=components))
    assert hit["semantic_cache_hit"] is True
    assert hit["retrieval_ms"] == 0
    agentic = asyncio.run(semantic_cache_lookup_node(
        {**standard, "rag_mode": "agentic"}, components=components,
    ))
    assert agentic == {"semantic_cache_hit": False}
