"""Server-side fact provenance assembly and validation."""

from __future__ import annotations

import hashlib
import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any


@dataclass
class Citation:
    citation_id: str
    document_id: int | str | None
    document_version: int | None
    content_hash: str
    chunk_id: str
    filename: str
    page: int | None
    start_char: int
    end_char: int
    quote: str
    retrieval_score: float
    rerank_score: float
    section: str | None = None
    neighbor: bool = False
    source_type: str = "kb"
    url: str | None = None
    title: str | None = None
    retrieved_at: str | None = None
    execution_id: str | None = None
    code_hash: str | None = None
    derived_from: list[str] | None = None


@dataclass
class Claim:
    claim_id: str
    text: str
    citations: list[str]
    confidence: float


@dataclass
class ProvenanceResult:
    answer: str
    answer_mode: str
    claims: list[Claim]
    citations: list[Citation]

    def to_dict(self) -> dict:
        return {
            "answer": self.answer,
            "answer_mode": self.answer_mode,
            "claims": [asdict(item) for item in self.claims],
            "citations": [asdict(item) for item in self.citations],
        }


def deterministic_citation_id(document_id, version, chunk_id, start: int, end: int) -> str:
    value = f"{document_id}:{version}:{chunk_id}:{start}:{end}".encode("utf-8")
    return "cite-" + hashlib.sha256(value).hexdigest()[:16]


def build_citation(document: Any, quote: str | None = None, neighbor: bool = False) -> Citation | None:
    content = getattr(document, "content", "") or getattr(document, "text", "") or ""
    metadata = getattr(document, "metadata", {}) or {}
    exact_quote = (quote or content).strip()
    if not exact_quote or exact_quote not in content:
        return None
    local_start = content.index(exact_quote)
    base_start = int(metadata.get("start_char") or 0)
    start = base_start + local_start
    end = start + len(exact_quote)
    chunk_id = str(getattr(document, "chunk_id", ""))
    document_id = metadata.get("source_doc_id")
    version = metadata.get("document_version")
    retrieval_score = float(metadata.get("retrieval_score", getattr(document, "original_score", 0.0)) or 0.0)
    rerank_score = float(getattr(document, "score", metadata.get("rerank_score", 0.0)) or 0.0)
    source_type = str(metadata.get("source_type") or "kb")
    citation = Citation(
        citation_id=deterministic_citation_id(document_id, version, chunk_id, start, end),
        document_id=document_id,
        document_version=int(version) if version is not None else None,
        content_hash=str(metadata.get("content_hash") or ""),
        chunk_id=chunk_id,
        filename=str(metadata.get("filename") or ""),
        page=metadata.get("page"),
        start_char=start,
        end_char=end,
        quote=exact_quote,
        retrieval_score=round(retrieval_score, 6),
        rerank_score=round(rerank_score, 6),
        section=metadata.get("section_title"),
        neighbor=neighbor,
        source_type=source_type,
        url=metadata.get("url"),
        title=metadata.get("title"),
        retrieved_at=metadata.get("retrieved_at"),
        execution_id=metadata.get("execution_id"),
        code_hash=metadata.get("code_hash"),
        derived_from=list(metadata.get("derived_from") or []),
    )
    if source_type == "web":
        citation.document_id = None
        citation.document_version = None
        citation.filename = str(metadata.get("title") or metadata.get("filename") or "Web")
    elif source_type == "code":
        citation.document_id = None
        citation.document_version = None
        citation.content_hash = citation.code_hash or ""
    return citation


def extractive_answer(question: str, documents: list[Any], threshold: float = 0.35) -> ProvenanceResult | None:
    query_tokens = _tokens(question)
    best: tuple[float, str, Any] | None = None
    for document in documents:
        content = getattr(document, "content", "") or ""
        for sentence in _sentences(content):
            overlap = len(query_tokens & _tokens(sentence)) / max(1, len(query_tokens))
            score = 0.7 * overlap + 0.3 * float(getattr(document, "score", 0.0) or 0.0)
            if best is None or score > best[0]:
                best = (score, sentence, document)
    if best is None or best[0] < threshold:
        return None
    citation = build_citation(best[2], best[1])
    if citation is None:
        return None
    answer = f"{best[1]} [1]"
    confidence = _claim_confidence(best[1], citation, 1.0)
    return ProvenanceResult(
        answer=answer,
        answer_mode="extractive",
        claims=[Claim("claim-001", best[1], [citation.citation_id], confidence)],
        citations=[citation],
    )


def ground_generated_answer(answer: str, documents: list[Any]) -> ProvenanceResult:
    citations_by_index = {index + 1: build_citation(doc) for index, doc in enumerate(documents)}
    claims: list[Claim] = []
    used: dict[str, Citation] = {}
    supported_sentences: list[str] = []
    for sentence in _sentences(answer):
        indexes = [int(value) for value in re.findall(r"\[(\d+)\]", sentence)]
        plain = re.sub(r"\s*\[\d+\]", "", sentence).strip()
        valid = [citations_by_index[index] for index in indexes if citations_by_index.get(index)]
        valid = [citation for citation in valid if _supports_claim(plain, citation.quote)]
        if not valid or not plain:
            continue
        for citation in valid:
            used[citation.citation_id] = citation
        coverage = min(1.0, len(valid) / max(1, len(indexes)))
        confidence = max(_claim_confidence(plain, citation, coverage) for citation in valid)
        claims.append(Claim(f"claim-{len(claims) + 1:03d}", plain, [c.citation_id for c in valid], confidence))
        supported_sentences.append(sentence.strip())
    if not claims:
        return ProvenanceResult(
            answer="根据当前可访问的知识库证据，无法可靠回答该问题。",
            answer_mode="abstain",
            claims=[],
            citations=[],
        )
    return ProvenanceResult(
        answer=" ".join(supported_sentences),
        answer_mode="structured",
        claims=claims,
        citations=list(used.values()),
    )


def faq_result(answer: str, evidence_documents: list[Any]) -> ProvenanceResult:
    citations = [item for item in (
        build_citation(doc, (getattr(doc, "metadata", {}) or {}).get("faq_evidence_quote"))
        for doc in evidence_documents
    ) if item]
    if not citations:
        return ProvenanceResult("根据当前可访问的知识库证据，无法可靠回答该问题。", "abstain", [], [])
    cited = " ".join(f"[{index}]" for index in range(1, len(citations) + 1))
    text = answer.strip()
    confidence = max(_claim_confidence(text, citation, 1.0) for citation in citations)
    return ProvenanceResult(
        answer=f"{text} {cited}".strip(),
        answer_mode="faq",
        claims=[Claim("claim-001", text, [item.citation_id for item in citations], confidence)],
        citations=citations,
    )


def validate_provenance(
    result: ProvenanceResult, session_factory, security_context,
    evidence_registry: dict[str, dict[str, Any]] | None = None,
) -> ProvenanceResult:
    """Validate citations against immutable snapshots and remove unsupported claims."""
    if security_context is None or not result.citations:
        return ProvenanceResult(
            "根据当前可访问的知识库证据，无法可靠回答该问题。",
            "abstain", [], [],
        )
    from backend.models.document import Document, DocumentChunkSnapshot, DocumentVersion
    evidence_registry = evidence_registry or {}
    db = session_factory()
    try:
        valid: dict[str, Citation] = {}
        for citation in result.citations:
            if citation.source_type in {"web", "code"}:
                evidence = evidence_registry.get(citation.chunk_id)
                if not _external_citation_matches(citation, evidence):
                    continue
                derived_valid = []
                if citation.source_type == "code":
                    for source_chunk_id in citation.derived_from or []:
                        source_evidence = evidence_registry.get(source_chunk_id)
                        derived = _citation_from_evidence(source_chunk_id, source_evidence)
                        if derived is not None:
                            if derived.source_type == "kb":
                                derived = _validate_kb_citation(
                                    derived, db, security_context,
                                    Document, DocumentChunkSnapshot, DocumentVersion,
                                )
                            if derived is not None:
                                valid[derived.citation_id] = derived
                                derived_valid.append(derived)
                    if citation.derived_from and len(derived_valid) != len(citation.derived_from):
                        continue
                valid[citation.citation_id] = citation
                continue
            citation = _validate_kb_citation(
                citation, db, security_context,
                Document, DocumentChunkSnapshot, DocumentVersion,
            )
            if citation is not None:
                valid[citation.citation_id] = citation

        claims = []
        for claim in result.claims:
            citation_ids = [item for item in claim.citations if item in valid]
            for citation_id in list(citation_ids):
                citation = valid[citation_id]
                if citation.source_type == "code":
                    for source_chunk_id in citation.derived_from or []:
                        derived = next(
                            (item for item in valid.values() if item.chunk_id == source_chunk_id), None
                        )
                        if derived is not None and derived.citation_id not in citation_ids:
                            citation_ids.append(derived.citation_id)
            if citation_ids:
                claim.citations = citation_ids
                claims.append(claim)
        if not claims:
            return ProvenanceResult(
                "根据当前可访问的知识库证据，无法可靠回答该问题。",
                "abstain", [], [],
            )
        referenced_ids = {citation_id for claim in claims for citation_id in claim.citations}
        return ProvenanceResult(
            result.answer,
            result.answer_mode,
            claims,
            [item for item in valid.values() if item.citation_id in referenced_ids],
        )
    finally:
        db.close()


def _validate_kb_citation(citation, db, security_context, Document, Snapshot, Version):
    document = db.query(Document).filter(
        Document.id == citation.document_id,
        Document.tenant_id == security_context.tenant_id,
        Document.kb_id.in_(security_context.allowed_kb_ids),
    ).first()
    snapshot = db.query(Snapshot).filter(
        Snapshot.document_id == citation.document_id,
        Snapshot.document_version == citation.document_version,
        Snapshot.chunk_id == citation.chunk_id,
    ).first()
    version = db.query(Version).filter(
        Version.document_id == citation.document_id,
        Version.version_no == citation.document_version,
    ).first()
    if not document or not snapshot or not version or citation.quote not in snapshot.content:
        return None
    import json
    metadata = json.loads(snapshot.metadata_json or "{}")
    expected_start = int(metadata.get("start_char") or 0) + snapshot.content.index(citation.quote)
    if citation.start_char != expected_start or citation.end_char != expected_start + len(citation.quote):
        return None
    citation.content_hash = version.content_hash
    citation.filename = document.filename
    return citation


def _external_citation_matches(citation: Citation, evidence: dict[str, Any] | None) -> bool:
    if not evidence or evidence.get("source_type") != citation.source_type:
        return False
    content = str(evidence.get("content") or "")
    if citation.quote not in content:
        return False
    if citation.source_type == "web":
        return (
            citation.url == evidence.get("url")
            and citation.content_hash == evidence.get("content_hash")
            and citation.retrieved_at == evidence.get("retrieved_at")
        )
    return (
        citation.execution_id == evidence.get("execution_id")
        and citation.code_hash == evidence.get("code_hash")
        and list(citation.derived_from or []) == list(evidence.get("derived_from") or [])
    )


def _citation_from_evidence(chunk_id: str, evidence: dict[str, Any] | None) -> Citation | None:
    if not evidence or not evidence.get("content"):
        return None
    from types import SimpleNamespace
    metadata = {key: value for key, value in evidence.items() if key != "content"}
    return build_citation(SimpleNamespace(
        chunk_id=chunk_id, content=evidence["content"], metadata=metadata,
        score=float(metadata.get("retrieval_score") or 1.0),
        original_score=float(metadata.get("retrieval_score") or 1.0),
    ))


def _claim_confidence(claim: str, citation: Citation, coverage: float) -> float:
    similarity = SequenceMatcher(None, claim.casefold(), citation.quote.casefold()).ratio()
    return round(min(1.0, 0.5 * citation.rerank_score + 0.3 * similarity + 0.2 * coverage), 4)


def _supports_claim(claim: str, quote: str) -> bool:
    claim_tokens = _tokens(claim)
    quote_tokens = _tokens(quote)
    if not claim_tokens:
        return False
    overlap = len(claim_tokens & quote_tokens) / len(claim_tokens)
    claim_numbers = set(re.findall(r"\d+(?:\.\d+)?", claim))
    quote_numbers = set(re.findall(r"\d+(?:\.\d+)?", quote))
    return overlap >= 0.35 and claim_numbers.issubset(quote_numbers)


def _tokens(text: str) -> set[str]:
    latin = re.findall(r"[a-z0-9_.+-]+", text.casefold())
    chinese = re.findall(r"[\u4e00-\u9fff]", text)
    return set(latin + chinese)


def _sentences(text: str) -> list[str]:
    return [part.strip() for part in re.split(r"(?<=[。！？.!?])\s*|\n+", text or "") if part.strip()]
