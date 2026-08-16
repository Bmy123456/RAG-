from __future__ import annotations

from collections.abc import Sequence


def citation_coverage(claims: Sequence[dict], citations: Sequence[dict]) -> float:
    if not claims:
        return 1.0
    cited = {item for claim in claims for item in claim.get("citations", [])}
    valid_ids = {item.get("citation_id") for item in citations}
    return sum(bool(set(claim.get("citations", [])) & valid_ids) for claim in claims) / len(claims)


def citation_precision(citations: Sequence[dict], valid_ids: set[str]) -> float:
    if not citations:
        return 1.0
    return sum(item.get("citation_id") in valid_ids for item in citations) / len(citations)


def validate_citations(citations: Sequence[dict], snapshots: dict[str, str]) -> dict[str, float | int]:
    valid = 0
    for citation in citations:
        chunk_id = str(citation.get("chunk_id", ""))
        quote = str(citation.get("quote", ""))
        source = snapshots.get(chunk_id, "")
        start = citation.get("start_char")
        end = citation.get("end_char")
        offsets_ok = isinstance(start, int) and isinstance(end, int) and end - start == len(quote)
        if quote and quote in source and offsets_ok and source[start:end] == quote:
            valid += 1
    total = len(citations)
    return {"citation_validity": valid / total if total else 1.0, "valid_citations": valid, "citation_count": total}

