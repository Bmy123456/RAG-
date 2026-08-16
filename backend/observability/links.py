from __future__ import annotations

from urllib.parse import quote


def observability_links(trace_id: str, *, grafana_url: str = "", langfuse_url: str = "") -> dict[str, str]:
    links: dict[str, str] = {}
    if grafana_url and trace_id:
        root = grafana_url.rstrip("/")
        loki_query = '{trace_id="' + trace_id + '"}'
        links["tempo"] = f"{root}/explore?left={quote(trace_id)}"
        links["loki"] = f"{root}/explore?left={quote(loki_query)}"
        links["grafana"] = f"{root}/d/rag-overview/rag-overview"
    if langfuse_url and trace_id:
        links["langfuse"] = f"{langfuse_url.rstrip('/')}/trace/{trace_id}"
    return links
