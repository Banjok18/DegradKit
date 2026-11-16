"""Public literature metadata retrieval retained from the supplied backend."""

from __future__ import annotations

from html import unescape
import re
from urllib.parse import quote


def search_physical_literature(query: str, *, http_client=None) -> dict:
    """Retrieve up to four Crossref titles and available abstracts."""
    query = str(query).strip()[:350]
    result = {"query": query, "status": "no_results", "sources": []}
    if not query:
        return result
    try:
        import httpx
    except ImportError as exc:
        raise ImportError("Install degradkit-core[llm] to use literature retrieval.") from exc
    own_client = http_client is None
    client = http_client if http_client is not None else httpx.Client(timeout=12.0, follow_redirects=False)
    try:
        response = client.get(
            "https://api.crossref.org/works",
            params={"query.bibliographic": query, "rows": 4, "select": "DOI,title,abstract,publisher"},
            headers={"User-Agent": "DegradKit/0.2 (degradation mechanism literature lookup)"},
        )
        response.raise_for_status()
        items = response.json().get("message", {}).get("items", [])
        seen = set()
        for item in items:
            doi = str(item.get("DOI") or "").strip()
            titles = item.get("title") or []
            if not doi.startswith("10.") or not titles or doi.lower() in seen:
                continue
            seen.add(doi.lower())
            abstract = " ".join(unescape(re.sub(r"<[^>]+>", " ", str(item.get("abstract") or ""))).split())[:6000]
            abstract = re.sub(r"\s+([.,;:!?])", r"\1", abstract)
            result["sources"].append({
                "id": f'S{len(result["sources"]) + 1}', "title": str(titles[0])[:600],
                "url": f'https://doi.org/{quote(doi, safe="/():;")}', "abstract": abstract,
                "publisher": str(item.get("publisher") or "")[:200],
                "evidence_scope": "abstract" if abstract else "title_only",
            })
        if result["sources"]:
            result["status"] = "succeeded"
    except (httpx.HTTPError, ValueError, TypeError, AttributeError):
        result["status"] = "unavailable"
    finally:
        if own_client:
            client.close()
    return result
