import time
import requests
import arxiv
from app.config import settings


def search_arxiv(query: str, max_results: int = 2, polite_delay: float = 1.5) -> list[dict]:
    """Query public arXiv preprints (no API key required)."""
    client = arxiv.Client()
    search = arxiv.Search(
        query=query,
        max_results=max_results,
        sort_by=arxiv.SortCriterion.Relevance,
    )
    results = []
    try:
        for paper in client.results(search):
            results.append(
                {
                    "url": paper.entry_id,
                    "title": paper.title.replace("\n", " ").strip(),
                    "source_type": "arxiv",
                    "credibility_score": 0.88,
                    "raw_content": f"Published: {paper.published.date()}\nAbstract: {paper.summary}",
                }
            )
    except Exception:
        return []
    finally:
        if polite_delay > 0:
            time.sleep(polite_delay)
    return results


def search_semantic_scholar(query: str, max_results: int = 2) -> list[dict]:
    """Query Semantic Scholar Graph API v1 for peer-reviewed papers and abstracts."""
    url = "https://api.semanticscholar.org/graph/v1/paper/search"
    params = {
        "query": query,
        "limit": max_results,
        "fields": "paperId,title,abstract,year,citationCount,url",
    }
    headers = {}
    if settings.api_status()["semantic_scholar"]:
        headers["x-api-key"] = settings.SEMANTIC_SCHOLAR_API_KEY

    try:
        resp = requests.get(url, params=params, headers=headers, timeout=15)
        if resp.status_code != 200:
            return []
        data = resp.json()
    except requests.RequestException:
        return []

    results = []
    for paper in data.get("data", []):
        abstract = paper.get("abstract")
        if not abstract:
            continue
        paper_url = paper.get("url") or f"https://www.semanticscholar.org/paper/{paper.get('paperId')}"
        citations = paper.get("citationCount") or 0
        credibility = min(0.95, 0.82 + (0.05 if citations > 50 else 0.0))
        results.append(
            {
                "url": paper_url,
                "title": paper.get("title") or "Semantic Scholar Paper",
                "source_type": "semantic_scholar",
                "credibility_score": credibility,
                "raw_content": f"Year: {paper.get('year')} | Citations: {citations}\nAbstract: {abstract}",
            }
        )
    return results
