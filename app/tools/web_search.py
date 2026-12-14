from urllib.parse import urlparse
from tavily import TavilyClient
from app.config import settings


def score_domain_credibility(url: str) -> float:
    """Assign a heuristic credibility score based on source domain tier."""
    domain = urlparse(url).netloc.lower()
    if any(ext in domain for ext in [".gov", ".edu", "nature.com", "ieee.org", "acm.org", "nih.gov", "science.org"]):
        return 0.90
    if any(site in domain for site in ["reuters.com", "bbc.", "mit.edu", "stanford.edu", "arxiv.org", "who.int"]):
        return 0.85
    if any(site in domain for site in ["medium.com", "reddit.com", "quora.com", "substack.com"]):
        return 0.45
    return 0.65


def search_tavily(query: str, max_results: int = 3) -> list[dict]:
    """Search the web via Tavily API and extract cleaned full-page content."""
    if not settings.api_status()["tavily"]:
        raise ValueError("TAVILY_API_KEY is not configured in .env. Get a free key at https://app.tavily.com")

    client = TavilyClient(api_key=settings.TAVILY_API_KEY)
    response = client.search(
        query=query,
        search_depth="advanced",
        include_raw_content=True,
        max_results=max_results,
    )

    results = []
    for item in response.get("results", []):
        content = item.get("raw_content") or item.get("content") or ""
        if not content.strip():
            continue
        url = item.get("url", "")
        results.append(
            {
                "url": url,
                "title": item.get("title") or "Web Result",
                "source_type": "web",
                "credibility_score": score_domain_credibility(url),
                "raw_content": content[:6000],
            }
        )
    return results
