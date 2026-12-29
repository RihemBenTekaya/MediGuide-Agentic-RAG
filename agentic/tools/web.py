"""Tool 3, web search with DuckDuckGo (ddgs). No API key needed."""

from ddgs import DDGS
from ddgs.exceptions import DDGSException


def search_web(query: str, max_results: int = 5) -> list:
    try:
        results = DDGS(timeout=10).text(query, max_results=max_results)
    except DDGSException as error:
        if "no results" in str(error).lower():      # ddgs raises when it finds nothing
            return []
        raise ConnectionError(f"Web search unavailable: {error}") from error
    return [{"type": "web", "key": f"web:{r['href']}", "title": r["title"], "content": r.get("body", ""),
             "url": r["href"], "query": query}
            for r in results if r.get("title") and r.get("href")]
