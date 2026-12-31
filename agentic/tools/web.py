"""Tool 3, web search with free search engines (ddgs). No API key needed."""

from ddgs import DDGS
from ddgs.exceptions import DDGSException

# Each free engine returns nothing for some queries, at random: ask the next one before giving up.
ENGINES = ("bing", "yahoo", "brave", "duckduckgo")


def search_web(query: str, max_results: int = 5) -> list:
    failure = None
    for engine in ENGINES:
        try:
            results = DDGS(timeout=10).text(query, max_results=max_results, backend=engine)
        except DDGSException as error:
            if "no results" not in str(error).lower():      # ddgs also raises when it finds nothing
                failure = error
            continue
        sources = [{"type": "web", "key": f"web:{r['href']}", "title": r["title"], "content": r.get("body", ""),
                    "url": r["href"], "query": query}
                   for r in results if r.get("title") and r.get("href")]
        if sources:
            return sources
    if failure:
        raise ConnectionError(f"Web search unavailable: {failure}") from failure
    return []
