"""Tavily web search wrapper."""
from __future__ import annotations

from tavily import TavilyClient

from config.settings import MAX_SEARCH_RESULTS, TAVILY_API_KEY


class WebSearchTool:
    def __init__(self) -> None:
        self._client = TavilyClient(api_key=TAVILY_API_KEY)

    def search(self, query: str, max_results: int = MAX_SEARCH_RESULTS) -> list[dict]:
        """
        Returns list of dicts: [{title, url, content, score}]
        Uses basic search depth (free tier compatible).
        """
        max_results = min(max_results, 5)
        try:
            response = self._client.search(
                query=query,
                search_depth="basic",
                max_results=max_results,
                include_answer=False,
            )
            return [
                {
                    "title": r.get("title", ""),
                    "url": r.get("url", ""),
                    "content": r.get("content", ""),
                    "score": r.get("score", 0.0),
                }
                for r in response.get("results", [])
            ]
        except Exception as e:
            return [{"title": "Search error", "url": "", "content": str(e), "score": 0.0}]
