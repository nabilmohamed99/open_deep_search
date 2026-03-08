"""
Web search tools — combines Tavily (premium) + DuckDuckGo (free) for
maximum coverage. Tavily provides richer results with extracted content.
DuckDuckGo is free and adds broader coverage.
"""

from __future__ import annotations

import json
import os
import time
from langchain_core.tools import tool


# ═════════════════════════════════════════════════════════════════════════════
#  Tavily Search (PREMIUM — use first)
# ═════════════════════════════════════════════════════════════════════════════

def _get_tavily_client():
    """Lazy import and init of Tavily client."""
    from tavily import TavilyClient
    api_key = os.getenv("TAVILY_API_KEY", "")
    if not api_key:
        return None
    return TavilyClient(api_key=api_key)


@tool
def tavily_search(query: str, max_results: int = 10) -> str:
    """
    Search the web using Tavily API (premium). Returns rich results
    with extracted page content — much better than simple snippets.
    USE THIS FIRST before DuckDuckGo for higher quality results.

    Args:
        query: Clear, descriptive search query (5-10 words).
        max_results: Number of results to return (default: 10).
    """
    try:
        client = _get_tavily_client()
        if not client:
            return ("Tavily API key not configured. "
                    "Use duckduckgo_search instead.")

        response = client.search(
            query=query,
            max_results=max_results,
            search_depth="advanced",
            include_answer=True,
            include_raw_content=True,
        )

        output_parts = []

        # Include Tavily's AI answer if available
        answer = response.get("answer")
        if answer:
            output_parts.append(
                f"**📋 Tavily AI Summary:**\n{answer}\n"
            )

        # Format each result with MORE content
        results = response.get("results", [])
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("url", "N/A")
            content = r.get("content", "No content")
            raw_content = r.get("raw_content", "")
            score = r.get("score", 0)
            # Use raw_content if available and longer
            best_content = raw_content if raw_content and len(raw_content) > len(content) else content
            output_parts.append(
                f"**[{i}] {title}** (score: {score:.2f})\n"
                f"URL: {url}\n"
                f"Content: {best_content[:2000]}\n"
            )

        if not output_parts:
            return (f"No Tavily results for '{query}'. "
                    "Try duckduckgo_search with shorter keywords.")

        return "\n---\n".join(output_parts)

    except Exception as e:
        return (f"Tavily search error: {str(e)}. "
                "Falling back: use duckduckgo_search instead.")


# ═════════════════════════════════════════════════════════════════════════════
#  DuckDuckGo Search (FREE — complement to Tavily)
# ═════════════════════════════════════════════════════════════════════════════


def _get_ddg():
    """Lazy import of DuckDuckGo search client."""
    from duckduckgo_search import DDGS
    return DDGS()


def _search_with_retry(func, max_retries: int = 3, **kwargs):
    """Execute a DuckDuckGo search with retry logic and exponential backoff."""
    last_error = None
    for attempt in range(max_retries):
        try:
            results = list(func(**kwargs))
            if results:
                return results
        except Exception as e:
            last_error = e
            if attempt < max_retries - 1:
                time.sleep(1.5 * (attempt + 1))  # 1.5s, 3s, 4.5s
    if last_error:
        raise last_error
    return []


@tool
def duckduckgo_search(query: str, max_results: int = 10) -> str:
    """
    Search the web using DuckDuckGo. Returns relevant results with titles, URLs, and snippets.
    FREE — no API key required. Use SHORT queries (2-5 words) for best results.

    Args:
        query: Short, specific search query (2-5 words ideal for best results).
        max_results: Number of results to return (default: 10).
    """
    try:
        ddg = _get_ddg()

        # Try French region first, then worldwide
        results = []
        for region in ["fr-fr", "wt-wt"]:
            try:
                results = _search_with_retry(
                    ddg.text,
                    max_retries=2,
                    keywords=query,
                    max_results=max_results,
                    region=region,
                    safesearch="moderate",
                )
                if results:
                    break
            except Exception:
                continue

        if not results:
            return f"No results found for '{query}'. Try shorter or different keywords (2-4 words)."

        output_parts = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("href", r.get("link", "N/A"))
            body = r.get("body", r.get("snippet", "No content"))
            output_parts.append(
                f"**[{i}] {title}**\n"
                f"URL: {url}\n"
                f"Snippet: {body}\n"
            )

        return "\n---\n".join(output_parts)

    except Exception as e:
        return f"Search error: {str(e)}. Try a shorter/simpler query (2-4 words)."


@tool
def duckduckgo_news_search(query: str, max_results: int = 8) -> str:
    """
    Search recent news using DuckDuckGo News. Good for finding current events and recent articles.
    FREE — no API key required.

    Args:
        query: News topic to search for (short, specific, 2-5 words).
        max_results: Number of news articles to return (default: 8).
    """
    try:
        ddg = _get_ddg()

        results = []
        for region in ["fr-fr", "wt-wt"]:
            try:
                results = _search_with_retry(
                    ddg.news,
                    max_retries=2,
                    keywords=query,
                    max_results=max_results,
                    region=region,
                    safesearch="moderate",
                )
                if results:
                    break
            except Exception:
                continue

        if not results:
            return f"No news found for '{query}'. Try broader keywords."

        output_parts = []
        for i, r in enumerate(results, 1):
            title = r.get("title", "No title")
            url = r.get("url", r.get("link", "N/A"))
            body = r.get("body", "No content")
            date = r.get("date", "Unknown date")
            source = r.get("source", "Unknown source")
            output_parts.append(
                f"**[{i}] {title}**\n"
                f"Source: {source} | Date: {date}\n"
                f"URL: {url}\n"
                f"Snippet: {body}\n"
            )

        return "\n---\n".join(output_parts)

    except Exception as e:
        return f"News search error: {str(e)}. Try simpler keywords."


@tool
def duckduckgo_search_with_sources(query: str, max_results: int = 8) -> str:
    """
    Search the web and return structured JSON results with source metadata.

    Args:
        query: Short search query.
        max_results: Number of results.

    Returns:
        JSON string with 'results' list of {title, url, snippet} objects.
    """
    try:
        ddg = _get_ddg()

        results = []
        for region in ["fr-fr", "wt-wt"]:
            try:
                results = _search_with_retry(
                    ddg.text,
                    max_retries=2,
                    keywords=query,
                    max_results=max_results,
                    region=region,
                    safesearch="moderate",
                )
                if results:
                    break
            except Exception:
                continue

        structured = {
            "query": query,
            "results": [
                {
                    "title": r.get("title", ""),
                    "url": r.get("href", r.get("link", "")),
                    "snippet": r.get("body", r.get("snippet", ""))[:500],
                }
                for r in results
            ],
        }
        return json.dumps(structured, ensure_ascii=False, indent=2)

    except Exception as e:
        return json.dumps({"query": query, "results": [], "error": str(e)})
