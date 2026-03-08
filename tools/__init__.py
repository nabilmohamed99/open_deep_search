"""
Tools package — search, scrape, index, retrieve.
Combines Tavily (premium) + DuckDuckGo (free) for maximum coverage.
"""

from tools.web_search import (  # noqa: F401
    duckduckgo_search,
    duckduckgo_news_search,
    tavily_search,
)
from tools.web_scraper import web_scraper  # noqa: F401
from tools.document_retriever import document_retriever  # noqa: F401

# Tool groups for subagents — Tavily FIRST (premium), DuckDuckGo as complement
WEB_TOOLS = [tavily_search, duckduckgo_search, duckduckgo_news_search, web_scraper]
DOC_TOOLS = [document_retriever, tavily_search, duckduckgo_search]
ALL_TOOLS = [tavily_search, duckduckgo_search, duckduckgo_news_search, web_scraper, document_retriever]
