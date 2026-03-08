"""
Tools package — search, scrape, index, retrieve, think.
Combines Tavily (premium) + DuckDuckGo (free) + think_tool for maximum quality.
"""

from tools.web_search import (  # noqa: F401
    duckduckgo_search,
    duckduckgo_news_search,
    tavily_search,
)
from tools.web_scraper import web_scraper  # noqa: F401
from tools.document_retriever import document_retriever  # noqa: F401
from tools.think_tool import think  # noqa: F401

# Tool groups for subagents — think_tool FIRST, then Tavily (premium), DuckDuckGo
WEB_TOOLS = [think, tavily_search, duckduckgo_search, duckduckgo_news_search, web_scraper]
DOC_TOOLS = [think, document_retriever, tavily_search, duckduckgo_search]
ALL_TOOLS = [think, tavily_search, duckduckgo_search, duckduckgo_news_search, web_scraper, document_retriever]
