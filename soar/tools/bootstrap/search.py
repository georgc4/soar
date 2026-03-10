"""Web search tool — uses configurable search provider (Tavily, Serper, Brave)."""

from __future__ import annotations

import logging
import os
from typing import Any

import httpx

from soar.tools.base import BaseTool

logger = logging.getLogger(__name__)


class WebSearchTool(BaseTool):
    name = "web_search"
    description = "Search the web for information. Returns search results with titles, URLs, and snippets."
    parameters = {
        "query": {"type": "string", "description": "The search query"},
    }
    cost_per_use = 0.01

    async def execute(self, **kwargs: Any) -> dict:
        query = kwargs.get("query", "")
        if not query:
            return {"error": "query is required"}

        # Try providers in order of preference
        tavily_key = os.environ.get("SOAR_TAVILY_API_KEY") or os.environ.get("TAVILY_API_KEY")
        serper_key = os.environ.get("SOAR_SERPER_API_KEY") or os.environ.get("SERPER_API_KEY")
        brave_key = os.environ.get("SOAR_BRAVE_API_KEY") or os.environ.get("BRAVE_API_KEY")

        if tavily_key:
            return await _search_tavily(query, tavily_key)
        elif serper_key:
            return await _search_serper(query, serper_key)
        elif brave_key:
            return await _search_brave(query, brave_key)
        else:
            return {"error": "No search API key configured. Set TAVILY_API_KEY, SERPER_API_KEY, or BRAVE_API_KEY."}


async def _search_tavily(query: str, api_key: str) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://api.tavily.com/search",
            json={"query": query, "max_results": 5, "api_key": api_key},
        )
        resp.raise_for_status()
        data = resp.json()
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("content", "")[:300]}
            for r in data.get("results", [])
        ]
        return {"results": results, "query": query}


async def _search_serper(query: str, api_key: str) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.post(
            "https://google.serper.dev/search",
            json={"q": query, "num": 5},
            headers={"X-API-KEY": api_key},
        )
        resp.raise_for_status()
        data = resp.json()
        results = [
            {"title": r.get("title", ""), "url": r.get("link", ""), "snippet": r.get("snippet", "")[:300]}
            for r in data.get("organic", [])
        ]
        return {"results": results, "query": query}


async def _search_brave(query: str, api_key: str) -> dict:
    async with httpx.AsyncClient(timeout=30) as client:
        resp = await client.get(
            "https://api.search.brave.com/res/v1/web/search",
            params={"q": query, "count": 5},
            headers={"X-Subscription-Token": api_key, "Accept": "application/json"},
        )
        resp.raise_for_status()
        data = resp.json()
        results = [
            {"title": r.get("title", ""), "url": r.get("url", ""), "snippet": r.get("description", "")[:300]}
            for r in data.get("web", {}).get("results", [])
        ]
        return {"results": results, "query": query}
