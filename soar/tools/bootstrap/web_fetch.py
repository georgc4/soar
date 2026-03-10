"""Web fetch tool — fetches and extracts text content from URLs (HTML + PDF)."""

from __future__ import annotations

import logging
import re
import tempfile
from pathlib import Path
from typing import Any

import httpx

from soar.tools.base import BaseTool

logger = logging.getLogger(__name__)

# Tags whose content we want to strip entirely
_STRIP_TAGS = re.compile(
    r"<(script|style|noscript|svg|iframe)[^>]*>.*?</\1>",
    re.DOTALL | re.IGNORECASE,
)
_TAG_RE = re.compile(r"<[^>]+>")
_WS_RE = re.compile(r"\n{3,}")


def _html_to_text(html: str, max_chars: int = 20000) -> str:
    """Cheap HTML→text: strip scripts/styles, remove tags, collapse whitespace."""
    text = _STRIP_TAGS.sub("", html)
    text = _TAG_RE.sub("\n", text)
    text = _WS_RE.sub("\n\n", text)
    text = text.strip()
    if len(text) > max_chars:
        text = text[:max_chars] + "\n\n[...truncated]"
    return text


def _pdf_to_text(pdf_bytes: bytes, max_chars: int = 20000) -> str:
    """Extract text from PDF bytes using PyMuPDF."""
    try:
        import pymupdf
    except ImportError:
        return "[PDF extraction unavailable — install pymupdf]"

    try:
        with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as f:
            f.write(pdf_bytes)
            tmp_path = f.name

        doc = pymupdf.open(tmp_path)
        pages = []
        total_chars = 0
        for page in doc:
            page_text = page.get_text()
            pages.append(page_text)
            total_chars += len(page_text)
            if total_chars > max_chars:
                break
        doc.close()
        Path(tmp_path).unlink(missing_ok=True)

        text = "\n\n".join(pages).strip()
        if len(text) > max_chars:
            text = text[:max_chars] + "\n\n[...truncated]"
        return text
    except Exception as e:
        return f"[PDF extraction failed: {e}]"


class WebFetchTool(BaseTool):
    name = "web_fetch"
    description = (
        "Fetch a web page or PDF URL and extract its text content. "
        "Use this after web_search to read full page content from a URL. "
        "Supports HTML pages and PDF documents. Returns plain text."
    )
    parameters = {
        "url": {"type": "string", "description": "The URL to fetch"},
        "max_chars": {
            "type": "integer",
            "description": "Max characters to return (default: 20000)",
            "default": 20000,
        },
    }
    cost_per_use = 0.0

    async def execute(self, **kwargs: Any) -> dict:
        url = kwargs.get("url", "").strip()
        max_chars = kwargs.get("max_chars", 20000)
        if not url:
            return {"error": "url is required"}

        if not url.startswith(("http://", "https://")):
            url = "https://" + url

        headers = {
            "User-Agent": "Mozilla/5.0 (compatible; SOAR-Agent/1.0)",
            "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,application/pdf,*/*;q=0.8",
        }

        try:
            async with httpx.AsyncClient(
                timeout=30, follow_redirects=True, max_redirects=5
            ) as client:
                resp = await client.get(url, headers=headers)
                resp.raise_for_status()

                content_type = resp.headers.get("content-type", "")

                if "pdf" in content_type or url.lower().endswith(".pdf"):
                    text = _pdf_to_text(resp.content, max_chars)
                elif "text/html" in content_type or "xhtml" in content_type:
                    text = _html_to_text(resp.text, max_chars)
                elif "text/" in content_type or "json" in content_type or "xml" in content_type:
                    text = resp.text[:max_chars]
                else:
                    return {
                        "error": f"Unsupported content type: {content_type}",
                        "url": url,
                    }

                return {
                    "url": str(resp.url),
                    "status": resp.status_code,
                    "content": text,
                    "content_length": len(text),
                }

        except httpx.HTTPStatusError as e:
            return {"error": f"HTTP {e.response.status_code}: {e.response.reason_phrase}", "url": url}
        except httpx.TimeoutException:
            return {"error": "Request timed out (30s)", "url": url}
        except Exception as e:
            return {"error": f"Fetch failed: {e}", "url": url}
