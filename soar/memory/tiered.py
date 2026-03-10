"""Tiered memory management: hot → warm → cold with summarize-and-evict.

Hot  (last 2 hours):  full detail, included in every agent context
Warm (last 7 days):   summarized by cheap model, included when relevant
Cold (older):         archived in SQLite, retrieved on explicit query only

Summarize-and-evict runs after every N agent cycles to prevent context bloat.
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, field

from soar.llm.provider import LLMProvider

logger = logging.getLogger(__name__)

# Tier thresholds in seconds
HOT_TTL = 2 * 3600       # 2 hours
WARM_TTL = 7 * 24 * 3600  # 7 days

# Eviction triggers
EVICTION_CYCLE_INTERVAL = 10  # run eviction every N agent cycles
MAX_HOT_ENTRIES = 50
MAX_WARM_ENTRIES = 200


@dataclass
class MemoryEntry:
    """A single memory entry with tier metadata."""
    key: str
    content: str
    summary: str = ""
    tier: str = "hot"        # hot | warm | cold
    created_at: float = 0.0  # unix timestamp
    last_accessed: float = 0.0
    access_count: int = 0
    agent_id: str = ""
    run_id: str = ""
    tags: list[str] = field(default_factory=list)

    @property
    def age_seconds(self) -> float:
        return time.time() - self.created_at


class TieredMemory:
    """Manages agent working memory with automatic tier demotion.

    Hot memory is full-detail context for current work.
    Warm memory is summarized for relevance-based retrieval.
    Cold memory is archived and only fetched on explicit query.
    """

    def __init__(self, provider: LLMProvider | None = None, model: str = ""):
        self.provider = provider
        self.model = model  # cheap model for summarization

        self._hot: dict[str, MemoryEntry] = {}
        self._warm: dict[str, MemoryEntry] = {}
        self._cold: dict[str, MemoryEntry] = {}

        self._cycle_count = 0

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    def store(
        self,
        key: str,
        content: str,
        agent_id: str = "",
        run_id: str = "",
        tags: list[str] | None = None,
    ):
        """Store a new entry in hot memory."""
        now = time.time()
        entry = MemoryEntry(
            key=key,
            content=content,
            tier="hot",
            created_at=now,
            last_accessed=now,
            agent_id=agent_id,
            run_id=run_id,
            tags=tags or [],
        )
        self._hot[key] = entry

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    def get_hot(self, agent_id: str = "", run_id: str = "") -> list[MemoryEntry]:
        """Get all hot entries, optionally filtered by agent/run."""
        entries = list(self._hot.values())
        if agent_id:
            entries = [e for e in entries if e.agent_id == agent_id or not e.agent_id]
        if run_id:
            entries = [e for e in entries if e.run_id == run_id or not e.run_id]
        for e in entries:
            e.last_accessed = time.time()
            e.access_count += 1
        return entries

    def get_warm(self, tags: list[str] | None = None) -> list[MemoryEntry]:
        """Get warm entries, optionally filtered by tags."""
        entries = list(self._warm.values())
        if tags:
            tag_set = set(tags)
            entries = [e for e in entries if tag_set & set(e.tags)]
        for e in entries:
            e.last_accessed = time.time()
            e.access_count += 1
        return entries

    def query_cold(self, keyword: str) -> list[MemoryEntry]:
        """Search cold memory by keyword in content or summary."""
        kw = keyword.lower()
        results = [
            e for e in self._cold.values()
            if kw in e.content.lower() or kw in e.summary.lower()
        ]
        for e in results:
            e.last_accessed = time.time()
            e.access_count += 1
        return results

    # ------------------------------------------------------------------
    # Context builder
    # ------------------------------------------------------------------

    def build_context(
        self,
        agent_id: str = "",
        run_id: str = "",
        max_hot_chars: int = 10000,
        max_warm_chars: int = 3000,
    ) -> str:
        """Build a context string from tiered memory for an agent prompt.

        Hot entries are included in full (up to limit).
        Warm entries use their summaries.
        Cold entries are not included — query explicitly.
        """
        parts = []

        # Hot
        hot_entries = self.get_hot(agent_id, run_id)
        if hot_entries:
            hot_text = "\n".join(f"- [{e.key}] {e.content}" for e in hot_entries)
            if len(hot_text) > max_hot_chars:
                hot_text = hot_text[:max_hot_chars] + "\n... (truncated)"
            parts.append(f"## Recent Context\n{hot_text}")

        # Warm
        warm_entries = self.get_warm()
        if warm_entries:
            warm_text = "\n".join(
                f"- [{e.key}] {e.summary or e.content[:100]}"
                for e in warm_entries[:20]
            )
            if len(warm_text) > max_warm_chars:
                warm_text = warm_text[:max_warm_chars] + "\n... (truncated)"
            parts.append(f"## Background Knowledge\n{warm_text}")

        return "\n\n".join(parts) if parts else ""

    # ------------------------------------------------------------------
    # Tier management
    # ------------------------------------------------------------------

    async def tick(self):
        """Called after each agent cycle. Runs eviction periodically."""
        self._cycle_count += 1
        if self._cycle_count % EVICTION_CYCLE_INTERVAL == 0:
            await self.evict()

    async def evict(self):
        """Demote entries based on age and capacity limits."""
        now = time.time()
        demoted_to_warm = 0
        demoted_to_cold = 0

        # Hot → Warm: entries older than HOT_TTL
        for key in list(self._hot.keys()):
            entry = self._hot[key]
            if entry.age_seconds > HOT_TTL:
                await self._demote_to_warm(entry)
                del self._hot[key]
                demoted_to_warm += 1

        # Capacity limit on hot
        if len(self._hot) > MAX_HOT_ENTRIES:
            # Evict least recently accessed
            sorted_hot = sorted(self._hot.values(), key=lambda e: e.last_accessed)
            to_evict = len(self._hot) - MAX_HOT_ENTRIES
            for entry in sorted_hot[:to_evict]:
                await self._demote_to_warm(entry)
                del self._hot[entry.key]
                demoted_to_warm += 1

        # Warm → Cold: entries older than WARM_TTL
        for key in list(self._warm.keys()):
            entry = self._warm[key]
            if entry.age_seconds > WARM_TTL:
                self._demote_to_cold(entry)
                del self._warm[key]
                demoted_to_cold += 1

        # Capacity limit on warm
        if len(self._warm) > MAX_WARM_ENTRIES:
            sorted_warm = sorted(self._warm.values(), key=lambda e: e.last_accessed)
            to_evict = len(self._warm) - MAX_WARM_ENTRIES
            for entry in sorted_warm[:to_evict]:
                self._demote_to_cold(entry)
                del self._warm[entry.key]
                demoted_to_cold += 1

        if demoted_to_warm or demoted_to_cold:
            logger.info(
                "Memory eviction: %d hot→warm, %d warm→cold (hot=%d, warm=%d, cold=%d)",
                demoted_to_warm, demoted_to_cold,
                len(self._hot), len(self._warm), len(self._cold),
            )

    async def _demote_to_warm(self, entry: MemoryEntry):
        """Summarize and move to warm tier."""
        entry.tier = "warm"
        if not entry.summary:
            entry.summary = await self._summarize(entry.content)
        self._warm[entry.key] = entry

    def _demote_to_cold(self, entry: MemoryEntry):
        """Move to cold tier (archive)."""
        entry.tier = "cold"
        self._cold[entry.key] = entry

    async def _summarize(self, text: str) -> str:
        """Summarize text using a cheap LLM, or fallback to truncation."""
        if self.provider and self.model and len(text) > 200:
            try:
                summary = await self.provider.complete_text(
                    model=self.model,
                    system="Summarize the following in 1-2 sentences. Be concise.",
                    user=text[:3000],
                    max_tokens=150,
                    temperature=0.3,
                )
                return summary.strip()
            except Exception as e:
                logger.debug("Summarization failed, using truncation: %s", e)

        # Fallback: first 200 chars
        return text[:200] + ("..." if len(text) > 200 else "")

    # ------------------------------------------------------------------
    # Stats
    # ------------------------------------------------------------------

    def stats(self) -> dict:
        return {
            "hot": len(self._hot),
            "warm": len(self._warm),
            "cold": len(self._cold),
            "total": len(self._hot) + len(self._warm) + len(self._cold),
            "cycle_count": self._cycle_count,
        }

    def clear(self):
        """Clear all tiers."""
        self._hot.clear()
        self._warm.clear()
        self._cold.clear()
        self._cycle_count = 0
