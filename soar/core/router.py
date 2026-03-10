"""Model router v1: task-type classification with depth fallback."""

from __future__ import annotations

import logging
import re

from soar.config import Settings
from soar.models import TaskType

logger = logging.getLogger(__name__)

# Keyword patterns for cheap task-type classification
_TASK_TYPE_KEYWORDS: dict[TaskType, list[str]] = {
    TaskType.GOAL_DECOMPOSITION: [
        "plan", "decompose", "break down", "strategy", "organize", "coordinate",
        "figure out", "decide", "prioritize",
    ],
    TaskType.CODE_GENERATION: [
        "code", "implement", "program", "script", "function", "class", "module",
        "debug", "fix bug", "refactor", "build",
    ],
    TaskType.WEB_SEARCH: [
        "search", "find", "look up", "google", "research online", "browse",
    ],
    TaskType.SYNTHESIS: [
        "synthesize", "combine", "merge", "summarize findings", "compile",
        "aggregate", "consolidate",
    ],
    TaskType.SIMPLE_EXTRACTION: [
        "extract", "parse", "get the", "pull out", "read from", "fetch data",
    ],
    TaskType.PROSE_WRITING: [
        "write", "draft", "compose", "article", "blog", "essay", "copy",
        "newsletter", "email copy",
    ],
    TaskType.DATA_ANALYSIS: [
        "analyze", "chart", "graph", "statistics", "data", "visualize",
        "backtest", "metric",
    ],
    TaskType.RESEARCH: [
        "research", "literature", "review", "survey", "evaluate options",
        "compare", "investigate",
    ],
}

# Map task types to model tiers
_TASK_TYPE_TO_TIER: dict[TaskType, str] = {
    TaskType.GOAL_DECOMPOSITION: "strategic",
    TaskType.CODE_GENERATION: "coordination",
    TaskType.WEB_SEARCH: "execution",
    TaskType.SYNTHESIS: "coordination",
    TaskType.SIMPLE_EXTRACTION: "execution",
    TaskType.PROSE_WRITING: "coordination",
    TaskType.DATA_ANALYSIS: "coordination",
    TaskType.RESEARCH: "coordination",
}

# Depth-based fallback
_DEPTH_TO_TIER: dict[int, str] = {
    0: "strategic",
    1: "coordination",
    2: "execution",
}


class ModelRouter:
    """Routes agents to appropriate models based on task type and depth."""

    def __init__(self, settings: Settings):
        self._tiers = {
            "strategic": settings.model_strategic,
            "coordination": settings.model_coordination,
            "execution": settings.model_execution,
        }

    def route(self, goal: str, depth: int) -> str:
        """Determine the model for an agent given its goal and depth.

        1. Classify goal → task type via keyword matching
        2. Map task type → model tier
        3. Fall back to depth-based tier if no match
        """
        task_type = classify_task_type(goal)
        if task_type:
            tier = _TASK_TYPE_TO_TIER[task_type]
            logger.debug("Routed goal to %s (task_type=%s): %.60s", tier, task_type.value, goal)
        else:
            tier = _DEPTH_TO_TIER.get(depth, "execution")
            logger.debug("Routed goal to %s (depth fallback, depth=%d): %.60s", tier, depth, goal)
        return self._tiers[tier]

    def get_model(self, tier: str) -> str:
        """Get model ID for a tier name."""
        return self._tiers.get(tier, self._tiers["execution"])

    def get_cheaper_model(self, current_model: str) -> str | None:
        """Return next cheaper model, or None if already cheapest."""
        tier_order = ["strategic", "coordination", "execution"]
        for i, tier in enumerate(tier_order):
            if self._tiers[tier] == current_model and i < len(tier_order) - 1:
                return self._tiers[tier_order[i + 1]]
        return None


def classify_task_type(goal: str) -> TaskType | None:
    """Classify a goal string into a TaskType via keyword matching.

    Returns None if no confident match (caller should use depth fallback).
    """
    goal_lower = goal.lower()
    scores: dict[TaskType, float] = {}

    for task_type, keywords in _TASK_TYPE_KEYWORDS.items():
        score = 0.0
        for kw in keywords:
            if kw in goal_lower:
                # Longer keyword matches are more specific
                score += len(kw.split())
        if score > 0:
            scores[task_type] = score

    if not scores:
        return None

    best = max(scores, key=scores.get)
    # Only return if we have a reasonably confident match
    if scores[best] >= 1.0:
        return best
    return None
