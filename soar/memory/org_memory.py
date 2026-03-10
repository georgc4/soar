"""Organizational memory: stores and retrieves agent topologies indexed by goal similarity.

This is the biggest novel contribution. No existing system remembers
organizational topology indexed by goal similarity for runtime retrieval.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone

import numpy as np

from soar.llm.provider import LLMProvider
from soar.memory.store import MemoryStore
from soar.models import OrgSnapshot, RunOutcome

logger = logging.getLogger(__name__)

# Similarity threshold for suggesting a past topology
SIMILARITY_THRESHOLD = 0.80


class OrgMemory:
    """Stores and retrieves organizational topologies indexed by goal embedding.

    After each run: snapshot the topology, embed the goal, store.
    Before each run: embed the new goal, find similar past runs, suggest topology.
    """

    def __init__(self, store: MemoryStore, provider: LLMProvider, embed_model: str = ""):
        self.store = store
        self.provider = provider
        # Use a cheap model for embeddings. If empty, we'll use a simple hash-based approach.
        self.embed_model = embed_model
        self._cache: dict[str, np.ndarray] = {}  # goal -> embedding cache

    async def save_snapshot(
        self,
        goal: str,
        topology: dict,
        tools_synthesized: list[str],
        tools_reused: list[str],
        outcome: RunOutcome,
        reflections: list[str],
    ) -> str:
        """Save an org snapshot after a run completes."""
        embedding = await self._embed(goal)
        snapshot = OrgSnapshot(
            goal_description=goal,
            goal_embedding=embedding.tolist() if embedding is not None else [],
            topology=topology,
            tools_synthesized=tools_synthesized,
            tools_reused=tools_reused,
            outcome=outcome,
            reflections=reflections,
        )

        self.store.save_snapshot(
            snapshot_id=snapshot.snapshot_id,
            goal=goal,
            embedding=embedding.tobytes() if embedding is not None else None,
            topology=topology,
            tools_synthesized=tools_synthesized,
            tools_reused=tools_reused,
            outcome=outcome.model_dump(),
            reflections=reflections,
            created_at=snapshot.created_at.isoformat(),
        )

        logger.info(
            "Saved org snapshot %s for goal: %.60s (success=%s, cost=$%.2f)",
            snapshot.snapshot_id, goal, outcome.success, outcome.total_cost,
        )
        return snapshot.snapshot_id

    async def retrieve_similar(self, goal: str, top_k: int = 3) -> list[dict]:
        """Find past org snapshots similar to the given goal.

        Returns list of {snapshot, similarity} dicts, sorted by similarity desc.
        """
        query_embedding = await self._embed(goal)
        if query_embedding is None:
            return []

        snapshots = self.store.get_all_snapshots()
        if not snapshots:
            return []

        results = []
        for snap in snapshots:
            stored_embedding = snap.get("goal_embedding")
            if stored_embedding is None:
                continue

            # Deserialize embedding
            try:
                if isinstance(stored_embedding, bytes):
                    stored_vec = np.frombuffer(stored_embedding, dtype=np.float64)
                elif isinstance(stored_embedding, list):
                    stored_vec = np.array(stored_embedding)
                else:
                    continue
            except Exception:
                continue

            if stored_vec.shape != query_embedding.shape:
                continue

            sim = _cosine_similarity(query_embedding, stored_vec)
            if sim >= SIMILARITY_THRESHOLD:
                results.append({"snapshot": snap, "similarity": float(sim)})

        results.sort(key=lambda x: x["similarity"], reverse=True)
        return results[:top_k]

    async def suggest_topology(self, goal: str) -> str | None:
        """Generate a topology suggestion prompt for the root agent.

        Returns a string to inject into the root agent's system prompt,
        or None if no similar past run exists.
        """
        similar = await self.retrieve_similar(goal, top_k=1)
        if not similar:
            return None

        best = similar[0]
        snap = best["snapshot"]
        sim = best["similarity"]

        topology = snap.get("topology", {})
        outcome = snap.get("outcome", {})
        reflections = snap.get("reflections", [])

        suggestion = (
            f"\n## Organizational Memory\n"
            f"A similar goal was previously executed (similarity: {sim:.0%}):\n"
            f"- Goal: \"{snap.get('goal_description', '')}\"\n"
            f"- Outcome: {'success' if outcome.get('success') else 'failure'}, "
            f"cost: ${outcome.get('total_cost', 0):.2f}, "
            f"agents: {outcome.get('agents_spawned', 0)}\n"
            f"- Topology used:\n```json\n{json.dumps(_simplify_topology(topology), indent=2)}\n```\n"
        )

        if reflections:
            suggestion += f"- Reflections: {'; '.join(reflections[:3])}\n"

        if snap.get("tools_synthesized"):
            suggestion += f"- Tools synthesized: {', '.join(snap['tools_synthesized'])}\n"

        suggestion += (
            f"\nYou may adopt this topology or adapt it based on the current goal. "
            f"You are not required to follow it exactly.\n"
        )

        logger.info(
            "Suggesting topology from snapshot %s (similarity=%.2f)",
            snap.get("snapshot_id"), sim,
        )
        return suggestion

    async def generate_reflections(self, goal: str, topology: dict, outcome: RunOutcome) -> list[str]:
        """Use LLM to generate reflections on what worked and what didn't."""
        system = (
            "You are analyzing the results of an autonomous agent run. "
            "Generate 2-4 concise reflections about what worked, what didn't, "
            "and what should be done differently next time. "
            "Be specific and actionable. Return a JSON array of strings."
        )
        user = (
            f"Goal: {goal}\n"
            f"Outcome: {'success' if outcome.success else 'failure'}\n"
            f"Cost: ${outcome.total_cost:.2f}\n"
            f"Agents spawned: {outcome.agents_spawned}\n"
            f"Tasks completed: {outcome.tasks_completed}, failed: {outcome.tasks_failed}\n"
            f"Topology:\n{json.dumps(_simplify_topology(topology), indent=2)}"
        )

        try:
            result = await self.provider.complete_json(
                model=self.provider._tiers.get("execution", "anthropic/claude-haiku-4-5-20251001")
                if hasattr(self.provider, "_tiers") else "anthropic/claude-haiku-4-5-20251001",
                system=system, user=user,
            )
            if isinstance(result, list):
                return [str(r) for r in result[:5]]
        except Exception as e:
            logger.warning("Failed to generate reflections: %s", e)

        # Fallback: basic reflections without LLM
        reflections = []
        if outcome.success:
            reflections.append(f"Goal completed successfully with {outcome.agents_spawned} agents and ${outcome.total_cost:.2f} cost.")
        else:
            reflections.append(f"Goal failed. {outcome.tasks_failed} tasks failed out of {outcome.tasks_completed + outcome.tasks_failed}.")
        if outcome.total_cost > 10:
            reflections.append("High cost run — consider using fewer agents or cheaper models.")
        return reflections

    # ------------------------------------------------------------------
    # Embedding
    # ------------------------------------------------------------------

    async def _embed(self, text: str) -> np.ndarray | None:
        """Generate an embedding for a goal string.

        Uses LiteLLM embedding if a model is configured, otherwise falls
        back to a simple bag-of-words hash (works for basic similarity).
        """
        if text in self._cache:
            return self._cache[text]

        if self.embed_model:
            try:
                import litellm
                response = await litellm.aembedding(model=self.embed_model, input=[text])
                vec = np.array(response.data[0]["embedding"])
                self._cache[text] = vec
                return vec
            except Exception as e:
                logger.warning("Embedding failed, falling back to hash: %s", e)

        # Fallback: simple bag-of-words vector (cheap, no API needed)
        vec = _bow_embed(text)
        self._cache[text] = vec
        return vec


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Compute cosine similarity between two vectors."""
    dot = np.dot(a, b)
    norm_a = np.linalg.norm(a)
    norm_b = np.linalg.norm(b)
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return float(dot / (norm_a * norm_b))


def _bow_embed(text: str, dim: int = 256) -> np.ndarray:
    """Simple bag-of-words embedding using hash trick. No API needed."""
    vec = np.zeros(dim)
    words = text.lower().split()
    for word in words:
        # Hash each word to a dimension
        idx = hash(word) % dim
        vec[idx] += 1.0
    # Normalize
    norm = np.linalg.norm(vec)
    if norm > 0:
        vec /= norm
    return vec


def _simplify_topology(topology: dict) -> dict:
    """Simplify topology for display — remove verbose fields."""
    if not topology:
        return {}

    simplified = {"role": topology.get("role", "unknown")}
    if "model_tier" in topology:
        simplified["model_tier"] = topology["model_tier"]
    if "tools" in topology:
        simplified["tools"] = topology["tools"]
    if "children" in topology:
        simplified["children"] = [_simplify_topology(c) for c in topology["children"]]
    return simplified
