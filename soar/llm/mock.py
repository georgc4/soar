"""Mock LLM provider for dry-run testing without API calls.

Simulates realistic agent behavior: goal decomposition, tool calls,
final answers. Useful for testing the full pipeline without spending
API credits.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass, field

from soar.llm.provider import LLMProvider, LLMResponse, ToolCall
from soar.models import TransientError


class MockProvider(LLMProvider):
    """Drop-in replacement for LLMProvider that returns canned responses.

    Simulates a multi-turn tool-use conversation:
    - Turn 1: If tools include 'spawn', spawn 2 sub-agents
    - Turn 2: If tools include 'observe', observe the sub-agents
    - Turn 3+: Return a final text answer

    The mock tracks costs as if using Haiku pricing for realistic metrics.
    """

    HAIKU_INPUT_COST = 0.80 / 1_000_000   # per token
    HAIKU_OUTPUT_COST = 4.00 / 1_000_000

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self._turn_count: dict[str, int] = {}  # conversation_id -> turn count
        self._spawned_ids: list[str] = []

    async def complete(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Return mock responses that exercise the full agent pipeline."""
        conv_id = self._conversation_id(messages)
        turn = self._turn_count.get(conv_id, 0)
        self._turn_count[conv_id] = turn + 1

        # Simulate token counts
        input_tokens = sum(len(str(m.get("content", "")).split()) * 2 for m in messages)
        output_tokens = random.randint(50, 200)
        cost = (input_tokens * self.HAIKU_INPUT_COST) + (output_tokens * self.HAIKU_OUTPUT_COST)

        self.total_cost += cost
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens
        self._call_count += 1

        tool_names = {t["function"]["name"] for t in (tools or [])} if tools else set()

        # Root agent turn 0: spawn sub-agents
        if turn == 0 and "spawn" in tool_names:
            return self._spawn_response(messages, input_tokens, output_tokens, cost, model)

        # Root agent turn 1: observe sub-agents (if we spawned any)
        if turn == 1 and "observe" in tool_names and self._spawned_ids:
            return self._observe_response(input_tokens, output_tokens, cost, model)

        # All other turns: return final answer
        goal = self._extract_goal(messages)
        return LLMResponse(
            content=self._generate_answer(goal),
            tool_calls=[],
            stop_reason="end_turn",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )

    async def complete_text(self, model: str, system: str, user: str,
                            max_tokens: int = 4096, temperature: float = 0.7) -> str:
        """Mock text completion."""
        self._call_count += 1
        tokens = len(user.split()) * 2
        cost = tokens * self.HAIKU_INPUT_COST + 100 * self.HAIKU_OUTPUT_COST
        self.total_cost += cost
        self.total_input_tokens += tokens
        self.total_output_tokens += 100

        if "summarize" in system.lower():
            return f"Summary: {user[:150]}"
        if "reflect" in system.lower() or "analyz" in system.lower():
            return json.dumps([
                "The agent hierarchy was efficient for this task type.",
                "Cost was within budget constraints.",
                "Sub-agent coordination worked as expected.",
            ])
        return f"Mock response to: {user[:100]}"

    async def complete_json(self, model: str, system: str, user: str,
                            max_tokens: int = 4096, temperature: float = 0.5) -> dict | list:
        """Mock JSON completion."""
        text = await self.complete_text(model, system, user, max_tokens, temperature)
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            return {"mock": True, "response": text[:200]}

    # ------------------------------------------------------------------
    # Response builders
    # ------------------------------------------------------------------

    def _spawn_response(self, messages, input_tokens, output_tokens, cost, model) -> LLMResponse:
        """Simulate spawning 2 sub-agents."""
        goal = self._extract_goal(messages)
        id1 = f"tc_{random.randint(1000,9999)}"
        id2 = f"tc_{random.randint(1000,9999)}"

        return LLMResponse(
            content="I'll decompose this goal into sub-tasks and spawn specialist agents.",
            tool_calls=[
                ToolCall(
                    id=id1,
                    name="spawn",
                    arguments={
                        "role": "researcher",
                        "goal": f"Research options for: {goal[:80]}",
                        "budget": 2.0,
                    },
                ),
                ToolCall(
                    id=id2,
                    name="spawn",
                    arguments={
                        "role": "executor",
                        "goal": f"Execute the plan for: {goal[:80]}",
                        "budget": 2.0,
                    },
                ),
            ],
            stop_reason="tool_use",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )

    def _observe_response(self, input_tokens, output_tokens, cost, model) -> LLMResponse:
        """Simulate observing first spawned agent."""
        agent_id = self._spawned_ids[0] if self._spawned_ids else "unknown"
        tc_id = f"tc_{random.randint(1000,9999)}"

        return LLMResponse(
            content="Let me check on the sub-agents.",
            tool_calls=[
                ToolCall(
                    id=tc_id,
                    name="observe",
                    arguments={"agent_id": agent_id},
                ),
            ],
            stop_reason="tool_use",
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )

    def _generate_answer(self, goal: str) -> str:
        """Generate a plausible mock answer for a goal."""
        return (
            f"## Task Complete\n\n"
            f"Goal: {goal}\n\n"
            f"After analyzing the requirements and coordinating with sub-agents, "
            f"here are the results:\n\n"
            f"1. Research phase identified 3 viable approaches\n"
            f"2. The recommended approach was selected based on cost-effectiveness\n"
            f"3. Implementation was completed within budget\n\n"
            f"Total cost stayed within allocated budget. "
            f"All sub-agents completed their assigned tasks successfully."
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _conversation_id(self, messages: list[dict]) -> str:
        """Derive a conversation ID from the system message."""
        for m in messages:
            if m.get("role") == "system":
                return str(hash(m.get("content", "")[:100]))
        return "default"

    def _extract_goal(self, messages: list[dict]) -> str:
        """Extract the goal from the user message."""
        for m in messages:
            if m.get("role") == "user":
                return m.get("content", "")[:200]
        return "unknown goal"

    def track_spawn(self, agent_id: str):
        """Called by the test harness when a spawn actually happens."""
        self._spawned_ids.append(agent_id)
