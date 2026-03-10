"""Model-agnostic tool-use execution loop.

This is the core agent loop: send messages to an LLM, execute any tool calls,
feed results back, repeat until the LLM produces a final text response.
"""

from __future__ import annotations

import logging
from typing import Any

from soar.llm.provider import LLMProvider, LLMResponse
from soar.models import TransientError
from soar.tools.base import BaseTool

logger = logging.getLogger(__name__)

MAX_ITERATIONS = 30


async def tool_use_loop(
    provider: LLMProvider,
    model: str,
    messages: list[dict],
    tools: list[BaseTool],
    max_iterations: int = MAX_ITERATIONS,
    on_tool_call: Any = None,
    on_llm_response: Any = None,
) -> ToolLoopResult:
    """Run a tool-use conversation loop until the LLM produces a final answer.

    Args:
        provider: LLM provider instance
        model: Model identifier (LiteLLM format)
        messages: Initial messages (system + user)
        tools: Available tools for this agent
        max_iterations: Safety limit on loop iterations
        on_tool_call: Optional async callback(tool_name, tool_args, tool_result)
                      for monitoring/logging
        on_llm_response: Optional async callback(LLMResponse) for tracing

    Returns:
        ToolLoopResult with final content and execution metadata
    """
    tools_by_name = {t.name: t for t in tools}
    tool_schemas = [t.to_openai_schema() for t in tools] if tools else None

    total_cost = 0.0
    total_input_tokens = 0
    total_output_tokens = 0
    tool_calls_made = 0

    for iteration in range(max_iterations):
        response = await provider.complete(
            model=model,
            messages=messages,
            tools=tool_schemas,
        )

        total_cost += response.cost
        total_input_tokens += response.input_tokens
        total_output_tokens += response.output_tokens

        if on_llm_response:
            await on_llm_response(response)

        # If there's text content, add it to messages
        if response.content:
            # If no tool calls, this is the final answer
            if not response.tool_calls:
                return ToolLoopResult(
                    content=response.content,
                    cost=total_cost,
                    input_tokens=total_input_tokens,
                    output_tokens=total_output_tokens,
                    tool_calls_made=tool_calls_made,
                    iterations=iteration + 1,
                )

        # Process tool calls
        if response.tool_calls:
            # Add assistant message with tool calls
            assistant_msg: dict[str, Any] = {"role": "assistant", "content": response.content or None}
            assistant_msg["tool_calls"] = [
                {
                    "id": tc.id,
                    "type": "function",
                    "function": {"name": tc.name, "arguments": _serialize_args(tc.arguments)},
                }
                for tc in response.tool_calls
            ]
            messages.append(assistant_msg)

            # Execute each tool call
            for tc in response.tool_calls:
                tool = tools_by_name.get(tc.name)
                if tool is None:
                    result = {"error": f"Unknown tool: {tc.name}"}
                else:
                    try:
                        result = await tool.execute(**tc.arguments)
                        tool_calls_made += 1
                    except Exception as e:
                        logger.warning("Tool '%s' raised %s: %s", tc.name, type(e).__name__, e)
                        result = {"error": f"{type(e).__name__}: {e}"}

                if on_tool_call:
                    await on_tool_call(tc.name, tc.arguments, result)

                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": _format_tool_result(result),
                })
        elif response.stop_reason == "end_turn":
            # No tool calls, no content — shouldn't happen but handle gracefully
            return ToolLoopResult(
                content="",
                cost=total_cost,
                input_tokens=total_input_tokens,
                output_tokens=total_output_tokens,
                tool_calls_made=tool_calls_made,
                iterations=iteration + 1,
            )

    raise TransientError(f"Tool-use loop exceeded {max_iterations} iterations")


class ToolLoopResult:
    """Result of a tool-use loop execution."""

    __slots__ = ("content", "cost", "input_tokens", "output_tokens", "tool_calls_made", "iterations")

    def __init__(
        self,
        content: str,
        cost: float = 0.0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        tool_calls_made: int = 0,
        iterations: int = 0,
    ):
        self.content = content
        self.cost = cost
        self.input_tokens = input_tokens
        self.output_tokens = output_tokens
        self.tool_calls_made = tool_calls_made
        self.iterations = iterations


def _serialize_args(args: dict) -> str:
    """Serialize tool call arguments to JSON string."""
    import json
    return json.dumps(args)


def _format_tool_result(result: Any) -> str:
    """Format tool result as string for the LLM."""
    import json
    if isinstance(result, str):
        return result
    try:
        return json.dumps(result, default=str)
    except (TypeError, ValueError):
        return str(result)
