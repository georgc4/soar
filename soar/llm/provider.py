"""LiteLLM-based provider wrapper. Model-agnostic LLM interface."""

from __future__ import annotations

import asyncio
import json
import logging
import re
from dataclasses import dataclass, field
from typing import Any

import litellm
from dotenv import load_dotenv
from pathlib import Path

# Load .env from project root so ANTHROPIC_API_KEY is available to LiteLLM
_env_path = Path(__file__).resolve().parent.parent.parent / ".env"
if _env_path.exists():
    load_dotenv(_env_path, override=True)

from soar.models import TransientError

logger = logging.getLogger(__name__)

# Suppress litellm's verbose logging
litellm.suppress_debug_info = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)
logging.getLogger("litellm").setLevel(logging.WARNING)

MAX_RETRIES = 3
RETRY_DELAYS = [5, 15, 30]


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = ""  # "end_turn" | "tool_use" | "max_tokens"
    model: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost: float = 0.0


@dataclass
class ToolCall:
    id: str = ""
    name: str = ""
    arguments: dict = field(default_factory=dict)


class LLMProvider:
    """Model-agnostic LLM interface via LiteLLM.

    Handles retries, cost tracking, and format normalization across providers.
    """

    def __init__(self, timeout: int = 120):
        self.timeout = timeout
        self.total_cost: float = 0.0
        self.total_input_tokens: int = 0
        self.total_output_tokens: int = 0
        self._call_count: int = 0

    async def complete(
        self,
        model: str,
        messages: list[dict],
        tools: list[dict] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> LLMResponse:
        """Send a completion request to any LLM via LiteLLM.

        Args:
            model: LiteLLM model string, e.g. "anthropic/claude-sonnet-4-20250514"
            messages: OpenAI-format messages
            tools: OpenAI-format tool definitions (optional)
            max_tokens: Max output tokens
            temperature: Sampling temperature

        Returns:
            Normalized LLMResponse with content and/or tool_calls
        """
        kwargs: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "timeout": self.timeout,
        }
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = "auto"

        response = await self._call_with_retry(kwargs)
        return self._normalize_response(response, model)

    async def complete_text(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int = 4096,
        temperature: float = 0.7,
    ) -> str:
        """Simple text completion. Returns just the text content."""
        messages = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append({"role": "user", "content": user})
        resp = await self.complete(model, messages, max_tokens=max_tokens, temperature=temperature)
        return resp.content

    async def complete_json(
        self,
        model: str,
        system: str,
        user: str,
        max_tokens: int = 4096,
        temperature: float = 0.5,
    ) -> dict | list:
        """Completion that extracts JSON from the response."""
        text = await self.complete_text(model, system, user, max_tokens, temperature)
        return extract_json(text)

    async def _call_with_retry(self, kwargs: dict) -> Any:
        """Retry on rate limits with exponential backoff."""
        last_err = None
        for attempt in range(MAX_RETRIES):
            try:
                self._call_count += 1
                return await litellm.acompletion(**kwargs)
            except (
                litellm.RateLimitError,
                litellm.ServiceUnavailableError,
                litellm.Timeout,
            ) as e:
                last_err = e
                if attempt < MAX_RETRIES - 1:
                    delay = RETRY_DELAYS[attempt]
                    logger.warning(
                        "LLM call failed (attempt %d/%d): %s. Retrying in %ds...",
                        attempt + 1, MAX_RETRIES, type(e).__name__, delay,
                    )
                    await asyncio.sleep(delay)
            except litellm.AuthenticationError as e:
                raise TransientError(f"Authentication failed: {e}") from e
        raise TransientError(f"LLM call failed after {MAX_RETRIES} retries: {last_err}")

    def _normalize_response(self, response: Any, model: str) -> LLMResponse:
        """Convert LiteLLM response to normalized LLMResponse."""
        choice = response.choices[0]
        message = choice.message

        # Extract text content
        content = message.content or ""

        # Extract tool calls
        tool_calls = []
        if message.tool_calls:
            for tc in message.tool_calls:
                args = tc.function.arguments
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        args = {"raw": args}
                tool_calls.append(ToolCall(
                    id=tc.id,
                    name=tc.function.name,
                    arguments=args,
                ))

        # Determine stop reason
        finish_reason = choice.finish_reason or ""
        if tool_calls:
            stop_reason = "tool_use"
        elif finish_reason in ("stop", "end_turn"):
            stop_reason = "end_turn"
        else:
            stop_reason = finish_reason

        # Cost tracking
        usage = response.usage
        input_tokens = usage.prompt_tokens if usage else 0
        output_tokens = usage.completion_tokens if usage else 0
        cost = litellm.completion_cost(completion_response=response) if usage else 0.0

        self.total_cost += cost
        self.total_input_tokens += input_tokens
        self.total_output_tokens += output_tokens

        return LLMResponse(
            content=content,
            tool_calls=tool_calls,
            stop_reason=stop_reason,
            model=model,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            cost=cost,
        )


# ---------------------------------------------------------------------------
# JSON extraction (from Hive, battle-tested)
# ---------------------------------------------------------------------------


def extract_json(text: str) -> dict | list:
    """Extract JSON from LLM text that may contain markdown fences or prose."""
    # Try code fence first
    fence = re.search(r"```(?:json)?\s*\n?(.*?)\n?```", text, re.DOTALL)
    if fence:
        return json.loads(fence.group(1).strip())

    # Try raw JSON
    text = text.strip()
    if text.startswith(("{", "[")):
        return json.loads(text)

    # Find first { or [
    for i, ch in enumerate(text):
        if ch in ("{", "["):
            try:
                return json.loads(text[i:])
            except json.JSONDecodeError:
                pass

    raise ValueError(f"Could not extract JSON from LLM response: {text[:200]}")
