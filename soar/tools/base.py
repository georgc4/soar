"""Base tool interface for SOAR. All tools (bootstrap and synthesized) implement this."""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from typing import Any

logger = logging.getLogger(__name__)


class BaseTool(ABC):
    name: str = ""
    description: str = ""
    parameters: dict = {}  # JSON Schema for tool inputs
    cost_per_use: float = 0.0

    @abstractmethod
    async def execute(self, **kwargs: Any) -> dict:
        """Execute the tool with the given parameters. Returns result dict."""

    def to_openai_schema(self) -> dict:
        """Convert to OpenAI function-calling format (LiteLLM standard)."""
        # Handle both flat {param: {type, desc}} and full JSON Schema formats
        if "properties" in self.parameters and "type" in self.parameters:
            input_schema = self.parameters
        else:
            input_schema = {
                "type": "object",
                "properties": self.parameters,
                "required": [
                    k for k, v in self.parameters.items()
                    if not isinstance(v, dict) or not v.get("default")
                ],
            }
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": input_schema,
            },
        }
