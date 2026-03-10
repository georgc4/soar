"""File read tool — lets agents read files from disk."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from soar.tools.base import BaseTool


class FileReadTool(BaseTool):
    name = "file_read"
    description = "Read the contents of a file from disk. Returns the text content."
    parameters = {
        "file_path": {"type": "string", "description": "Path to the file to read"},
        "max_lines": {"type": "integer", "description": "Max lines to return (default: all)", "default": 0},
    }

    async def execute(self, **kwargs: Any) -> dict:
        file_path = Path(kwargs.get("file_path", ""))
        max_lines = kwargs.get("max_lines", 0)

        if not file_path.exists():
            return {"error": f"File not found: {file_path}"}

        try:
            text = file_path.read_text()
            if max_lines and max_lines > 0:
                lines = text.split("\n")
                text = "\n".join(lines[:max_lines])
                return {"content": text, "lines": len(lines), "truncated": len(lines) > max_lines}
            return {"content": text, "lines": text.count("\n") + 1}
        except Exception as e:
            return {"error": f"Failed to read file: {e}"}
