"""Tool registry: manages bootstrap and dynamically synthesized tools."""

from __future__ import annotations

import importlib.util
import logging
from pathlib import Path

from soar.database import Database
from soar.tools.base import BaseTool

logger = logging.getLogger(__name__)


class ToolRegistry:
    def __init__(self, db: Database | None = None):
        self._tools: dict[str, BaseTool] = {}
        self.db = db
        self._load_bootstrap_tools()

    def _load_bootstrap_tools(self):
        from soar.tools.bootstrap.code import CodeWriteTool, CodeExecuteTool, CodeTestTool
        from soar.tools.bootstrap.search import WebSearchTool
        from soar.tools.bootstrap.web_fetch import WebFetchTool
        from soar.tools.bootstrap.file_read import FileReadTool

        for tool_cls in [
            WebSearchTool,
            WebFetchTool,
            CodeWriteTool,
            CodeExecuteTool,
            CodeTestTool,
            FileReadTool,
        ]:
            tool = tool_cls()
            self._tools[tool.name] = tool
            logger.debug("Registered bootstrap tool: %s", tool.name)

    def get(self, name: str) -> BaseTool | None:
        return self._tools.get(name)

    def get_tools(self, names: list[str]) -> list[BaseTool]:
        """Get tools by name list. Skips missing tools."""
        return [self._tools[n] for n in names if n in self._tools]

    def get_schemas(self, names: list[str]) -> list[dict]:
        """Get OpenAI function schemas for the given tool names."""
        return [t.to_openai_schema() for t in self.get_tools(names)]

    def register(self, tool: BaseTool):
        """Register a new tool (typically from capability engine)."""
        self._tools[tool.name] = tool
        logger.info("Registered tool: %s", tool.name)
        if self.db:
            self.db.execute(
                """INSERT OR REPLACE INTO tools
                   (tool_name, source, provider, created_at, last_used_at)
                   VALUES (?, 'synthesized', '', datetime('now'), NULL)""",
                (tool.name,),
            )
            self.db.commit()

    def load_dynamic_tools(self, tools_dir: str | Path):
        """Load synthesized tools from .py files on disk."""
        tools_path = Path(tools_dir)
        if not tools_path.is_dir():
            return

        for py_file in sorted(tools_path.glob("*.py")):
            if py_file.name.startswith("_"):
                continue
            module_name = py_file.stem
            if module_name in self._tools:
                continue
            try:
                spec = importlib.util.spec_from_file_location(
                    f"soar.tools.dynamic.{module_name}", py_file,
                )
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                if hasattr(mod, "create_tool"):
                    tool = mod.create_tool()
                    self._tools[tool.name] = tool
                    logger.info("Loaded dynamic tool: %s (%s)", tool.name, py_file.name)
            except Exception:
                logger.warning("Failed to load dynamic tool: %s", py_file.name, exc_info=True)

    def list_tools(self) -> list[str]:
        return list(self._tools.keys())

    def get_catalog(self, exclude: list[str] | None = None) -> list[dict]:
        """Compact catalog of all tools (for agent discovery prompts)."""
        exclude_set = set(exclude or [])
        return [
            {"name": t.name, "description": t.description[:120]}
            for t in self._tools.values()
            if t.name not in exclude_set
        ]

    @property
    def all_tools(self) -> dict[str, BaseTool]:
        return dict(self._tools)
