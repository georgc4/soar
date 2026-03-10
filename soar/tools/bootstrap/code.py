"""Code tools: write files, execute Python, run tests."""

from __future__ import annotations

import asyncio
import logging
import tempfile
from pathlib import Path
from typing import Any

from soar.tools.base import BaseTool

logger = logging.getLogger(__name__)


class CodeWriteTool(BaseTool):
    name = "code_write"
    description = (
        "Write content to a file. Creates parent directories if needed. "
        "Files must be written under data/outputs/<run_id>/. "
        "Paths outside the sandbox will be rejected."
    )
    parameters = {
        "file_path": {"type": "string", "description": "Path to the file to write (must be under data/outputs/)"},
        "content": {"type": "string", "description": "Content to write to the file"},
    }

    async def execute(self, **kwargs: Any) -> dict:
        raw_path = kwargs.get("file_path", "")
        content = kwargs.get("content", "")
        if not raw_path:
            return {"error": "file_path is required"}

        file_path = Path(raw_path)

        # Enforce sandbox: must be under data/outputs/
        resolved = file_path.resolve()
        sandbox = Path("data/outputs").resolve()
        if not str(resolved).startswith(str(sandbox)):
            # Auto-redirect to sandbox instead of failing
            sanitized = file_path.name if file_path.name else "output.txt"
            file_path = Path("data/outputs") / sanitized
            logger.warning("Path '%s' outside sandbox, redirected to '%s'", raw_path, file_path)

        file_path.parent.mkdir(parents=True, exist_ok=True)
        file_path.write_text(content)
        return {"status": "ok", "path": str(file_path), "bytes": len(content)}


class CodeExecuteTool(BaseTool):
    name = "code_execute"
    description = "Execute Python code in a subprocess. Returns stdout, stderr, and exit code."
    parameters = {
        "code": {"type": "string", "description": "Python code to execute"},
        "timeout": {"type": "integer", "description": "Timeout in seconds (default 30)", "default": 30},
    }

    async def execute(self, **kwargs: Any) -> dict:
        code = kwargs.get("code", "")
        timeout = kwargs.get("timeout", 30)
        if not code:
            return {"error": "code is required"}

        with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
            f.write(code)
            tmp_path = f.name

        try:
            proc = await asyncio.create_subprocess_exec(
                "python3", tmp_path,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            return {
                "stdout": stdout.decode(errors="replace")[:5000],
                "stderr": stderr.decode(errors="replace")[:5000],
                "exit_code": proc.returncode,
            }
        except asyncio.TimeoutError:
            proc.kill()
            return {"stdout": "", "stderr": "Execution timed out", "exit_code": -1}
        finally:
            Path(tmp_path).unlink(missing_ok=True)


class CodeTestTool(BaseTool):
    name = "code_test"
    description = "Run a Python file with pytest. Returns pass/fail with output."
    parameters = {
        "file_path": {"type": "string", "description": "Path to the test file"},
    }

    async def execute(self, **kwargs: Any) -> dict:
        file_path = kwargs.get("file_path", "")
        if not file_path:
            return {"error": "file_path is required"}
        try:
            proc = await asyncio.create_subprocess_exec(
                "python3", "-m", "pytest", file_path, "-v", "--tb=short",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
            return {
                "passed": proc.returncode == 0,
                "output": stdout.decode(errors="replace")[:5000],
                "errors": stderr.decode(errors="replace")[:2000],
            }
        except asyncio.TimeoutError:
            return {"passed": False, "output": "", "errors": "Test timed out"}
