"""Capability engine: discovers, builds, validates, and registers new tools at runtime.

Generalized from Hive's capability_agent.py. Any agent in the SOAR tree can invoke this.
Key changes from Hive:
- Uses LLMProvider (LiteLLM) instead of Anthropic-specific LLMClient
- Web search via bootstrap WebSearchTool instead of Anthropic built-in
- Import path is soar.tools.base instead of hive.tools.base
- Model references are configurable, not hardcoded
"""

from __future__ import annotations

import ast
import json
import logging
import re
from pathlib import Path

from soar.llm.provider import LLMProvider
from soar.memory.store import MemoryStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------

REQUIRED_PATTERNS = {
    "BaseTool subclass": r"class \w+\(BaseTool\)",
    "create_tool() factory": r"def create_tool\(\)",
    "async execute method": r"async def execute\(self",
    "BaseTool import": r"from soar\.tools\.base import BaseTool",
}


def strip_markdown_fences(code: str) -> str:
    """Remove ```python ... ``` wrappers that LLMs love to add."""
    code = code.strip()
    if code.startswith("```"):
        lines = code.split("\n")
        start = 1
        end = len(lines) - 1 if lines[-1].strip() == "```" else len(lines)
        code = "\n".join(lines[start:end])
    return code


def validate_wrapper_code(code: str) -> list[dict]:
    """Validate generated wrapper code. Returns list of issues (empty = all good)."""
    issues: list[dict] = []

    if code.strip().startswith("```"):
        issues.append({
            "phase": "codegen",
            "lesson": "Generated code still wrapped in markdown fences. Must strip before writing.",
            "severity": "critical",
        })

    for label, pattern in REQUIRED_PATTERNS.items():
        if not re.search(pattern, code):
            issues.append({
                "phase": "codegen",
                "lesson": f"Missing required pattern: {label}.",
                "severity": "critical",
            })

    try:
        ast.parse(code)
    except SyntaxError as e:
        issues.append({
            "phase": "codegen",
            "lesson": f"SyntaxError at line {e.lineno}: {e.msg}",
            "severity": "critical",
        })

    if re.search(r'["\']sk[-_]', code) or re.search(r'["\']key[-_]', code):
        issues.append({
            "phase": "config",
            "lesson": "Possible hardcoded API key. Must use os.environ.get() for secrets.",
            "severity": "critical",
        })

    if '"parameters"' not in code and "'parameters'" not in code:
        issues.append({
            "phase": "codegen",
            "lesson": "No parameters dict defined.",
            "severity": "warning",
        })

    return issues


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

DISCOVERY_SYSTEM_PROMPT = """\
You are the CapabilityEngine for SOAR, an autonomous multi-agent runtime.
When the system needs a capability it doesn't have, you discover, evaluate, and plan its acquisition.

## Your Process
1. SEARCH: Find ALL options (REST APIs, Python libraries, hosted services).
2. EVALUATE: Rank by cost, reliability, integration effort. STRONGLY prefer httpx (already installed).
3. MAP THE FULL CHAIN: Identify everything needed end-to-end.
4. CLASSIFY BLOCKERS:
   - **code**: Can automate (write wrapper, configure tool).
   - **config**: One-time human setup (add API key to .env).
   - **hiring**: Requires a human (identity verification, physical tasks).
5. RECOMMEND: Present the best option.

## Agent-First Design Rules
- Tools are called by autonomous AI agents, not humans.
- Every value that might differ per-task must be a PARAMETER, not an env var.
- .env is ONLY for secrets (API keys).

Output JSON:
{
    "capability": "what was requested",
    "options": [{"name": "...", "provider": "...", "cost_model": {...}, "pros": [...], "cons": [...], "recommended": true}],
    "recommendation": "which option and why",
    "required_env_vars": ["ONLY_SECRETS_HERE"],
    "pip_packages": ["avoid if httpx works"],
    "prerequisite_capabilities": [{"capability": "...", "reason": "...", "exists": false}],
    "blockers": [{"type": "code|config|hiring", "description": "...", "blocking": true}]
}
"""

BUILD_SYSTEM_PROMPT = """\
You are a Python developer writing tool wrappers for the SOAR autonomous agent runtime.
Write clean, production-ready code. Return ONLY valid Python code — no markdown fences.

CRITICAL RULES:
1. Output must be a standalone .py file.
2. Do NOT wrap in ```python``` fences.
3. Subclass BaseTool from soar.tools.base.
4. Define class attributes: name (str), description (str), parameters (dict with JSON Schema).
5. Implement: async def execute(self, **kwargs) -> dict
6. Include: def create_tool() -> BaseTool
7. Handle errors: return {"success": False, "error": str(e)} on failure.
8. All imports at the top.
9. One tool, one capability, one provider.
10. .env / os.environ ONLY for secrets.
11. Every per-call value MUST be a tool parameter.
12. Use httpx for HTTP. No provider SDKs unless no REST alternative.
"""


class CapabilityEngine:
    """Discovers, builds, validates, and registers new tool integrations."""

    def __init__(
        self,
        provider: LLMProvider,
        model_discovery: str = "anthropic/claude-sonnet-4-20250514",
        model_build: str = "anthropic/claude-sonnet-4-20250514",
        memory: MemoryStore | None = None,
    ):
        self.provider = provider
        self.model_discovery = model_discovery
        self.model_build = model_build
        self.memory = memory

    # ------------------------------------------------------------------
    # Lesson helpers
    # ------------------------------------------------------------------

    def _get_lessons_block(self) -> str:
        if not self.memory:
            return ""
        lessons = self.memory.get_integration_lessons(limit=30)
        if not lessons:
            return ""
        text = "\n".join(f"- [{l['severity']}] {l['lesson']}" for l in lessons)
        return f"\n\n## Past Integration Lessons (AVOID THESE MISTAKES)\n{text}\n"

    def _record_lesson(self, capability: str, phase: str, lesson: str, severity: str = "warning"):
        if self.memory:
            self.memory.add_integration_lesson(capability, phase, lesson, severity=severity)
        logger.info("Integration lesson [%s/%s]: %s", phase, severity, lesson)

    # ------------------------------------------------------------------
    # Package installation
    # ------------------------------------------------------------------

    async def _install_packages(self, packages: list[str], capability: str, result: dict):
        """Install pip packages needed for a capability. Allowlist prevents arbitrary installs."""
        import asyncio
        import sys

        # Only allow known-safe packages — prevent arbitrary code execution
        ALLOWED_PACKAGES = {
            "pymupdf", "beautifulsoup4", "bs4", "lxml", "html2text",
            "pdfplumber", "pdfminer", "pdfminer.six",
            "openpyxl", "xlrd", "python-docx", "python-pptx",
            "Pillow", "pillow",
            "sympy", "scipy", "numpy", "pandas",
            "feedparser", "icalendar",
            "pyyaml", "toml", "xmltodict",
            "chardet", "ftfy",
        }

        to_install = [p for p in packages if p.lower().replace("-", "").replace("_", "") in
                      {a.lower().replace("-", "").replace("_", "") for a in ALLOWED_PACKAGES}]
        blocked = [p for p in packages if p not in to_install]

        if blocked:
            self._record_lesson(capability, "install", f"Blocked packages not in allowlist: {blocked}", "warning")
            result["issues"].append(f"Blocked packages: {blocked}")

        for pkg in to_install:
            try:
                proc = await asyncio.create_subprocess_exec(
                    sys.executable, "-m", "pip", "install", "--quiet", pkg,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
                stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=60)
                if proc.returncode == 0:
                    logger.info("Installed package: %s (for capability: %s)", pkg, capability)
                    self._record_lesson(capability, "install", f"Installed {pkg}", "info")
                else:
                    err = stderr.decode(errors="replace")[:200]
                    logger.warning("Failed to install %s: %s", pkg, err)
                    self._record_lesson(capability, "install", f"pip install {pkg} failed: {err}", "warning")
                    result["issues"].append(f"Install failed: {pkg}")
            except asyncio.TimeoutError:
                logger.warning("pip install %s timed out", pkg)
                result["issues"].append(f"Install timeout: {pkg}")
            except Exception as e:
                logger.warning("pip install %s error: %s", pkg, e)
                result["issues"].append(f"Install error: {pkg}: {e}")

    # ------------------------------------------------------------------
    # Discovery
    # ------------------------------------------------------------------

    async def discover(self, capability: str, reason: str) -> dict:
        """Search for options to provide a capability."""
        lessons_block = self._get_lessons_block()
        user_msg = (
            f"The system needs this capability: {capability}\n"
            f"Reason: {reason}\n\n"
            f"Search the web for ALL options. Evaluate and recommend the best one.{lessons_block}"
        )

        result_text = await self.provider.complete_text(
            model=self.model_discovery,
            system=DISCOVERY_SYSTEM_PROMPT,
            user=user_msg,
        )

        try:
            return json.loads(result_text) if result_text.strip().startswith("{") else {"raw": result_text}
        except json.JSONDecodeError:
            return {"raw": result_text}

    # ------------------------------------------------------------------
    # Build + validate
    # ------------------------------------------------------------------

    async def build_wrapper(self, capability: str, recommendation: dict) -> str:
        """Generate and validate wrapper code. Raises ValueError on persistent failure."""
        lessons_block = self._get_lessons_block()
        user_msg = (
            f"Write a Python tool wrapper for: {capability}\n"
            f"Based on this recommendation:\n{json.dumps(recommendation, indent=2)}\n\n"
            f"Remember: output ONLY raw Python code. No markdown.{lessons_block}"
        )

        code = await self.provider.complete_text(
            model=self.model_build,
            system=BUILD_SYSTEM_PROMPT,
            user=user_msg,
        )
        code = strip_markdown_fences(code)

        issues = validate_wrapper_code(code)
        critical = [i for i in issues if i["severity"] == "critical"]

        if critical:
            for issue in issues:
                self._record_lesson(capability, issue["phase"], issue["lesson"], issue["severity"])

            # One retry with feedback
            feedback = "\n".join(f"- {i['lesson']}" for i in critical)
            retry_msg = (
                f"Your previous output had these critical problems:\n{feedback}\n\n"
                f"Fix ALL of them. Output ONLY valid Python. No markdown fences."
            )
            code = await self.provider.complete_text(
                model=self.model_build,
                system=BUILD_SYSTEM_PROMPT,
                user=f"{user_msg}\n\n{retry_msg}",
            )
            code = strip_markdown_fences(code)

            issues_retry = validate_wrapper_code(code)
            critical_retry = [i for i in issues_retry if i["severity"] == "critical"]

            if critical_retry:
                for issue in issues_retry:
                    self._record_lesson(capability, issue["phase"], issue["lesson"], issue["severity"])
                raise ValueError(
                    f"Wrapper for '{capability}' failed validation after retry: "
                    + "; ".join(i["lesson"] for i in critical_retry)
                )

            self._record_lesson(capability, "codegen", "Required one retry to produce valid code.", "info")

        return code

    # ------------------------------------------------------------------
    # Full integration pipeline
    # ------------------------------------------------------------------

    async def integrate(
        self,
        capability: str,
        reason: str,
        tools_dir: Path | None = None,
        tool_registry=None,
        max_depth: int = 3,
        _visited: set | None = None,
    ) -> dict:
        """Full pipeline: discover → check prereqs → build → validate → write → load."""
        result = {
            "capability": capability,
            "status": "failed",
            "tool_name": None,
            "file_path": None,
            "issues": [],
        }

        # --- Discover ---
        try:
            discovery = await self.discover(capability, reason)
            result["discovery"] = discovery
        except Exception as e:
            self._record_lesson(capability, "discovery", f"Discovery failed: {e}", "critical")
            result["issues"].append(str(e))
            return result

        # --- Check prerequisites ---
        prereq_caps = discovery.get("prerequisite_capabilities", [])
        if prereq_caps and tool_registry:
            if _visited is None:
                _visited = set()
            _visited.add(capability)

            for pc in prereq_caps:
                cap_name = pc.get("capability", "unknown")
                cap_reason = pc.get("reason", "")
                exists = pc.get("exists", False)

                if not exists and tool_registry.get(cap_name):
                    exists = True
                if exists:
                    continue
                if cap_name in _visited:
                    result["issues"].append(f"CIRCULAR_DEP: {cap_name}")
                    continue
                if max_depth <= 0:
                    result["issues"].append(f"DEPTH_LIMIT: {cap_name}")
                    continue

                logger.info("Auto-resolving prerequisite: %s (needed by %s)", cap_name, capability)
                try:
                    prereq_result = await self.integrate(
                        capability=cap_name,
                        reason=f"Prerequisite for {capability}: {cap_reason}",
                        tools_dir=tools_dir,
                        tool_registry=tool_registry,
                        max_depth=max_depth - 1,
                        _visited=_visited,
                    )
                    if prereq_result["status"] == "success" and prereq_result.get("file_path"):
                        _load_and_register(prereq_result["file_path"], cap_name, tool_registry)
                        result.setdefault("resolved_prerequisites", []).append(cap_name)
                    else:
                        result["issues"].append(f"PREREQ_FAILED: {cap_name}")
                except Exception as e:
                    result["issues"].append(f"PREREQ_ERROR: {cap_name}: {e}")

        # --- Check env vars ---
        import os
        env_vars = discovery.get("required_env_vars", [])
        missing = [v for v in env_vars if not os.environ.get(v)]
        if missing:
            self._record_lesson(capability, "config", f"Missing env vars: {missing}", "warning")
            result["issues"].append(f"Missing env vars: {missing}")

        # --- Install pip packages ---
        pip_packages = discovery.get("pip_packages", [])
        if pip_packages:
            await self._install_packages(pip_packages, capability, result)

        # --- Build wrapper ---
        try:
            code = await self.build_wrapper(capability, discovery)
        except ValueError as e:
            result["issues"].append(str(e))
            return result

        # --- Write to disk ---
        if tools_dir is None:
            tools_dir = Path("data/tools")
        tools_dir.mkdir(parents=True, exist_ok=True)

        safe_name = re.sub(r"[^a-z0-9_]", "_", capability.lower())[:40]
        wrapper_path = tools_dir / f"{safe_name}.py"
        wrapper_path.write_text(code)
        result["file_path"] = str(wrapper_path)

        # --- Load & register ---
        try:
            tool = _load_tool_from_file(wrapper_path, safe_name)
            result["tool_name"] = tool.name
            result["status"] = "success"
            self._record_lesson(capability, "registration", f"Successfully integrated '{tool.name}'.", "info")
        except Exception as load_err:
            self._record_lesson(capability, "registration", f"Failed to load: {load_err}", "critical")
            result["issues"].append(str(load_err))

        return result


def _load_tool_from_file(path: Path, module_name: str):
    """Load a BaseTool from a Python file with a create_tool() function."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(module_name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    if not hasattr(mod, "create_tool"):
        raise AttributeError(f"Module {path} has no create_tool() function")
    return mod.create_tool()


def _load_and_register(file_path: str, name: str, tool_registry):
    """Load a tool from disk and register it."""
    tool = _load_tool_from_file(Path(file_path), name)
    tool_registry.register(tool)
    logger.info("Registered prerequisite tool: %s", tool.name)
