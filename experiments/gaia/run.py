"""GAIA benchmark harness for SOAR.

Usage:
    # Run a single task by ID:
    python -m experiments.gaia.run --task c61d22de-5f6c-4958-a7f6-5e9707bd3466

    # Run first N tasks at a given level:
    python -m experiments.gaia.run --level 1 --limit 3

    # Run all level-1 tasks:
    python -m experiments.gaia.run --level 1

    # Dry-run (mock LLM):
    python -m experiments.gaia.run --level 1 --limit 1 --dry-run

    # With tracing:
    python -m experiments.gaia.run --task ... --trace

    # Custom budget per task:
    python -m experiments.gaia.run --level 1 --limit 5 --budget 1.0
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from soar.config import Settings
from soar.core.runner import Runtime
from soar.llm.mock import MockProvider
from soar.llm.provider import LLMProvider
from soar.llm.tool_loop import tool_use_loop
from soar.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

# Budget defaults per level (GAIA tasks vary in complexity)
LEVEL_BUDGETS = {1: 1.0, 2: 2.0, 3: 3.0}


@dataclass
class GaiaResult:
    task_id: str
    level: int
    question: str
    expected: str
    predicted: str = ""
    correct: bool = False
    run_id: str = ""
    cost: float = 0.0
    duration: float = 0.0
    agents: int = 0
    error: str = ""


def load_tasks(path: Path | None = None) -> list[dict]:
    p = path or (DATA_DIR / "gaia_validation.json")
    if not p.exists():
        raise FileNotFoundError(
            f"GAIA data not found at {p}. Run:\n"
            "  python -m experiments.gaia.download"
        )
    return json.loads(p.read_text())


def normalize_answer(ans: str) -> str:
    """Normalize an answer for exact-match comparison.

    GAIA uses exact match with some leniency: case-insensitive,
    strip whitespace/punctuation, normalize numbers.
    """
    s = ans.strip().lower()
    # Remove trailing period
    s = s.rstrip(".")
    # Collapse whitespace
    s = re.sub(r"\s+", " ", s)
    return s


def check_answer(predicted: str, expected: str) -> bool:
    """Check if the predicted answer matches the expected answer."""
    if not predicted or not expected:
        return False
    return normalize_answer(predicted) == normalize_answer(expected)


def extract_answer(output: str) -> str:
    """Extract the final answer from agent output.

    Looks for patterns like:
      ANSWER: ...
      Final answer: ...
      The answer is ...
    Falls back to the last non-empty line.
    """
    if not output:
        return ""

    # Look for explicit answer markers
    patterns = [
        r"(?:ANSWER|Final [Aa]nswer|The answer is)[:\s]+(.+)",
        r"(?:FINAL ANSWER)[:\s]+(.+)",
    ]
    for pat in patterns:
        m = re.search(pat, output, re.IGNORECASE)
        if m:
            return m.group(1).strip()

    # Fall back to last non-empty line
    lines = [l.strip() for l in output.strip().splitlines() if l.strip()]
    return lines[-1] if lines else ""


async def run_task(
    task: dict,
    settings: Settings,
    budget: float | None = None,
    dry_run: bool = False,
    trace: bool = False,
    mode: str = "soar",
) -> GaiaResult:
    """Run a single GAIA task.

    Modes:
        soar   — full SOAR runtime (multi-agent, critics, capability engine)
        single — one agent, no delegation, no critics (baseline)
    """
    level = int(task.get("level", 1))
    task_budget = budget or LEVEL_BUDGETS.get(level, 2.0)

    result = GaiaResult(
        task_id=task["task_id"],
        level=level,
        question=task["question"],
        expected=task["answer"],
    )

    # Build the goal: the GAIA question + instruction to give a concise answer
    goal = (
        f"{task['question']}\n\n"
        "After researching, provide your final answer on a line starting with "
        "'ANSWER: ' followed by ONLY the answer value (no explanation)."
    )

    start = time.time()
    try:
        if mode == "single":
            result = await _run_single_agent(result, goal, settings, dry_run)
        else:
            result = await _run_soar(result, goal, settings, task_budget, dry_run, trace)
    except Exception as e:
        result.error = str(e)
        logger.error("Task %s failed: %s", task["task_id"], e, exc_info=True)

    result.duration = time.time() - start
    return result


async def _run_soar(
    result: GaiaResult,
    goal: str,
    settings: Settings,
    task_budget: float,
    dry_run: bool,
    trace: bool,
) -> GaiaResult:
    """Full SOAR runtime: multi-agent, critics, capability engine."""
    if dry_run:
        runtime = _make_mock_runtime(settings)
    else:
        runtime = Runtime(settings=settings)

    run = await runtime.start(goal, budget=task_budget)
    if not trace:
        run.tracer.disable()
    result.run_id = run.run_id

    await run.run()

    root = run.registry.get_root()
    root_output = root.output if root else ""

    result.predicted = extract_answer(root_output)
    result.correct = check_answer(result.predicted, result.expected)
    result.cost = await run.get_cost()
    result.agents = len(run.registry.get_all_agents())
    return result


async def _run_single_agent(
    result: GaiaResult,
    goal: str,
    settings: Settings,
    dry_run: bool,
) -> GaiaResult:
    """Single agent baseline: one LLM + tools, no SOAR machinery."""
    if dry_run:
        provider = MockProvider()
    else:
        provider = LLMProvider()

    # Use the strategic model (best available)
    model = settings.model_strategic

    # Only domain tools — no spawn/delegate/observe/kill/escalate
    tool_registry = ToolRegistry()
    tools = list(tool_registry.all_tools.values())

    system_prompt = (
        "You are a research agent with web search, web page reading, and code execution tools.\n"
        "Your goal: answer the question accurately.\n\n"
        "RESEARCH WORKFLOW: Use web_search to find relevant URLs, then web_fetch to read full page content.\n"
        "Do NOT rely on search snippets alone — always fetch and read the actual pages.\n\n"
        "For calculations or simulations, use code_write + code_execute.\n"
        "Before trusting any simulation result, verify with a small test case first.\n\n"
        "When done, provide your final answer on a line starting with 'ANSWER: ' followed by ONLY the answer value."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": goal},
    ]

    loop_result = await tool_use_loop(
        provider=provider,
        model=model,
        messages=messages,
        tools=tools,
    )

    result.predicted = extract_answer(loop_result.content or "")
    result.correct = check_answer(result.predicted, result.expected)
    result.cost = loop_result.cost
    result.agents = 1
    result.run_id = f"single-{result.task_id[:8]}"
    return result


def _make_mock_runtime(settings: Settings) -> Runtime:
    runtime = Runtime(settings=settings)
    mock = MockProvider()
    runtime.provider = mock
    runtime.capability_engine.provider = mock
    runtime.org_memory.provider = mock
    return runtime


def print_result(r: GaiaResult):
    status = "CORRECT" if r.correct else "WRONG"
    print(f"  [{status}] L{r.level} {r.task_id[:12]}...")
    print(f"    Expected:  {r.expected}")
    print(f"    Predicted: {r.predicted or '(none)'}")
    print(f"    Cost: ${r.cost:.4f} | Agents: {r.agents} | Time: {r.duration:.1f}s")
    if r.error:
        print(f"    Error: {r.error}")


async def run_gaia(
    tasks: list[dict] | None = None,
    task_id: str | None = None,
    level: int | None = None,
    offset: int | None = None,
    limit: int | None = None,
    budget: float | None = None,
    dry_run: bool = False,
    trace: bool = False,
    model_config: str | None = None,
    mode: str = "soar",
    text_only: bool = False,
) -> list[GaiaResult]:
    """Run GAIA benchmark tasks."""
    all_tasks = tasks or load_tasks()

    # Filter out file-attachment tasks if requested
    if text_only:
        before = len(all_tasks)
        all_tasks = [t for t in all_tasks if not t.get("file_name")]
        print(f"Text-only filter: {before} → {len(all_tasks)} tasks (excluded {before - len(all_tasks)} with attachments)")

    # Filter
    if task_id:
        selected = [t for t in all_tasks if t["task_id"] == task_id]
        if not selected:
            # Try prefix match
            selected = [t for t in all_tasks if t["task_id"].startswith(task_id)]
        if not selected:
            print(f"Task {task_id} not found.")
            return []
    elif level is not None:
        selected = [t for t in all_tasks if int(t.get("level", 0)) == level]
    else:
        selected = all_tasks

    if offset:
        selected = selected[offset:]
    if limit:
        selected = selected[:limit]

    if not selected:
        print("No tasks matched filters.")
        return []

    # Settings
    settings = Settings()
    if model_config:
        from experiments.harness import MODEL_CONFIGS
        if model_config in MODEL_CONFIGS:
            mc = MODEL_CONFIGS[model_config]
            settings.model_strategic = mc["strategic"]
            settings.model_coordination = mc["coordination"]
            settings.model_execution = mc["execution"]

    print(f"\nGAIA Benchmark — {len(selected)} task(s)")
    print(f"Mode: {mode} {'(dry-run)' if dry_run else '(LIVE)'}")
    print(f"Budget per task: ${budget or 'auto (by level)'}")
    print(f"Models: {settings.model_strategic.split('/')[-1]} ({'single agent' if mode == 'single' else 'root'})")
    print("=" * 60)

    results: list[GaiaResult] = []
    for i, task in enumerate(selected, 1):
        print(f"\n[{i}/{len(selected)}] Level {task.get('level', '?')} — {task['question'][:80]}...")
        r = await run_task(task, settings, budget, dry_run, trace, mode=mode)
        results.append(r)
        print_result(r)

    # Summary
    correct = sum(1 for r in results if r.correct)
    total = len(results)
    total_cost = sum(r.cost for r in results)
    total_time = sum(r.duration for r in results)

    print(f"\n{'=' * 60}")
    print(f"RESULTS: {correct}/{total} correct ({100*correct/total:.1f}%)")
    print(f"Total cost: ${total_cost:.4f}")
    print(f"Total time: {total_time:.1f}s")

    # Per-level breakdown
    levels_seen = sorted(set(r.level for r in results))
    if len(levels_seen) > 1:
        for lvl in levels_seen:
            lvl_results = [r for r in results if r.level == lvl]
            lvl_correct = sum(1 for r in lvl_results if r.correct)
            print(f"  Level {lvl}: {lvl_correct}/{len(lvl_results)} ({100*lvl_correct/len(lvl_results):.1f}%)")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"gaia_{ts}.json"
    serializable = [
        {
            "task_id": r.task_id,
            "level": r.level,
            "expected": r.expected,
            "predicted": r.predicted,
            "correct": r.correct,
            "run_id": r.run_id,
            "cost": r.cost,
            "duration": r.duration,
            "agents": r.agents,
            "error": r.error,
        }
        for r in results
    ]
    out_file.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults saved to: {out_file}")

    return results


def main():
    import argparse

    parser = argparse.ArgumentParser(description="GAIA Benchmark for SOAR")
    parser.add_argument("--task", "-t", help="Run a specific task by ID (or prefix)")
    parser.add_argument("--level", "-l", type=int, choices=[1, 2, 3],
                        help="Run tasks at this difficulty level")
    parser.add_argument("--offset", "-o", type=int, help="Skip first N tasks")
    parser.add_argument("--limit", "-n", type=int, help="Max tasks to run")
    parser.add_argument("--budget", "-b", type=float, help="Budget per task in USD")
    parser.add_argument("--dry-run", action="store_true", help="Use mock LLM")
    parser.add_argument("--no-trace", action="store_true", help="Disable tracing")
    parser.add_argument("--model-config", "-m", help="Model config from harness")
    parser.add_argument("--mode", choices=["soar", "single"], default="soar",
                        help="soar = full multi-agent, single = one agent baseline")
    parser.add_argument("--text-only", action="store_true",
                        help="Skip tasks with file attachments")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    asyncio.run(run_gaia(
        task_id=args.task,
        level=args.level,
        offset=args.offset,
        limit=args.limit,
        budget=args.budget,
        dry_run=args.dry_run,
        trace=not args.no_trace,
        model_config=args.model_config,
        mode=args.mode,
        text_only=args.text_only,
    ))


if __name__ == "__main__":
    main()
