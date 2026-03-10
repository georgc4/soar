"""HLE (Humanity's Last Exam) benchmark harness for SOAR.

Usage:
    # Run a single task by ID:
    python -m experiments.hle.run --task 5f3a2b1c...

    # Run first N tasks:
    python -m experiments.hle.run --limit 5

    # Run only exact-match or multiple-choice:
    python -m experiments.hle.run --answer-type exactMatch --limit 10

    # Filter by category:
    python -m experiments.hle.run --category mathematics --limit 5

    # Single agent baseline:
    python -m experiments.hle.run --limit 5 --mode single

    # Dry-run (mock LLM):
    python -m experiments.hle.run --limit 1 --dry-run
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass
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

# HLE is uniformly hard — no level-based budgets
DEFAULT_BUDGET = 3.0


@dataclass
class HleResult:
    task_id: str
    question: str
    expected: str
    answer_type: str
    category: str
    predicted: str = ""
    correct: bool = False
    run_id: str = ""
    cost: float = 0.0
    duration: float = 0.0
    agents: int = 0
    error: str = ""


def load_tasks(path: Path | None = None) -> list[dict]:
    # Try text-only first, then full
    p = path
    if not p:
        text_path = DATA_DIR / "hle_test_text.json"
        full_path = DATA_DIR / "hle_test.json"
        p = text_path if text_path.exists() else full_path
    if not p.exists():
        raise FileNotFoundError(
            f"HLE data not found at {p}. Run:\n"
            "  python -m experiments.hle.download"
        )
    return json.loads(p.read_text())


def normalize_answer(ans: str) -> str:
    """Normalize an answer for comparison."""
    s = ans.strip().lower()
    s = s.rstrip(".")
    s = re.sub(r"\s+", " ", s)
    return s


def check_answer(predicted: str, expected: str, answer_type: str) -> bool:
    """Check if predicted matches expected.

    For multipleChoice: just compare the letter (A, B, C, D, E).
    For exactMatch: normalized string comparison.
    """
    if not predicted or not expected:
        return False

    if answer_type == "multipleChoice":
        # Extract just the letter choice
        pred_letter = _extract_mc_letter(predicted)
        exp_letter = _extract_mc_letter(expected)
        return pred_letter == exp_letter and pred_letter != ""

    return normalize_answer(predicted) == normalize_answer(expected)


def _extract_mc_letter(s: str) -> str:
    """Extract a multiple-choice letter (A-E) from a string."""
    s = s.strip().upper()
    # If it's just a letter
    if len(s) == 1 and s in "ABCDE":
        return s
    # Match patterns like "A)", "A.", "(A)"
    m = re.match(r"^\(?([A-E])\)?[.\s)]", s)
    if m:
        return m.group(1)
    # Just take first letter if it's A-E
    if s and s[0] in "ABCDE":
        return s[0]
    return ""


def extract_answer(output: str) -> str:
    """Extract the final answer from agent output."""
    if not output:
        return ""

    patterns = [
        r"(?:ANSWER|Answer|Final [Aa]nswer)[:\s]+(.+)",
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
) -> HleResult:
    """Run a single HLE task.

    Modes:
        soar   — full SOAR runtime (multi-agent, critics, capability engine)
        single — one agent, no delegation, no critics (baseline)
    """
    task_budget = budget or DEFAULT_BUDGET

    result = HleResult(
        task_id=task["task_id"],
        question=task["question"],
        expected=task["answer"],
        answer_type=task.get("answer_type", "exactMatch"),
        category=task.get("category", ""),
    )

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
    result: HleResult,
    goal: str,
    settings: Settings,
    task_budget: float,
    dry_run: bool,
    trace: bool,
) -> HleResult:
    """Full SOAR runtime."""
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
    result.correct = check_answer(result.predicted, result.expected, result.answer_type)
    result.cost = await run.get_cost()
    result.agents = len(run.registry.get_all_agents())
    return result


async def _run_single_agent(
    result: HleResult,
    goal: str,
    settings: Settings,
    dry_run: bool,
) -> HleResult:
    """Single agent baseline."""
    if dry_run:
        provider = MockProvider()
    else:
        provider = LLMProvider()

    model = settings.model_strategic
    tool_registry = ToolRegistry()
    tools = list(tool_registry.all_tools.values())

    system_prompt = (
        "You are an expert research agent with web search, web page reading, and code execution tools.\n"
        "Your goal: answer the question accurately. These are extremely difficult expert-level questions.\n\n"
        "RESEARCH WORKFLOW: Use web_search to find relevant URLs, then web_fetch to read full page content.\n"
        "Do NOT rely on search snippets alone — always fetch and read the actual pages.\n\n"
        "For calculations or simulations, use code_write + code_execute.\n"
        "Before trusting any computation, verify with a small test case first.\n\n"
        "Think step by step. These questions are designed to be very challenging.\n\n"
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
    result.correct = check_answer(result.predicted, result.expected, result.answer_type)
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


def print_result(r: HleResult):
    status = "CORRECT" if r.correct else "WRONG"
    print(f"  [{status}] {r.answer_type[:2].upper()} {r.task_id[:12]}... [{r.category}]")
    print(f"    Expected:  {r.expected[:80]}")
    print(f"    Predicted: {(r.predicted or '(none)')[:80]}")
    print(f"    Cost: ${r.cost:.4f} | Agents: {r.agents} | Time: {r.duration:.1f}s")
    if r.error:
        print(f"    Error: {r.error}")


async def run_hle(
    tasks: list[dict] | None = None,
    task_id: str | None = None,
    answer_type: str | None = None,
    category: str | None = None,
    offset: int | None = None,
    limit: int | None = None,
    budget: float | None = None,
    dry_run: bool = False,
    trace: bool = False,
    model_config: str | None = None,
    mode: str = "soar",
) -> list[HleResult]:
    """Run HLE benchmark tasks."""
    all_tasks = tasks or load_tasks()

    # Filter
    if task_id:
        selected = [t for t in all_tasks if t["task_id"] == task_id]
        if not selected:
            selected = [t for t in all_tasks if t["task_id"].startswith(task_id)]
        if not selected:
            print(f"Task {task_id} not found.")
            return []
    else:
        selected = all_tasks

    if answer_type:
        selected = [t for t in selected if t.get("answer_type") == answer_type]

    if category:
        cat_lower = category.lower()
        selected = [t for t in selected if cat_lower in t.get("category", "").lower()]

    # Skip image questions (SOAR is text-only)
    selected = [t for t in selected if not t.get("has_image")]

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

    print(f"\nHLE Benchmark — {len(selected)} task(s)")
    print(f"Mode: {mode} {'(dry-run)' if dry_run else '(LIVE)'}")
    print(f"Budget per task: ${budget or DEFAULT_BUDGET}")
    print(f"Models: {settings.model_strategic.split('/')[-1]} ({'single agent' if mode == 'single' else 'root'})")
    print("=" * 60)

    results: list[HleResult] = []
    for i, task in enumerate(selected, 1):
        print(f"\n[{i}/{len(selected)}] [{task.get('category', '?')}] {task['question'][:80]}...")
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

    # Per-type breakdown
    for at in sorted(set(r.answer_type for r in results)):
        at_results = [r for r in results if r.answer_type == at]
        at_correct = sum(1 for r in at_results if r.correct)
        print(f"  {at}: {at_correct}/{len(at_results)} ({100*at_correct/len(at_results):.1f}%)")

    # Per-category breakdown (if multiple categories)
    cats = sorted(set(r.category for r in results))
    if len(cats) > 1:
        print("\nBy category:")
        for cat in cats:
            cat_results = [r for r in results if r.category == cat]
            cat_correct = sum(1 for r in cat_results if r.correct)
            print(f"  {cat}: {cat_correct}/{len(cat_results)} ({100*cat_correct/len(cat_results):.1f}%)")

    # Save results
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    ts = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    out_file = RESULTS_DIR / f"hle_{ts}.json"
    serializable = [
        {
            "task_id": r.task_id,
            "answer_type": r.answer_type,
            "category": r.category,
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

    parser = argparse.ArgumentParser(description="HLE Benchmark for SOAR")
    parser.add_argument("--task", "-t", help="Run a specific task by ID (or prefix)")
    parser.add_argument("--answer-type", choices=["exactMatch", "multipleChoice"],
                        help="Filter by answer type")
    parser.add_argument("--category", "-c", help="Filter by category (substring match)")
    parser.add_argument("--offset", "-o", type=int, help="Skip first N tasks")
    parser.add_argument("--limit", "-n", type=int, help="Max tasks to run")
    parser.add_argument("--budget", "-b", type=float, help="Budget per task in USD")
    parser.add_argument("--dry-run", action="store_true", help="Use mock LLM")
    parser.add_argument("--no-trace", action="store_true", help="Disable tracing")
    parser.add_argument("--model-config", "-m", help="Model config from harness")
    parser.add_argument("--mode", choices=["soar", "single"], default="soar",
                        help="soar = full multi-agent, single = one agent baseline")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    asyncio.run(run_hle(
        task_id=args.task,
        answer_type=args.answer_type,
        category=args.category,
        offset=args.offset,
        limit=args.limit,
        budget=args.budget,
        dry_run=args.dry_run,
        trace=not args.no_trace,
        model_config=args.model_config,
        mode=args.mode,
    ))


if __name__ == "__main__":
    main()
