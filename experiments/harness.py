"""Experiment harness: run experiments, collect metrics, compare baselines.

Usage:
    python -m experiments.harness --mode dry-run
    python -m experiments.harness --mode live --budget 2.0
    python -m experiments.harness --mode live --experiment research --budget 3.0
"""

from __future__ import annotations

import asyncio
import json
import logging
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from soar.config import Settings
from soar.core.registry import AgentRegistry
from soar.core.runner import Run, Runtime
from soar.llm.mock import MockProvider
from soar.memory.org_memory import OrgMemory
from soar.memory.store import MemoryStore

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Experiment definitions
# ---------------------------------------------------------------------------

EXPERIMENTS = {
    # --- Original (simple, kept for baseline) ---
    "business": {
        "goal": "Devise 3 realistic strategies to generate $500 in revenue this month. For each, outline the concrete steps, tools/APIs needed, costs, expected revenue, and risks. Rank by feasibility.",
        "budget": 3.0,
        "description": "Business automation: self-directed revenue strategy",
    },
    "research": {
        "goal": "Write a 500-word literature review on 'emergent organization in multi-agent LLM systems'. Cover at least 5 recent papers (2024-2025), identify the key gap, and suggest future directions.",
        "budget": 3.0,
        "description": "Research: literature review with citations",
    },
    "trading": {
        "goal": "Design a simple momentum trading strategy for the S&P 500. Define entry/exit rules, backtest parameters, risk management, and expected performance metrics. Output as a structured plan.",
        "budget": 3.0,
        "description": "Trading: strategy design and specification",
    },
    # --- Hard experiments (designed to stress single-agent limits) ---
    "software": {
        "goal": (
            "Build a Python REST API for a task management app. Requirements:\n"
            "1. Data models: User (name, email), Project (name, owner), Task (title, status, assignee, project)\n"
            "2. CRUD endpoints for all three models using FastAPI\n"
            "3. SQLite persistence layer with proper foreign keys\n"
            "4. Input validation with Pydantic\n"
            "5. Unit tests for every endpoint (at least 10 tests)\n"
            "6. A README with setup instructions and API docs\n"
            "Output all files with their paths and complete contents."
        ),
        "budget": 5.0,
        "description": "Multi-component software: API + models + persistence + tests + docs",
    },
    "deep_research": {
        "goal": (
            "Write a 1500-word comparative analysis of three approaches to LLM-based multi-agent coordination:\n"
            "1. Centralized orchestration (e.g., AutoGen, CrewAI)\n"
            "2. Decentralized message-passing (e.g., swarm-based)\n"
            "3. Hierarchical delegation (e.g., SOAR-style)\n"
            "For each approach:\n"
            "- Cite at least 2 real papers or systems with author names and years\n"
            "- Describe the coordination mechanism\n"
            "- Analyze failure modes and scalability\n"
            "- Provide a concrete example scenario where it excels\n"
            "End with a comparison table and a synthesis paragraph identifying gaps."
        ),
        "budget": 5.0,
        "description": "Deep research: multi-source synthesis with structured comparison",
    },
    "data_pipeline": {
        "goal": (
            "Create a complete data analysis pipeline:\n"
            "1. Write a Python script that generates synthetic sales data (1000 rows: date, product, region, revenue, units)\n"
            "2. Write analysis code that computes: monthly trends, top products by revenue, regional breakdown, seasonality patterns\n"
            "3. Generate a statistical summary with mean, median, std dev, and correlation analysis\n"
            "4. Write a 300-word executive summary interpreting the findings\n"
            "5. Create unit tests validating the data generation and analysis functions\n"
            "Output all code files and the executive summary."
        ),
        "budget": 5.0,
        "description": "Data pipeline: generation + analysis + statistics + interpretation + tests",
    },
}

# Model configurations for experiment matrix
MODEL_CONFIGS = {
    "opus_root": {
        "strategic": "anthropic/claude-opus-4-20250514",
        "coordination": "anthropic/claude-sonnet-4-20250514",
        "execution": "anthropic/claude-haiku-4-5-20251001",
        "description": "Opus root + Sonnet coord + Haiku execution (agents choose children's tier)",
    },
    "sonnet_root": {
        "strategic": "anthropic/claude-sonnet-4-20250514",
        "coordination": "anthropic/claude-haiku-4-5-20251001",
        "execution": "anthropic/claude-haiku-4-5-20251001",
        "description": "Sonnet root + Haiku workers (cost-conscious)",
    },
    "all_haiku": {
        "strategic": "anthropic/claude-haiku-4-5-20251001",
        "coordination": "anthropic/claude-haiku-4-5-20251001",
        "execution": "anthropic/claude-haiku-4-5-20251001",
        "description": "All Haiku (cheap baseline)",
    },
    "all_local": {
        "strategic": "ollama_chat/qwen3:4b",
        "coordination": "ollama_chat/qwen3:4b",
        "execution": "ollama_chat/qwen3:4b",
        "description": "All local (cost = $0, slow)",
    },
}


@dataclass
class ExperimentResult:
    """Result of a single experiment run."""
    experiment: str
    mode: str          # "soar" | "flat" | "fixed"
    run_id: str = ""
    goal: str = ""
    success: bool = False
    total_cost: float = 0.0
    duration_seconds: float = 0.0
    agents_spawned: int = 0
    max_depth: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    tools_synthesized: int = 0
    topology: dict = field(default_factory=dict)
    output_preview: str = ""
    error: str = ""

    def summary_line(self) -> str:
        status = "OK" if self.success else "FAIL"
        return (
            f"[{status}] {self.experiment}/{self.mode}: "
            f"cost=${self.total_cost:.4f}, agents={self.agents_spawned}, "
            f"depth={self.max_depth}, tasks={self.tasks_completed}/{self.tasks_completed + self.tasks_failed}, "
            f"time={self.duration_seconds:.1f}s"
        )


# ---------------------------------------------------------------------------
# Run modes
# ---------------------------------------------------------------------------


async def run_soar(
    experiment: str,
    settings: Settings,
    dry_run: bool = False,
    trace: bool = False,
) -> ExperimentResult:
    """Run an experiment with full SOAR (emergent hierarchy)."""
    exp = EXPERIMENTS[experiment]
    result = ExperimentResult(experiment=experiment, mode="soar", goal=exp["goal"])

    start = time.time()

    try:
        if dry_run:
            runtime = _make_mock_runtime(settings)
        else:
            runtime = Runtime(settings=settings)

        run = await runtime.start(exp["goal"], budget=exp["budget"])
        if not trace:
            run.tracer.disable()
        result.run_id = run.run_id

        await run.run()

        # Collect metrics
        tree = await run.get_agent_tree()
        cost = await run.get_cost()

        result.success = True
        result.total_cost = cost
        result.duration_seconds = time.time() - start
        result.topology = tree
        result.agents_spawned = _count_agents(tree)
        result.max_depth = _max_depth(tree)
        result.tasks_completed = sum(
            a.tasks_completed for a in run.registry.get_all_agents()
        )
        result.tasks_failed = sum(
            a.tasks_failed for a in run.registry.get_all_agents()
        )

        # Get root output from events
        events = await run.get_events(limit=5)
        if events:
            result.output_preview = str(events[0].data)[:200]

    except Exception as e:
        result.error = str(e)
        result.duration_seconds = time.time() - start
        logger.error("Experiment %s/soar failed: %s", experiment, e, exc_info=True)

    return result


async def run_flat(
    experiment: str,
    settings: Settings,
    dry_run: bool = False,
    trace: bool = False,
) -> ExperimentResult:
    """Baseline: flat single agent (no spawning).

    Uses the same model and tools but max_agents=1, max_depth=0.
    """
    exp = EXPERIMENTS[experiment]
    result = ExperimentResult(experiment=experiment, mode="flat", goal=exp["goal"])

    flat_settings = Settings(
        model_strategic=settings.model_execution,  # use cheap model for everything
        model_coordination=settings.model_execution,
        model_execution=settings.model_execution,
        max_depth=0,
        max_agents=1,
        max_budget_usd=exp["budget"],
    )

    start = time.time()
    try:
        if dry_run:
            runtime = _make_mock_runtime(flat_settings)
        else:
            runtime = Runtime(settings=flat_settings)

        run = await runtime.start(exp["goal"], budget=exp["budget"])
        if not trace:
            run.tracer.disable()
        result.run_id = run.run_id

        await run.run()

        cost = await run.get_cost()
        result.success = True
        result.total_cost = cost
        result.duration_seconds = time.time() - start
        result.agents_spawned = 1
        result.max_depth = 0
        result.tasks_completed = sum(
            a.tasks_completed for a in run.registry.get_all_agents()
        )

    except Exception as e:
        result.error = str(e)
        result.duration_seconds = time.time() - start

    return result


async def run_fixed(
    experiment: str,
    settings: Settings,
    dry_run: bool = False,
    trace: bool = False,
) -> ExperimentResult:
    """Baseline: fixed 2-level hierarchy (like Hive).

    Root spawns exactly 2 agents with predetermined roles.
    Uses max_depth=1 so sub-agents can't spawn further.
    """
    exp = EXPERIMENTS[experiment]
    result = ExperimentResult(experiment=experiment, mode="fixed", goal=exp["goal"])

    fixed_settings = Settings(
        model_strategic=settings.model_coordination,
        model_coordination=settings.model_execution,
        model_execution=settings.model_execution,
        max_depth=1,  # root + one level only
        max_agents=5,
        max_budget_usd=exp["budget"],
    )

    start = time.time()
    try:
        if dry_run:
            runtime = _make_mock_runtime(fixed_settings)
        else:
            runtime = Runtime(settings=fixed_settings)

        run = await runtime.start(exp["goal"], budget=exp["budget"])
        if not trace:
            run.tracer.disable()
        result.run_id = run.run_id

        await run.run()

        tree = await run.get_agent_tree()
        cost = await run.get_cost()
        result.success = True
        result.total_cost = cost
        result.duration_seconds = time.time() - start
        result.topology = tree
        result.agents_spawned = _count_agents(tree)
        result.max_depth = _max_depth(tree)
        result.tasks_completed = sum(
            a.tasks_completed for a in run.registry.get_all_agents()
        )

    except Exception as e:
        result.error = str(e)
        result.duration_seconds = time.time() - start

    return result


# ---------------------------------------------------------------------------
# Full experiment suite
# ---------------------------------------------------------------------------


async def run_experiment_suite(
    experiments: list[str] | None = None,
    modes: list[str] | None = None,
    dry_run: bool = False,
    budget_override: float | None = None,
    output_dir: str = "experiments/results",
    trace: bool = False,
    model_config: str | None = None,
) -> list[ExperimentResult]:
    """Run a full experiment suite and save results."""
    experiments = experiments or list(EXPERIMENTS.keys())
    modes = modes or ["soar", "flat", "fixed"]

    settings = Settings()

    # Apply model config if specified
    if model_config and model_config in MODEL_CONFIGS:
        mc = MODEL_CONFIGS[model_config]
        settings.model_strategic = mc["strategic"]
        settings.model_coordination = mc["coordination"]
        settings.model_execution = mc["execution"]
        print(f"Model config: {model_config} — {mc['description']}")

    if budget_override:
        settings.max_budget_usd = budget_override

    results: list[ExperimentResult] = []

    for exp_name in experiments:
        if exp_name not in EXPERIMENTS:
            logger.warning("Unknown experiment: %s", exp_name)
            continue

        if budget_override:
            EXPERIMENTS[exp_name]["budget"] = budget_override

        for mode in modes:
            print(f"\n{'='*60}")
            print(f"Running: {exp_name} / {mode} {'(dry-run)' if dry_run else '(LIVE)'}")
            print(f"{'='*60}")

            if mode == "soar":
                r = await run_soar(exp_name, settings, dry_run, trace)
            elif mode == "flat":
                r = await run_flat(exp_name, settings, dry_run, trace)
            elif mode == "fixed":
                r = await run_fixed(exp_name, settings, dry_run, trace)
            else:
                continue

            results.append(r)
            print(f"  {r.summary_line()}")

    # Save results
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    results_file = out_path / f"results_{timestamp}.json"

    serializable = []
    for r in results:
        d = {
            "experiment": r.experiment,
            "mode": r.mode,
            "model_config": model_config or "env_default",
            "run_id": r.run_id,
            "success": r.success,
            "total_cost": r.total_cost,
            "duration_seconds": r.duration_seconds,
            "agents_spawned": r.agents_spawned,
            "max_depth": r.max_depth,
            "tasks_completed": r.tasks_completed,
            "tasks_failed": r.tasks_failed,
            "error": r.error,
        }
        serializable.append(d)

    results_file.write_text(json.dumps(serializable, indent=2))
    print(f"\nResults saved to: {results_file}")

    # Print comparison table
    print(f"\n{'='*60}")
    print("COMPARISON TABLE")
    print(f"{'='*60}")
    print(f"{'Experiment':<12s} {'Mode':<8s} {'Cost':>8s} {'Agents':>7s} {'Depth':>6s} {'Tasks':>6s} {'Time':>7s} {'Status'}")
    print("-" * 70)
    for r in results:
        status = "OK" if r.success else "FAIL"
        tasks = f"{r.tasks_completed}/{r.tasks_completed + r.tasks_failed}"
        print(
            f"{r.experiment:<12s} {r.mode:<8s} "
            f"${r.total_cost:>6.4f} {r.agents_spawned:>7d} {r.max_depth:>6d} "
            f"{tasks:>6s} {r.duration_seconds:>6.1f}s {status}"
        )

    return results


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _make_mock_runtime(settings: Settings) -> Runtime:
    """Create a Runtime with MockProvider for dry-run testing."""
    runtime = Runtime(settings=settings)
    mock = MockProvider()
    runtime.provider = mock
    runtime.capability_engine.provider = mock
    runtime.org_memory.provider = mock
    return runtime


def _count_agents(tree: dict) -> int:
    if not tree:
        return 0
    count = 1
    for child in tree.get("children", []):
        count += _count_agents(child)
    return count


def _max_depth(tree: dict, current: int = 0) -> int:
    if not tree:
        return current
    d = current
    for child in tree.get("children", []):
        d = max(d, _max_depth(child, current + 1))
    return d


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main():
    import argparse

    parser = argparse.ArgumentParser(description="SOAR Experiment Harness")
    parser.add_argument("--mode", choices=["dry-run", "live"], default="dry-run",
                        help="dry-run uses mock LLM, live uses real API")
    parser.add_argument("--experiment", "-e", choices=list(EXPERIMENTS.keys()),
                        help="Run single experiment (default: all)")
    parser.add_argument("--baseline", "-b", choices=["soar", "flat", "fixed"],
                        action="append", help="Which modes to run (default: all)")
    parser.add_argument("--budget", type=float, default=None,
                        help="Override budget per experiment")
    parser.add_argument("--output", default="experiments/results",
                        help="Output directory")
    parser.add_argument("--trace", "-t", action="store_true",
                        help="Enable tracing (saves to data/traces/)")
    parser.add_argument("--model-config", "-m", choices=list(MODEL_CONFIGS.keys()),
                        help="Model configuration (default: from .env)")
    parser.add_argument("--verbose", "-v", action="store_true")

    args = parser.parse_args()

    level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    experiments = [args.experiment] if args.experiment else None
    modes = args.baseline if args.baseline else None
    dry_run = args.mode == "dry-run"

    asyncio.run(run_experiment_suite(
        experiments=experiments,
        modes=modes,
        dry_run=dry_run,
        budget_override=args.budget,
        output_dir=args.output,
        trace=args.trace,
        model_config=args.model_config,
    ))


if __name__ == "__main__":
    main()
