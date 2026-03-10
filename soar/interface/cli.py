"""CLI interface for SOAR runtime.

Usage:
    soar run "make $1000 this month" --budget 25 --max-agents 10
    soar status <run_id>
    soar events <run_id>
    soar inject <run_id> "kill agent-3"
    soar runs
    soar recover <run_id>
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import signal
import sys
from pathlib import Path

from soar.config import Settings
from soar.core.runner import Runtime


def main():
    parser = argparse.ArgumentParser(
        prog="soar",
        description="SOAR — Self-Organizing Agent Runtime",
    )
    sub = parser.add_subparsers(dest="command")

    # --- soar run ---
    p_run = sub.add_parser("run", help="Start a new run")
    p_run.add_argument("goal", help="Goal description")
    p_run.add_argument("--budget", type=float, default=None, help="Budget in USD")
    p_run.add_argument("--max-agents", type=int, default=None)
    p_run.add_argument("--max-depth", type=int, default=None)
    p_run.add_argument("--model", type=str, default=None, help="Override strategic model")
    p_run.add_argument("--trace", "-t", action="store_true", help="Enable tracing (saves to data/traces/)")
    p_run.add_argument("--verbose", "-v", action="store_true")

    # --- soar status ---
    p_status = sub.add_parser("status", help="Get run status")
    p_status.add_argument("run_id", help="Run ID")

    # --- soar events ---
    p_events = sub.add_parser("events", help="Get run events")
    p_events.add_argument("run_id", help="Run ID")
    p_events.add_argument("--limit", type=int, default=50)

    # --- soar inject ---
    p_inject = sub.add_parser("inject", help="Inject message into a run")
    p_inject.add_argument("run_id", help="Run ID")
    p_inject.add_argument("message", help="Message to inject")

    # --- soar runs ---
    sub.add_parser("runs", help="List all runs")

    # --- soar trace ---
    p_trace = sub.add_parser("trace", help="View the trace file for a run")
    p_trace.add_argument("run_id", help="Run ID")
    p_trace.add_argument("--raw", action="store_true", help="Print raw markdown")

    # --- soar escalations ---
    p_escalations = sub.add_parser("escalations", help="View escalations for a run")
    p_escalations.add_argument("run_id", help="Run ID")

    # --- soar recover ---
    p_recover = sub.add_parser("recover", help="Recover a crashed run")
    p_recover.add_argument("run_id", help="Run ID to recover")

    args = parser.parse_args()

    if not args.command:
        parser.print_help()
        sys.exit(1)

    # Configure logging
    level = logging.DEBUG if getattr(args, "verbose", False) else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-5s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )

    # Build settings from args
    settings = Settings()
    if getattr(args, "max_agents", None):
        settings.max_agents = args.max_agents
    if getattr(args, "max_depth", None):
        settings.max_depth = args.max_depth
    if getattr(args, "model", None):
        settings.model_strategic = args.model

    # Dispatch
    if args.command == "run":
        asyncio.run(_cmd_run(settings, args.goal, args.budget, getattr(args, "trace", False)))
    elif args.command == "status":
        _cmd_status(settings, args.run_id)
    elif args.command == "events":
        _cmd_events(settings, args.run_id, args.limit)
    elif args.command == "inject":
        _cmd_inject(settings, args.run_id, args.message)
    elif args.command == "runs":
        asyncio.run(_cmd_runs(settings))
    elif args.command == "trace":
        _cmd_trace(args.run_id, getattr(args, "raw", False))
    elif args.command == "escalations":
        _cmd_escalations(args.run_id)
    elif args.command == "recover":
        asyncio.run(_cmd_recover(settings, args.run_id))


async def _cmd_run(settings: Settings, goal: str, budget: float | None, trace: bool = False):
    """Start and execute a run."""
    runtime = Runtime(settings=settings, max_budget=budget)

    # Handle Ctrl+C gracefully
    run_obj = await runtime.start(goal, budget)

    # Disable tracing unless --trace is passed
    if not trace:
        run_obj.tracer.disable()
    loop = asyncio.get_event_loop()

    def _sigint_handler():
        print("\n[SOAR] Ctrl+C received — pausing run. Press again to force quit.")
        asyncio.create_task(run_obj.pause())

    try:
        loop.add_signal_handler(signal.SIGINT, _sigint_handler)
    except NotImplementedError:
        pass  # Windows

    print(f"[SOAR] Run {run_obj.run_id} started")
    print(f"[SOAR] Goal: {goal}")
    print(f"[SOAR] Budget: ${run_obj.budget:.2f}")
    if trace:
        print(f"[SOAR] Tracing: ON → data/traces/{run_obj.run_id}.md")
    print()

    try:
        await run_obj.run()
    except KeyboardInterrupt:
        print("\n[SOAR] Force quit.")
    except Exception as e:
        print(f"\n[SOAR] Run failed: {e}")

    # Print summary
    cost = await run_obj.get_cost()
    tree = await run_obj.get_agent_tree()

    print()
    print(f"[SOAR] Run {run_obj.run_id} completed")
    print(f"[SOAR] Total cost: ${cost:.4f}")
    if trace:
        print(f"[SOAR] Trace: soar trace {run_obj.run_id}")
    if tree:
        _print_tree(tree, indent=0)


def _cmd_status(settings: Settings, run_id: str):
    """Show run status."""
    from soar.memory.store import MemoryStore
    store = MemoryStore()
    run_data = store.get_run(run_id)
    if not run_data:
        print(f"Run '{run_id}' not found.")
        sys.exit(1)

    print(f"Run:     {run_data['run_id']}")
    print(f"Goal:    {run_data['goal']}")
    print(f"Status:  {run_data['status']}")
    print(f"Budget:  ${run_data['budget']:.2f}")
    print(f"Cost:    ${run_data.get('total_cost', 0):.4f}")
    print(f"Started: {run_data['started_at']}")
    if run_data.get("completed_at"):
        print(f"Ended:   {run_data['completed_at']}")

    agents = store.get_agents(run_id)
    if agents:
        print(f"\nAgents ({len(agents)}):")
        for a in agents:
            print(f"  {a['agent_id'][:8]}  {a['role']:12s}  depth={a['depth']}  "
                  f"status={a['status']}  budget=${a['budget_allocated']:.2f}")

    store.close()


def _cmd_events(settings: Settings, run_id: str, limit: int):
    """Show run events."""
    from soar.memory.store import MemoryStore
    store = MemoryStore()
    events = store.get_events(run_id, limit)
    if not events:
        print(f"No events for run '{run_id}'.")
        store.close()
        return

    for ev in reversed(events):  # chronological order
        ts = ev["timestamp"]
        etype = ev["event_type"]
        agent = ev.get("agent_id", "")[:8] if ev.get("agent_id") else ""
        data = ev.get("data", {})

        detail = ""
        if isinstance(data, dict):
            if "goal" in data:
                detail = f" goal=\"{data['goal'][:50]}\""
            elif "role" in data:
                detail = f" role={data['role']}"
            elif "amount" in data:
                detail = f" ${data['amount']:.2f}"
            elif "feedback" in data:
                detail = f" {data['feedback'][:60]}"

        prefix = f"  {agent}" if agent else ""
        print(f"[{ts}]{prefix} {etype}{detail}")

    store.close()


def _cmd_inject(settings: Settings, run_id: str, message: str):
    """Inject a message (for now just log it — live injection requires running process)."""
    print(f"Injection for live runs not yet implemented.")
    print(f"Message: {message}")
    print(f"Use this when the run is active via the Python API.")


async def _cmd_runs(settings: Settings):
    """List all runs."""
    runtime = Runtime(settings=settings)
    runs = await runtime.list_runs()
    if not runs:
        print("No runs found.")
        return

    print(f"{'Run ID':<20s} {'Status':<12s} {'Cost':>8s} {'Goal'}")
    print("-" * 70)
    for r in runs:
        cost = f"${r.get('total_cost', 0):.2f}"
        goal = r["goal"][:40]
        print(f"{r['run_id']:<20s} {r['status']:<12s} {cost:>8s} {goal}")


async def _cmd_recover(settings: Settings, run_id: str):
    """Recover a crashed run."""
    runtime = Runtime(settings=settings)
    result = await runtime.recover(run_id)
    if not result:
        print(f"Run '{run_id}' not found.")
        sys.exit(1)

    print(f"Recovery result:")
    for k, v in result.items():
        print(f"  {k}: {v}")


def _cmd_escalations(run_id: str):
    """Show escalations for a run."""
    from soar.memory.store import MemoryStore
    store = MemoryStore()
    escalations = store.get_escalations(run_id)
    if not escalations:
        print(f"No escalations for run '{run_id}'.")
        store.close()
        return

    severity_color = {"critical": "\033[1;31m", "warning": "\033[1;33m", "info": "\033[0m"}
    reset = "\033[0m"

    print(f"Escalations for {run_id}:\n")
    broken_tools = set()
    for esc in escalations:
        color = severity_color.get(esc["severity"], "")
        tool_info = f" (tool: {esc['tool_name']})" if esc.get("tool_name") else ""
        target = esc.get("escalated_to", "?")
        if target and len(target) > 8:
            target = target[:8]
        print(f"  {color}[{esc['severity'].upper():>8s}]{reset} "
              f"{esc['agent_id'][:8]} -> {target}{tool_info}")
        print(f"           {esc['message']}")
        if esc.get("tool_name"):
            broken_tools.add(esc["tool_name"])

    if broken_tools:
        print(f"\n\033[1;31mBroken tools: {', '.join(sorted(broken_tools))}\033[0m")

    store.close()


def _cmd_trace(run_id: str, raw: bool):
    """View the trace file for a run."""
    trace_path = Path("data/traces") / f"{run_id}.md"
    if not trace_path.exists():
        # Try partial match
        trace_dir = Path("data/traces")
        if trace_dir.exists():
            matches = [f for f in trace_dir.glob("*.md") if run_id in f.stem]
            if len(matches) == 1:
                trace_path = matches[0]
            elif matches:
                print(f"Multiple traces match '{run_id}':")
                for m in matches:
                    print(f"  {m.stem}")
                return
            else:
                print(f"No trace file found for '{run_id}'.")
                print(f"Available traces:")
                for f in sorted(trace_dir.glob("*.md")):
                    print(f"  {f.stem}")
                return
        else:
            print(f"No trace directory found.")
            return

    content = trace_path.read_text()

    if raw:
        print(content)
    else:
        # Colorized terminal output
        for line in content.splitlines():
            if line.startswith("# "):
                print(f"\033[1;36m{line}\033[0m")  # cyan bold
            elif line.startswith("### "):
                if "error" in line.lower() or "tool_broken" in line.lower():
                    print(f"\033[1;31m{line}\033[0m")  # red
                elif "escalation" in line.lower():
                    print(f"\033[1;31m{line}\033[0m")  # red
                elif "spawn" in line.lower():
                    print(f"\033[1;33m{line}\033[0m")  # yellow
                elif "llm_response" in line.lower():
                    print(f"\033[1;32m{line}\033[0m")  # green
                elif "critic" in line.lower():
                    print(f"\033[1;35m{line}\033[0m")  # magenta
                elif "run_completed" in line.lower():
                    print(f"\033[1;36m{line}\033[0m")  # cyan
                else:
                    print(f"\033[1m{line}\033[0m")  # bold
            elif line.startswith("---"):
                print(f"\033[90m{line}\033[0m")  # gray
            elif line.startswith("**ESCALATION") or line.startswith("**TOOL BROKEN"):
                print(f"\033[1;31m{line}\033[0m")  # red bold
            elif line.startswith("**"):
                print(f"\033[1m{line}\033[0m")  # bold
            else:
                print(line)

    print(f"\n\033[90mTrace file: {trace_path}\033[0m")


def _print_tree(node: dict, indent: int = 0):
    """Print agent tree to terminal."""
    prefix = "  " * indent
    role = node.get("role", "?")
    status = node.get("status", "?")
    budget = node.get("budget_allocated", 0)
    spent = node.get("budget_spent", 0)
    health = node.get("health", "?")

    status_icon = {"alive": "+", "killed": "x", "disabled": "!"}
    icon = status_icon.get(status, "?")

    print(f"{prefix}[{icon}] {role} (${budget:.2f}, spent=${spent:.2f}, {health})")

    for child in node.get("children", []):
        _print_tree(child, indent + 1)


if __name__ == "__main__":
    main()
