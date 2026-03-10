# SOAR - Self-Organizing Agent Runtime

A runtime that takes a goal and a budget and figures out the rest.

SOAR discovers its own team structure (spawn/kill agents), its own toolbox (synthesize tools mid-task), and its own quality criteria (critics that trigger capability discovery) — all under resource constraints. **The agent graph is the output, not the input.**

## Why This Exists

Every existing multi-agent framework holds at least one variable fixed: organizational topology, tool capabilities, or evaluation criteria. SOAR co-adapts all three at runtime.

This is a research project targeting top ML venues (NeurIPS/ICML/ICLR), not a product.

## Architecture

```
Goal + Budget
    │
    ▼
┌─────────────────────────────────────────┐
│  Root Agent (strategic tier)            │
│  - Decomposes goal into sub-tasks       │
│  - Spawns child agents                  │
│  - Allocates budget to children         │
│  - Observes children, kills failures    │
│                                         │
│  ┌──────────┐  ┌──────────┐            │
│  │ Agent A   │  │ Agent B   │  ...      │
│  │ (coord)   │  │ (exec)    │           │
│  │           │  │           │           │
│  │ ┌──────┐  │  └──────────┘           │
│  │ │Agt A1│  │                          │
│  │ └──────┘  │                          │
│  └──────────┘                           │
└─────────────────────────────────────────┘
    │
    ▼
Output + Org Snapshot (saved to memory for future runs)
```

### Five Primitives

All agent interactions go through five runtime-enforced primitives:

| Primitive | What It Does | Constraints |
|-----------|-------------|-------------|
| `spawn` | Create a child agent with role, goal, model, budget | max_depth=3, max_agents=20, min_budget=$0.10 |
| `delegate` | Send a task to a child | Must be direct parent |
| `observe` | Get child's status, health, output | Must be direct parent |
| `get_result` | Block until child finishes, get output + critic score | Must be direct parent |
| `kill` | Terminate child + descendants, reclaim budget | Recursive |

### Closed Loops

Three feedback loops drive the system's behavior:

1. **Critic loop:** Agent output → task-type-specific critic → pass/fail → retry with feedback or escalate
2. **Capability loop:** Critic identifies gap → capability engine discovers/builds tool → re-evaluate
3. **Escalation loop:** Agent fails → parent decides (re-delegate, replace, absorb) → root fails → human

## Docs

The docs focus on patterns for building agentic systems, not just SOAR's API:

- **[Observability](docs/observability.md)** — How to watch a system that builds itself at runtime. Event architecture, tracing, agent health, budget tracking.
- **[Evaluation](docs/evaluation.md)** — How to evaluate multi-agent systems. Inline critics, LLM-as-judge, heuristics, benchmark methodology, what actually works and what doesn't.
- **[Human-in-the-Loop](docs/human-in-the-loop.md)** — Where humans add value in autonomous systems. Escalation hierarchy, pause/resume, the decision framework for when to gate vs. observe.
- **[Architecture](docs/architecture.md)** — Formal specification of SOAR's internals.

## Project Structure

```
soar/
├── core/           # Primitives, registry, router, runner, tracer
├── capability/     # Critic layer, capability discovery engine
├── memory/         # Organizational memory, tiered memory, SQLite store
├── llm/            # LiteLLM provider, tool execution loop
├── interface/      # CLI
└── tools/          # Built-in tools (code, file, search, web)

experiments/        # GAIA benchmark + comparison harness
paper/              # LaTeX paper + references
docs/               # Architecture + pattern docs
```

## Stack

- Python 3.11+, async throughout
- **LiteLLM** for model abstraction (not tied to any single provider)
- **Pydantic** for data models
- **SQLite** for event persistence and organizational memory
- Model-agnostic: default is Opus (strategic) → Sonnet (coordination) → Haiku (execution), but parent agents choose children's model tier at spawn time

## Quick Start

```bash
# Install
pip install -e .

# Set up API keys
cp .env.example .env  # add your ANTHROPIC_API_KEY

# Run an experiment (dry-run with mock LLM)
python -m experiments.harness --mode dry-run

# Run for real
python -m experiments.harness --mode live --experiment research --budget 3.0

# Run GAIA benchmark
python -m experiments.gaia.run --mode soar --levels 1 --limit 5
```

## Status

- Phase 1-4: Complete (architecture, implementation, integration)
- Phase 5: In progress (experiments, GAIA evaluation)
- Phase 6: Paper writing
- Phase 7: Open source release

## License

Research project. License TBD on open source release.
