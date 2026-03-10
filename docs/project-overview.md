# SOAR — Self-Organizing Agent Runtime

## What is it?

SOAR is a runtime that takes a **goal** and a **budget** and figures out the rest. It spawns its own agent hierarchy, discovers its own tools mid-task, and evaluates its own output quality — all under resource constraints. The agent graph is the output, not the input.

Built in Python on top of LiteLLM (model-agnostic). Generalized from [Hive](https://github.com/cgeorges/hive), a prior system with a hardcoded 3-layer hierarchy.

## Why does it exist?

**Research paper** targeting a top ML venue (NeurIPS/ICML/ICLR). The contribution: the first runtime where organizational topology, tool capabilities, and evaluation criteria are all co-adapted at runtime under resource constraints. Every prior system holds at least one of those fixed.

**The closed loop nobody else has:**
```
Agent output → Critic evaluates → FAIL →
  Can fix with current tools? → retry
  Lacks a capability? → synthesize tool from web/API → re-run → re-critique
  Still failing? → escalate to parent → parent restructures (kill/spawn agents)
```

This connects three self-modification channels: tool synthesis, org restructuring, and quality discovery.

## Architecture (30-second version)

- **5 primitives:** `spawn`, `delegate`, `observe`, `get_result`, `kill`
- **Constraints:** max_depth=3, max_agents=20, min_budget=$0.10
- **Model routing:** Opus (strategic) → Sonnet (coordination) → Haiku (execution), parent picks child tier
- **Critics:** LLM-as-judge per task type, trigger capability discovery on failure
- **Org memory:** embeds past run topologies, retrieves similar structures for new goals
- **Everything is async**, type-hinted, Pydantic models, events as source of truth

## Stack

Python 3.11+, LiteLLM, Pydantic, SQLite, FastAPI, asyncio

## Current status

| Phase | Status | What |
|-------|--------|------|
| 1. Architecture spec | Done | Formal spec, paper outline, literature review |
| 2. Core porting from Hive | Done | All modules extracted and generalized |
| 3. Novel components | Done | Critic→capability loop, org memory, model routing, tool synthesis |
| 4. Integration & robustness | Done | Tiered memory, retry/escalation, cancellation, crash recovery, CLI |
| 5. Experiments | **In progress** | GAIA benchmark evaluation |
| 6. Paper writing | Next | |
| 7. Open source release | Later | |

## Benchmark results (GAIA, March 4 2026)

GAIA is the standard benchmark for general AI assistants (ICLR 2024). 165 validation tasks across 3 difficulty levels.

| Mode | Level 2 (15 tasks) | Level 3 (5 tasks) |
|------|-------------------|-------------------|
| SOAR (multi-agent) | **11/15 (73%)** | 0/5 (0%) |
| Single agent baseline | 9/15 (60%) | 0/5 (0%) |

SOAR wins on L2 through task decomposition, parallel code execution, and breaking the single-agent iteration ceiling. L3 was wiped out by infrastructure issues (sub-agent crashes, search API failures) — see `docs/gaia-failure-analysis.md` for the full breakdown and 11 identified fixes.

## What's next

1. **Fix infrastructure bugs** identified in GAIA analysis (search fallback, error handling, router fix)
2. **Re-run GAIA** with fixes, targeting L2 >80% and L3 >30%
3. **Run domain experiments** (business tasks, research tasks, trading)
4. **Write the paper** — architecture + ablation study (SOAR vs. single-agent vs. fixed-hierarchy)

## Key files

| File | What |
|------|------|
| `SOAR.md` | Master spec (~480 lines) |
| `docs/architecture.md` | Formal architecture specification |
| `docs/gaia-failure-analysis.md` | Detailed benchmark failure analysis |
| `paper/main.tex` | Paper outline |
| `experiments/gaia/run.py` | GAIA benchmark harness |
| `soar/core/runner.py` | Main execution loop |
| `soar/core/router.py` | Model routing |
| `soar/capability/engine.py` | Tool synthesis engine |
| `soar/capability/critics.py` | LLM-as-judge evaluation |
