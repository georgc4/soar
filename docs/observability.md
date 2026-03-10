# Observability in Agentic Systems

How do you watch a system that builds itself at runtime? You can't predefine dashboards for an org chart that doesn't exist yet. SOAR's approach: **events are the source of truth**, traces are the human interface, and health is computed — not reported.

This doc covers the patterns, not the API. If you're building an agentic system and need to know what's happening inside it, this is the playbook.

---

## The Core Problem

Traditional observability assumes you know your topology in advance. You instrument services, define metrics, build dashboards. Agentic systems break this assumption completely:

- **The topology is emergent.** Agents spawn other agents. You don't know how many there will be, what they'll do, or how deep the hierarchy goes until runtime.
- **The work is recursive.** An agent's "tool call" might be another agent's entire lifecycle. A single user goal produces a tree of sub-goals with independent execution.
- **Failure is structural, not just functional.** An agent isn't just "up or down" — it might be alive but degraded, circuit-broken, or silently producing bad output that only a critic can catch.

SOAR's answer: instrument the primitives, not the agents.

---

## Event Architecture

Every meaningful state change emits a typed event. There are 30+ event types across six categories:

### Agent Lifecycle
```
AGENT_SPAWNED → AGENT_DISABLED → AGENT_RE_ENABLED → AGENT_KILLED
```
Every agent that exists was spawned by a parent (or is root). Every agent that stops was killed by its parent or disabled by the circuit breaker. No agent silently disappears.

### Task Lifecycle
```
TASK_CREATED → TASK_STARTED → TASK_COMPLETED | TASK_FAILED | TASK_CANCELLED
                            → TASK_DELEGATED (→ child agent)
```
Tasks are the unit of work. Delegation creates a parent-child dependency chain that's fully observable.

### Budget
```
BUDGET_ALLOCATED (spawn) → BUDGET_WARNING (>80% spent) → BUDGET_RECLAIMED (kill)
```
Every dollar is tracked. Budget flows down (parent → child on spawn) and back up (child → parent on kill). The 80% warning is a signal, not a gate — the system keeps running but the event is there for anything listening.

### Evaluation
```
CRITIC_PASS | CRITIC_FAIL → CAPABILITY_REQUESTED → CAPABILITY_DISCOVERED | CAPABILITY_SYNTHESIS_FAILED
```
The critic layer isn't just quality control — it's an observability surface. Every evaluation produces a score, feedback, and optionally a capability gap identifier. This is how you know *why* an agent's output was rejected, not just *that* it was.

### Escalation
```
ESCALATION (agent → parent) → ESCALATION_TO_HUMAN (root → operator)
TOOL_BROKEN (threshold crossed)
```
Escalations flow upward through the hierarchy. When they reach root, they become human-visible. Critical escalations can auto-pause the entire run.

### Run Control
```
RUN_STARTED → RUN_PAUSED → RUN_RESUMED → RUN_COMPLETED
USER_INJECTION (human → root agent context)
```

### Event Persistence

Events are persisted to SQLite with a schema that supports time-range queries per run:

```sql
CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    run_id   TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    agent_id TEXT,
    task_id  TEXT,
    data     TEXT DEFAULT '{}'
);
CREATE INDEX idx_events_run ON events(run_id, timestamp);
```

The `data` field is a JSON payload — different per event type. This means you can build arbitrary queries: "show me all critic failures for agents at depth > 1" or "total cost by model tier."

### Why Events, Not Metrics

Metrics are aggregations. Events are facts. In a system where the topology changes during execution, pre-aggregated metrics are either wrong or incomplete. Events let consumers build whatever view they need *after the fact*.

The tradeoff: events are verbose. A complex run might produce thousands of events. That's fine — they're append-only, cheap to store, and easy to filter.

---

## Tracing

Events are for machines. Traces are for humans.

The `RunTracer` writes an incremental markdown file to `data/traces/{run_id}.md`. Every LLM call, tool execution, critic evaluation, spawn, kill, and escalation gets a timestamped entry:

```markdown
### [  3.2s] agent_started
**Agent:** `a1b2c3` | **Role:** researcher | **Model:** claude-haiku | **Budget:** $0.50 | **Depth:** 2
**Goal:** Find 3 papers on emergent organization in multi-agent systems

---
### [  4.1s] llm_response
**Agent:** `a1b2c3` | Cost: $0.0012 | Tokens: 423→156
**Tool calls:**
- `web_search({"query": "emergent organization multi-agent LLM 2024"})`

---
### [  6.8s] critic
**Agent:** `a1b2c3` | **FAIL** | Score: 0.45
Feedback: No citations or references found. Research output should cite sources.
Capability gap: `web_scraper`
```

### Key Design Decisions

**Incremental writes.** Entries are appended to the file as they happen, not buffered. If the system crashes mid-run, you still have everything up to the crash point.

**Relative timestamps.** Every entry shows seconds since run start, not wall clock time. This makes it easy to see "the critic fired 2 seconds after the LLM responded" without doing timezone math.

**Disableable.** `tracer.disable()` stops all tracing. The experiment harness disables tracing by default for performance-sensitive benchmark runs and enables it with `--trace`.

**Markdown format.** Not JSON, not protobuf. Traces are meant to be read by humans debugging a run. Markdown renders in any editor, GitHub, or browser.

---

## Agent Health Model

Health isn't self-reported. Agents don't know they're degraded. Health is computed externally by the registry based on observable behavior.

### Three States

| State | Condition | Effect |
|-------|-----------|--------|
| `HEALTHY` | Success rate > 50% in recent window | Normal operation |
| `DEGRADED` | Success rate <= 50% in recent window | Observable but no automatic action |
| `CIRCUIT_BROKEN` | N consecutive failures (default: 3) | Agent disabled, no new tasks |

### The Circuit Breaker Pattern

```python
def record_task_outcome(self, agent_id, success, cost):
    agent.budget_spent += cost
    agent.recent_outcomes.append(success)

    if success:
        agent.consecutive_failures = 0
    else:
        agent.consecutive_failures += 1
        if agent.consecutive_failures >= threshold:
            agent.status = DISABLED
            emit(AGENT_DISABLED, reason="circuit_breaker")
```

This is borrowed from microservices (Hystrix, resilience4j) but applied to agents. The insight: an agent that keeps failing is worse than no agent — it burns budget and produces garbage. Disabling it lets the parent reallocate.

### The Observe Primitive

Parent agents don't have direct access to child state. They use the `observe` primitive, which returns a structured snapshot:

```python
AgentObservation(
    agent_id="a1b2c3",
    role="researcher",
    status=ALIVE,
    budget_remaining=0.32,
    budget_spent=0.18,
    tasks_completed=2,
    tasks_failed=1,
    success_rate=0.67,
    current_task="Find papers on X",
    children_count=0,
    health=HEALTHY,
    output=None,  # populated when done
)
```

This is deliberate information hiding. A parent sees what it needs to make management decisions (health, budget, task status) but not the raw internals (message history, tool call details). This prevents parent agents from micromanaging.

---

## Budget Tracking

Every agent has three budget numbers:

```python
budget_allocated:     float  # what parent gave it
budget_spent:         float  # cumulative LLM cost
children_allocated:   float  # what it gave to children

@property
def budget_remaining(self):
    return budget_allocated - budget_spent - children_allocated
```

Budget flows are fully observable:
- **Down:** When `spawn(budget=X)` is called, parent's `children_allocated` increases by X, child gets `budget_allocated = X`.
- **Up:** When `kill()` is called, child's `budget_remaining` is reclaimed to parent.
- **Warning:** When any agent crosses 80% spend, a `BUDGET_WARNING` event fires.

### Cost Attribution

Every LLM call returns actual cost (via LiteLLM's token counting). The tool loop aggregates this:

```python
ToolLoopResult(
    content="...",
    cost=0.0034,           # total LLM cost for this loop
    input_tokens=1523,
    output_tokens=412,
    tool_calls_made=3,
    iterations=2,          # number of LLM round-trips
)
```

This flows into `agent.budget_spent`, which flows into the event stream, which flows into the trace. End-to-end cost attribution from a single LLM call to the total run cost.

### Why Budget Is an Observability Surface

Budget isn't just governance. It's the best proxy for "how much work happened." In agentic systems, you can't measure progress directly (the goal is open-ended), but you can measure resource consumption. An agent that's spent 90% of its budget with 0 tasks completed is a signal worth seeing.

---

## Agent Tree Serialization

The registry can serialize the full agent tree at any point:

```python
def get_tree(self) -> dict:
    return {
        "agent_id": "root",
        "role": "coordinator",
        "model_tier": "strategic",
        "status": "alive",
        "budget_allocated": 5.0,
        "budget_spent": 0.42,
        "health": "healthy",
        "children": [
            {
                "agent_id": "a1b2c3",
                "role": "researcher",
                "model_tier": "execution",
                "health": "degraded",
                "children": []
            },
            ...
        ]
    }
```

This tree snapshot is used for:
1. **Organizational memory** — saved after each run, indexed by goal embedding, retrieved for similar future goals.
2. **Experiment metrics** — the harness records topology per run for comparison across modes.
3. **Human inspection** — the trace file includes the tree at run completion.

---

## Putting It Together: What Good Observability Looks Like

For an agentic system, you need to answer these questions:

1. **What's happening right now?** → Events (real-time stream of typed state changes)
2. **What happened in this run?** → Traces (human-readable timeline with costs and decisions)
3. **Is this agent healthy?** → Health model (computed from outcomes, not self-reported)
4. **Where did the money go?** → Budget tracking (per-agent, per-call, per-run)
5. **What's the structure?** → Tree serialization (snapshot of the emergent hierarchy)
6. **Did it work?** → Critic results (task-type-specific evaluation with scores and feedback)

The key insight: **don't try to observe agents, observe the primitives.** Every spawn, delegate, observe, and kill is a fact. Every LLM call has a cost. Every critic evaluation has a score. Build your understanding from these atoms, not from agents' self-descriptions.
