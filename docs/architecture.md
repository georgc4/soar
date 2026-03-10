# SOAR Architecture Specification

Version 0.1 — Phase 1 deliverable. Formal definitions of primitives, constraints, data models, protocols, and interfaces.

---

## 1. Core Data Models

### 1.1 AgentNode

The fundamental unit. Every agent in the system is an `AgentNode`.

```python
@dataclass
class AgentNode:
    agent_id: str                    # unique, e.g. "agent-a1b2c3"
    role: str                        # free-form, e.g. "researcher", "writer"
    goal: str                        # natural language goal
    model: str                       # resolved model ID, e.g. "anthropic/claude-haiku-4-5-20251001"
    tools: list[str]                 # tool names available to this agent
    parent_id: str | None            # None for root
    children: list[str]              # child agent_ids
    depth: int                       # 0 = root
    status: AgentStatus              # alive | disabled | killed
    budget_allocated: float          # total budget given by parent
    budget_spent: float              # cumulative cost
    budget_remaining: float          # allocated - spent - children_allocated
    children_allocated: float        # sum of budget given to children
    tasks_completed: int
    tasks_failed: int
    consecutive_failures: int        # for circuit breaker
    created_at: datetime
    disabled_at: datetime | None
    killed_at: datetime | None
```

```python
class AgentStatus(str, Enum):
    ALIVE = "alive"
    DISABLED = "disabled"           # circuit breaker tripped, can be re-enabled
    KILLED = "killed"               # terminal, budget reclaimed
```

### 1.2 Task

```python
@dataclass
class Task:
    task_id: str
    agent_id: str                    # agent that owns this task
    delegated_to: str | None         # child agent_id if delegated
    description: str
    task_type: TaskType | None       # for model routing and critic selection
    status: TaskStatus
    result: Any | None
    cost: float                      # actual LLM cost
    attempts: int                    # total attempts (including retries)
    capability_discoveries: int      # tools synthesized for this task
    created_at: datetime
    completed_at: datetime | None
    cancellation_token: str          # for cleanup on kill
```

```python
class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    DELEGATED = "delegated"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"

class TaskType(str, Enum):
    GOAL_DECOMPOSITION = "goal_decomposition"
    CODE_GENERATION = "code_generation"
    WEB_SEARCH = "web_search"
    SYNTHESIS = "synthesis"
    SIMPLE_EXTRACTION = "simple_extraction"
    PROSE_WRITING = "prose_writing"
    DATA_ANALYSIS = "data_analysis"
    RESEARCH = "research"
```

### 1.3 Event

All state changes emit events. Events are the source of truth for reconstruction.

```python
@dataclass
class Event:
    event_id: str
    run_id: str
    timestamp: datetime
    event_type: EventType
    agent_id: str | None
    task_id: str | None
    data: dict                       # event-specific payload
```

```python
class EventType(str, Enum):
    # Agent lifecycle
    AGENT_SPAWNED = "agent_spawned"
    AGENT_KILLED = "agent_killed"
    AGENT_DISABLED = "agent_disabled"
    AGENT_RE_ENABLED = "agent_re_enabled"

    # Task lifecycle
    TASK_CREATED = "task_created"
    TASK_STARTED = "task_started"
    TASK_DELEGATED = "task_delegated"
    TASK_COMPLETED = "task_completed"
    TASK_FAILED = "task_failed"
    TASK_CANCELLED = "task_cancelled"

    # Critic
    CRITIC_PASS = "critic_pass"
    CRITIC_FAIL = "critic_fail"

    # Capability
    CAPABILITY_REQUESTED = "capability_requested"
    CAPABILITY_DISCOVERED = "capability_discovered"
    CAPABILITY_SYNTHESIS_FAILED = "capability_synthesis_failed"

    # Budget
    BUDGET_ALLOCATED = "budget_allocated"
    BUDGET_RECLAIMED = "budget_reclaimed"
    BUDGET_WARNING = "budget_warning"       # >80% spent

    # Org memory
    ORG_SNAPSHOT_SAVED = "org_snapshot_saved"
    ORG_SNAPSHOT_RETRIEVED = "org_snapshot_retrieved"

    # Run
    RUN_STARTED = "run_started"
    RUN_COMPLETED = "run_completed"
    RUN_PAUSED = "run_paused"
    RUN_RESUMED = "run_resumed"
    USER_INJECTION = "user_injection"
```

### 1.4 OrgSnapshot

Organizational memory record stored after each run.

```python
@dataclass
class OrgSnapshot:
    snapshot_id: str
    goal_description: str
    goal_embedding: list[float]      # for similarity retrieval
    topology: dict                   # serialized agent tree (roles, depths, models, tools)
    tools_synthesized: list[str]     # tools built during this run
    tools_reused: list[str]          # tools from previous runs
    outcome: RunOutcome
    reflections: list[str]           # LLM-generated learnings
    created_at: datetime

@dataclass
class RunOutcome:
    success: bool
    total_cost: float
    duration_seconds: float
    agents_spawned: int
    max_depth_reached: int
    tasks_completed: int
    tasks_failed: int
    quality_score: float | None      # aggregate critic score
```

---

## 2. Primitives

Four operations available to every agent as tools. Enforcement happens at the runtime level, not the LLM level.

### 2.1 spawn(role, goal, tools, budget) → agent_id

Creates a child agent under the calling agent.

**Parameters:**
| Param | Type | Required | Description |
|-------|------|----------|-------------|
| role | str | yes | Human-readable role name |
| goal | str | yes | Natural language goal |
| tools | list[str] | no | Tool names; defaults to parent's tools |
| budget | float | yes | Max spend in USD, deducted from parent |

**Runtime enforcement (not LLM — the runtime rejects):**
1. `parent.depth + 1 <= max_depth` (default 3) → else reject with "max depth reached"
2. `registry.total_alive_agents < max_agents` (default 20) → else reject with "max agents reached"
3. `budget >= min_budget_to_spawn` (default $1.00) → else reject with "insufficient budget"
4. `budget <= parent.budget_remaining` → else reject with "parent cannot fund"
5. All requested tools exist in the tool registry

**Side effects:**
- Creates `AgentNode`, adds to registry
- Deducts budget from parent's pool (`parent.children_allocated += budget`)
- Emits `AGENT_SPAWNED` event
- Resolves model via router (task-type classification of goal, depth fallback)
- Starts agent execution loop in a new asyncio task

**Returns:** `agent_id: str`

### 2.2 delegate(agent_id, task) → task_id

Sends a task to a child agent.

**Parameters:**
| Param | Type | Required | Description |
|-------|------|----------|-------------|
| agent_id | str | yes | Must be a direct child of caller |
| task | str | yes | Natural language task description |

**Enforcement:**
1. `agent_id` must be a direct child of the calling agent
2. Target agent status must be `ALIVE`
3. Target agent must have remaining budget for at least one LLM call

**Side effects:**
- Creates `Task` with `status=DELEGATED`
- Enqueues task in target agent's work queue
- Emits `TASK_DELEGATED` event

**Returns:** `task_id: str`

### 2.3 observe(agent_id) → AgentObservation

Gets status of a child agent.

**Parameters:**
| Param | Type | Required | Description |
|-------|------|----------|-------------|
| agent_id | str | yes | Must be a direct child of caller |

**Returns:**
```python
@dataclass
class AgentObservation:
    agent_id: str
    role: str
    status: AgentStatus
    budget_remaining: float
    budget_spent: float
    tasks_completed: int
    tasks_failed: int
    success_rate: float              # completed / (completed + failed)
    current_task: str | None         # description of in-flight task
    children_count: int
    health: AgentHealth              # healthy | degraded | circuit_broken

class AgentHealth(str, Enum):
    HEALTHY = "healthy"              # success_rate > 50%
    DEGRADED = "degraded"            # success_rate <= 50% over last 5 tasks
    CIRCUIT_BROKEN = "circuit_broken" # 3 consecutive failures, auto-disabled
```

### 2.4 kill(agent_id) → KillResult

Terminates a child agent and reclaims unspent budget.

**Parameters:**
| Param | Type | Required | Description |
|-------|------|----------|-------------|
| agent_id | str | yes | Must be a direct child of caller |

**Enforcement:**
1. `agent_id` must be a direct child of the calling agent
2. Agent must not already be `KILLED`

**Side effects:**
- Recursively kills all descendants (depth-first)
- Cancels all pending/running tasks (via cancellation tokens)
- Reclaims unspent budget: `reclaimed = agent.budget_remaining + sum(descendant.budget_remaining)`
- Returns reclaimed budget to parent: `parent.budget_remaining += reclaimed`
- Sets agent status to `KILLED`
- Emits `AGENT_KILLED` event (one per killed agent)

**Returns:**
```python
@dataclass
class KillResult:
    agents_killed: int               # including descendants
    tasks_cancelled: int
    budget_reclaimed: float
```

---

## 3. Constraints

Enforced at the runtime level. Agents cannot circumvent these regardless of LLM reasoning.

```python
@dataclass
class RuntimeConstraints:
    max_depth: int = 3               # max levels from root (root=0)
    max_agents: int = 20             # total alive agents across the tree
    min_budget_to_spawn: float = 1.0 # minimum budget to create a child
    max_concurrent_llm_calls: int = 5 # semaphore bound
    max_retries_per_task: int = 3     # before marking failed
    max_capability_discoveries_per_task: int = 2
    max_critic_reevaluations_per_output: int = 3
    circuit_breaker_threshold: int = 3  # consecutive failures to auto-disable
    health_window_size: int = 5      # rolling window for success rate
```

These are configurable per run but have sensible defaults. The root agent can update some constraints mid-run via `run.update_constraints()`.

---

## 4. Agent Execution Loop

Every agent (root and spawned) runs the same loop:

```
1. Receive goal (from user for root, from parent via delegate for others)
2. Query org memory: "Has a similar goal been done before?"
   → If yes: receive suggested topology. Prompt includes: "Adopt or adapt."
3. Enter tool-use loop:
   a. Send goal + context + available tools to LLM
   b. LLM returns: text response OR tool calls
   c. If tool calls: execute tools, feed results back, goto (b)
   d. If text response (final answer): exit loop
4. Critic evaluation:
   a. Classify output type (code, prose, data, research)
   b. Run appropriate critic(s)
   c. If PASS: return result to parent (or user)
   d. If FAIL:
      i.   attempts < max_retries → retry with critic feedback (goto 3)
      ii.  critic identifies missing capability AND discoveries < max →
           trigger capability engine → register tool → retry (goto 3)
      iii. exhausted retries/discoveries → escalate to parent as failure
5. On completion/failure: update metrics, emit events
```

The tool-use loop (step 3) is model-agnostic: it works with any provider via LiteLLM. The LLM sees the four primitives (spawn/delegate/observe/kill) plus any domain tools as callable functions.

---

## 5. Model Router

### 5.1 Task-Type Classification

When `spawn()` is called, the router classifies the child's goal:

```python
TASK_TYPE_ROUTING = {
    TaskType.GOAL_DECOMPOSITION: "strategic",
    TaskType.CODE_GENERATION: "coordination",
    TaskType.WEB_SEARCH: "execution",
    TaskType.SYNTHESIS: "coordination",
    TaskType.SIMPLE_EXTRACTION: "execution",
    TaskType.PROSE_WRITING: "coordination",
    TaskType.DATA_ANALYSIS: "coordination",
    TaskType.RESEARCH: "coordination",
}

MODEL_TIERS = {
    "strategic": "anthropic/claude-opus-4-20250514",
    "coordination": "anthropic/claude-sonnet-4-20250514",
    "execution": "anthropic/claude-haiku-4-5-20251001",
}
```

Classification is done by keyword matching first (cheap), with LLM fallback for ambiguous goals.

### 5.2 Depth Fallback

If task type is unknown:
```python
DEPTH_FALLBACK = {0: "strategic", 1: "coordination", 2: "execution"}
# depth >= 3 → "execution"
```

### 5.3 Budget-Aware Downgrade

If the routed model would exceed the agent's remaining budget for even one call:
1. Try next cheaper tier
2. If still over → refuse the spawn

### 5.4 Cost Estimation

Before dispatching a task:
```python
estimated_cost = estimate_tokens(task_description) * model_price_per_token
if estimated_cost > agent.budget_remaining:
    raise BudgetExceededError(estimated_cost, agent.budget_remaining)
```

---

## 6. Critic Layer

### 6.1 Critic Selection

Output type is inferred from the task and its result:

| Output Type | Critic | Measurable Signal |
|-------------|--------|-------------------|
| Code | `CodeCritic` | Syntax valid, passes linting (ruff), type-checks |
| Prose | `ProseCritic` | AI-detection score (perplexity heuristics) |
| Data/Viz | `DataCritic` | Accessibility guidelines, data integrity |
| Research | `ResearchCritic` | Claims have citations, sources are retrievable |
| General | `GeneralCritic` | Completeness vs. original goal (LLM-as-judge) |

### 6.2 Critic Protocol

```python
@dataclass
class CriticResult:
    passed: bool
    score: float                     # 0.0 - 1.0
    feedback: str                    # what's wrong (if failed)
    capability_gap: str | None       # "needs X tool" (triggers discovery)
    critic_type: str
```

### 6.3 Critic → Capability Discovery Trigger

When a critic fails AND identifies a capability gap:
1. Check `task.capability_discoveries < max_capability_discoveries_per_task`
2. Send gap description to capability engine
3. Engine searches web / synthesizes tool
4. Register tool with the agent
5. Re-run task with new tool
6. Re-critique

### 6.4 Safeguards

- Max 2 capability discoveries per task
- Max 3 re-evaluations per output
- If still failing after exhausting both → mark task as failed, escalate to parent
- Parent decides: retry with different approach, restructure (kill/spawn), or accept failure

---

## 7. Capability Engine

Generalized from Hive's `capability_agent.py`. Any agent can invoke it.

### 7.1 Pipeline

```
1. Agent requests capability (natural language: "need email sending API")
2. Engine searches web for providers (web_search tool)
3. Evaluates options: pricing, auth method, rate limits, free tier
4. Selects best option
5. Generates Python wrapper:
   - httpx-based (no SDK dependencies)
   - env vars for secrets only
   - parameters for everything else
   - conforms to BaseTool interface
6. Validates wrapper:
   - ast.parse (syntax)
   - Required patterns (class inherits BaseTool, has execute method)
   - No hardcoded secrets
   - Structural checks
7. Registers in tool registry
8. Optionally shares with entire agent tree (configurable)
```

### 7.2 Integration Lessons

Past integration attempts (successes and failures) are stored and retrieved before new attempts. Prevents repeating the same mistakes.

```python
@dataclass
class IntegrationLesson:
    capability: str                  # what was being integrated
    provider: str                    # API provider
    lesson: str                      # what worked or didn't
    success: bool
    created_at: datetime
```

---

## 8. Organizational Memory

### 8.1 Storage

SQLite database with vector search capability (cosine similarity on embeddings).

### 8.2 Snapshot Lifecycle

1. **Save** — after every run (success or failure):
   - Serialize full agent tree topology
   - Generate embedding of goal description
   - LLM generates reflections: "what worked, what didn't, what to do differently"
   - Store as `OrgSnapshot`

2. **Retrieve** — at the start of every new run:
   - Embed the new goal
   - Cosine similarity search against stored snapshots
   - If similarity > threshold (0.85): return top match
   - Root agent prompt includes: "Similar goal previously used this topology: [snapshot]. Adopt or adapt."

3. **Prune** — periodic cleanup:
   - Remove snapshots older than N days with low similarity to any recent goal
   - Keep all snapshots with `outcome.success == True`

### 8.3 What's Stored in Topology

```python
{
    "root": {
        "role": "coordinator",
        "model_tier": "strategic",
        "tools": ["spawn", "delegate", "observe", "kill", "web_search"],
        "children": [
            {
                "role": "researcher",
                "model_tier": "coordination",
                "tools": ["web_search", "web_fetch"],
                "children": []
            },
            {
                "role": "writer",
                "model_tier": "execution",
                "tools": ["code_write", "humanizer"],
                "children": []
            }
        ]
    }
}
```

---

## 9. Resource Governor

### 9.1 Budget Flow

```
User allocates $50 to run
  → Root gets $50
  → Root spawns researcher with $10
     → Root.budget_remaining = $40, Root.children_allocated = $10
  → Researcher spawns assistant with $3
     → Researcher.budget_remaining = $7, Researcher.children_allocated = $3
  → Researcher killed
     → Reclaim: researcher.budget_remaining ($4 left) + assistant.budget_remaining ($2 left) = $6
     → Root.budget_remaining += $6 → $46
```

### 9.2 Health Tracking

Rolling window of last `health_window_size` (default 5) task outcomes per agent.

```python
def compute_health(agent: AgentNode) -> AgentHealth:
    if agent.consecutive_failures >= circuit_breaker_threshold:
        return AgentHealth.CIRCUIT_BROKEN
    recent = agent.recent_outcomes[-health_window_size:]
    success_rate = sum(1 for o in recent if o) / len(recent) if recent else 1.0
    if success_rate <= 0.5:
        return AgentHealth.DEGRADED
    return AgentHealth.HEALTHY
```

### 9.3 Circuit Breaker

When an agent hits `circuit_breaker_threshold` (3) consecutive failures:
1. Set status to `DISABLED`
2. Emit `AGENT_DISABLED` event
3. Escalate to parent: "agent X has been auto-disabled after 3 consecutive failures"
4. Parent decides: kill and respawn, re-enable with different approach, or absorb tasks

---

## 10. Memory Tiering

### 10.1 Tiers

| Tier | Age | Detail Level | Inclusion |
|------|-----|-------------|-----------|
| Hot | < 2 hours | Full detail | Always in agent context |
| Warm | 2h – 7 days | Summarized | Included when relevant (embedding similarity) |
| Cold | > 7 days | Archived | Retrieved only on explicit query |

### 10.2 Summarize-and-Evict

After every N agent cycles (configurable, default 10):
1. Identify hot memories older than 2 hours
2. Summarize using cheap model (haiku)
3. Move to warm tier
4. Identify warm memories older than 7 days
5. Archive to cold tier (SQLite, query-only)

---

## 11. Error Hierarchy

```python
class SOARError(Exception):
    """Base error."""

class TransientError(SOARError):
    """Rate limit, timeout, temporary network issue. Retry with backoff."""
    max_retries: int = 3
    backoff_base: float = 1.0  # seconds, exponential

class PermanentError(SOARError):
    """Bad config, auth failure, invalid tool. Fail immediately, escalate."""

class ValidationError(SOARError):
    """Ran successfully but output is wrong. Try different approach."""

class BudgetExceededError(PermanentError):
    """Estimated or actual cost exceeds remaining budget."""
    estimated: float
    remaining: float

class ConstraintViolationError(PermanentError):
    """Spawn/delegate would violate runtime constraints."""
    constraint: str
    current_value: Any
    max_value: Any
```

---

## 12. Interface Layer

### 12.1 Python API (primary interface)

```python
from soar import Runtime

# Configure
runtime = Runtime(
    model="anthropic/claude-sonnet-4-20250514",
    max_budget=50.0,
    constraints=RuntimeConstraints(max_depth=3, max_agents=20),
)

# Start a run
run = await runtime.start("make $1000 this month")

# Observe
tree = await run.get_agent_tree()       # full tree with status
events = await run.get_events(limit=50) # recent events
cost = await run.get_cost()             # total, per-agent, burn rate

# Intervene
await run.inject("kill product-builder, reallocate budget to newsletter")
await run.pause()
await run.resume()
await run.update_constraints(max_agents=5)

# Stream events
async for event in run.stream_events():
    print(event)
```

### 12.2 CLI (wraps API)

```bash
soar run "make $1000 this month" --budget 25 --max-agents 10
soar status <run_id>
soar events <run_id> [--follow]
soar tree <run_id>
soar cost <run_id>
soar inject <run_id> "kill agent-3"
soar pause <run_id>
soar resume <run_id>
```

### 12.3 Dashboard (FastAPI + WebSockets)

Endpoints:
```
GET  /api/runs                    # list runs
GET  /api/runs/{id}               # run detail
GET  /api/runs/{id}/tree          # agent tree
GET  /api/runs/{id}/events        # event log
GET  /api/runs/{id}/cost          # cost breakdown
POST /api/runs/{id}/inject        # user injection
POST /api/runs/{id}/pause
POST /api/runs/{id}/resume
WS   /ws/runs/{id}/events         # real-time event stream
GET  /api/org-memory              # browse org snapshots
GET  /api/tools                   # tool registry
```

---

## 13. Concurrency Model

```python
# Bounded parallelism for LLM calls
sem = asyncio.Semaphore(max_concurrent_llm_calls)

async def bounded_llm_call(agent: AgentNode, messages: list[dict]) -> dict:
    async with sem:
        return await llm_provider.complete(
            model=agent.model,
            messages=messages,
            tools=agent.tools,
        )

# Agent execution as asyncio tasks
async def run_agent(agent: AgentNode):
    while agent.status == AgentStatus.ALIVE and agent.has_work():
        task = await agent.work_queue.get()
        try:
            result = await execute_task(agent, task)
            await handle_result(agent, task, result)
        except TransientError:
            await retry_with_backoff(agent, task)
        except PermanentError as e:
            await escalate_to_parent(agent, task, e)
```

Each spawned agent gets its own `asyncio.Task`. The semaphore prevents overwhelming the LLM API. Task cancellation propagates via `asyncio.Task.cancel()` + cancellation tokens.

---

## 14. Persistence

### 14.1 SQLite Schema (core tables)

```sql
-- Agent tree state
CREATE TABLE agents (
    agent_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    role TEXT NOT NULL,
    goal TEXT NOT NULL,
    model TEXT NOT NULL,
    parent_id TEXT,
    depth INTEGER NOT NULL,
    status TEXT NOT NULL,
    budget_allocated REAL NOT NULL,
    budget_spent REAL NOT NULL,
    created_at TEXT NOT NULL,
    killed_at TEXT
);

-- Events (append-only log)
CREATE TABLE events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    agent_id TEXT,
    task_id TEXT,
    data TEXT NOT NULL  -- JSON
);
CREATE INDEX idx_events_run ON events(run_id, timestamp);

-- Org memory
CREATE TABLE org_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    goal_description TEXT NOT NULL,
    goal_embedding BLOB NOT NULL,    -- numpy array serialized
    topology TEXT NOT NULL,          -- JSON
    tools_synthesized TEXT NOT NULL, -- JSON array
    tools_reused TEXT NOT NULL,      -- JSON array
    outcome TEXT NOT NULL,           -- JSON
    reflections TEXT NOT NULL,       -- JSON array
    created_at TEXT NOT NULL
);

-- Tool registry
CREATE TABLE tools (
    tool_name TEXT PRIMARY KEY,
    source TEXT NOT NULL,             -- "bootstrap" | "synthesized"
    code TEXT,                        -- Python source for synthesized tools
    provider TEXT,                    -- API provider name
    created_at TEXT NOT NULL,
    last_used_at TEXT
);

-- Integration lessons
CREATE TABLE integration_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    capability TEXT NOT NULL,
    provider TEXT NOT NULL,
    lesson TEXT NOT NULL,
    success INTEGER NOT NULL,
    created_at TEXT NOT NULL
);

-- Memory tiers
CREATE TABLE memory (
    memory_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    agent_id TEXT,
    tier TEXT NOT NULL,               -- "hot" | "warm" | "cold"
    content TEXT NOT NULL,
    embedding BLOB,
    created_at TEXT NOT NULL,
    promoted_at TEXT,                 -- when moved to current tier
    expires_at TEXT                   -- when to move to next tier
);
```

---

## 15. File-to-Module Mapping

```
soar/
├── core/
│   ├── primitives.py       # spawn(), delegate(), observe(), kill() implementations
│   ├── registry.py         # AgentRegistry: tree management, constraint checks
│   ├── governor.py         # ResourceGovernor: budget cascade, health, circuit breaker
│   ├── router.py           # ModelRouter: task-type classification, tier fallback
│   └── runner.py           # RunManager: execution loop, event stream, user injection
├── capability/
│   ├── engine.py           # CapabilityEngine: discover, synthesize, validate, register
│   ├── critics.py          # CriticLayer: type inference, critic selection, discovery trigger
│   └── skills.py           # SkillLibrary: embedding-based tool retrieval (Voyager-style)
├── memory/
│   ├── org_memory.py       # OrgMemory: snapshot, embed, retrieve, prune
│   ├── tiered.py           # TieredMemory: hot/warm/cold management, eviction
│   └── store.py            # SQLite persistence layer
├── llm/
│   ├── provider.py         # LLMProvider: LiteLLM wrapper, cost tracking
│   └── tool_loop.py        # ToolLoop: model-agnostic tool-use execution
├── interface/
│   ├── cli.py              # CLI: soar run/status/events/inject/pause/resume
│   ├── api.py              # FastAPI: REST + WebSocket endpoints
│   └── dashboard.py        # Web UI serving
└── tools/
    └── bootstrap/          # Built-in tools: web_search, web_fetch, code_write, etc.
```
