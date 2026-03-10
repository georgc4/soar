# SOAR — Self-Organizing Agent Runtime

## What This Is

A runtime that takes a goal and a budget and figures out the rest.

It discovers its own team structure (spawn/kill agents), its own toolbox (synthesize tools mid-task), and its own quality criteria (critics that trigger capability discovery) — all under resource constraints. **The agent graph is the output, not the input.**

## Why Build This

**Primary purpose: research + personal use.** Not a product. Not a startup.

1. **Research paper.** Publish the architecture at a top venue (NeurIPS/ICML/ICLR). The contribution — co-adapting topology, tools, and evaluation at runtime on real tasks — is a genuine gap in the literature. The paper establishes credibility in agentic AI regardless of what foundation companies ship next.

2. **Personal superpower.** Point SOAR at real goals: "make $1000 this month," "build and backtest a momentum trading strategy," "write a literature review." The system figures out the team, finds the tools, evaluates its own output, and remembers what worked. Not a toy — a thing that does real work for its operator.

3. **Knowledge.** Building this makes you one of the few people who deeply understands multi-agent architecture from the inside. That expertise is valuable independent of the artifact.

**What this is NOT:**
- Not a product to sell. The market for agentic frameworks is crowded (CrewAI, Agno, AutoGen) and foundation companies will eventually ship native versions of self-organizing agents.
- Not competing with Claude/Codex. Those are the underlying engines. SOAR is an architecture that runs on top of them.
- Not trying to "fix" LLMs. LLMs are still sycophantic, still hallucinate, still need guardrails. SOAR's architecture compensates for these limitations (adversarial patterns, critics, governance) but doesn't cure them.

**Honest limitations:**
- The critic layer catches measurable quality problems (lint failures, AI-detection scores, test failures). It cannot reliably catch sycophancy, subtle logical errors, or "the vibes are off."
- Organizational memory helps on repeat goals but the system still makes bad decisions on novel goals — it's an LLM making judgment calls, not an oracle.
- Foundation companies are sprinting. Anthropic already has sub-agents in Claude Code. The window between "this is research" and "this is a native feature" may be 6-18 months. The paper captures the contribution permanently; the code's shelf life is uncertain.
- Every design gap we don't anticipate (model routing was one) will surface during implementation. The spec is a starting point, not a complete blueprint.

**Contribution (one sentence):** The first unified runtime where organizational topology, tool capabilities, and evaluation criteria are co-adapted at runtime under resource constraints — evaluated on real-world task execution, not benchmarks.

## Origin

SOAR is a generalization of [Hive](~/hive), an autonomous business discovery & operation system. Hive has a hardcoded 3-layer hierarchy (Board → CEO → Agent) with runtime tool synthesis (`capability_agent.py`) and budget governance. SOAR strips out the business-specific scaffolding, replaces the hardcoded hierarchy with emergent self-organization, and adds organizational memory and a critic→discovery loop.

The key design insight came from a meta-observation: while designing SOAR, the human designer (with AI assistance) missed an obvious component (model routing). The system being designed — with its critic layer — would have caught this flaw automatically, because a critic checking the design against the stated "resource governance" requirement would have flagged that all agents using the same expensive model violates budget efficiency. **The system we're building would be better at designing itself than we were at designing it.** This validates the core thesis: self-evaluation loops catch gaps that top-down planners miss.

---

## Why This Is Novel

### The Gap

Every existing framework and academic system holds at least one of these variables fixed: organizational topology, tool capabilities, or evaluation criteria.

| System | Emergent Org | Tool Synthesis | Self-Eval→Discovery | Org Memory | Resource Gov | Real Tasks |
|--------|-------------|---------------|---------------------|------------|-------------|------------|
| G-Designer (ICML '25) | YES (GNN) | NO | NO | YES (trained GNN) | NO | NO (benchmarks) |
| AgentConductor (Feb '26) | YES (RL DAGs) | NO | NO | YES (RL policy) | NO | NO (benchmarks) |
| MASS (Google '25) | YES | NO | NO | YES | NO | NO (benchmarks) |
| HiVA (Aug '25) | YES | NO | NO | YES (Bayesian) | NO | NO (benchmarks) |
| Voyager (Fan '23) | NO | YES | YES | YES (skills) | NO | Minecraft only |
| ADAS (ICLR '25) | YES (offline) | NO | NO | YES (archive) | NO | NO (benchmarks) |
| CrewAI / Agno / AutoGen | NO (human-defined) | NO | NO | Partial | NO | YES |
| Hive (predecessor) | NO (hardcoded) | YES | NO | Partial | YES | YES |
| **SOAR** | **YES** | **YES** | **YES** | **YES** | **YES** | **YES** |

### The Closed Loop (Nobody Has This)

```
Agent produces output
  → Critic evaluates (LLM-as-judge)
  → FAIL: "output has quality problem X"
  → Can agent fix with current tools? → retry
  → Agent lacks capability? → trigger capability engine
      → Search web for tool / synthesize API wrapper
      → Re-run with new tool
      → Re-critique
  → Still failing? → escalate to parent → parent may restructure (kill/spawn different agents)
```

The loop connects three self-modification channels: **tool synthesis** (build what you need), **org restructuring** (change the team), and **quality discovery** (identify problems you didn't know you had). No existing system connects all three.

### Key Differentiators vs. Prior Art
1. **Tool synthesis integrated with org discovery** — no existing system combines these
2. **Real-world execution** — every prior emergent-org system is benchmark-only
3. **Resource governance** — budget/depth/count constraints integrated with self-organization
4. **The full closed loop** — critic → capability gap → tool discovery OR org restructuring → re-evaluation

### On Shelf Life

Foundation companies are incorporating useful agentic patterns fast (skills, memory, sub-agents, planning — all started as community solutions, then got shipped natively). Self-organizing hierarchies will likely follow. The paper captures the contribution permanently. The code is a personal tool with uncertain longevity. Build for the knowledge and the paper, not for an exit.

---

## Architecture

### Core Primitives

Four tools available to every agent in the system:

- **`spawn(role, goal, tools, budget)`** — create a sub-agent. Enforces depth/count/budget constraints at the primitive level (runtime rejects, not LLM decides).
- **`delegate(agent_id, task)`** — send work to a sub-agent. Validates agent is alive.
- **`observe(agent_id)`** — get status: success_rate, cost_spent, tasks_completed, current_task, health.
- **`kill(agent_id)`** — terminate sub-agent, cancel in-flight tasks, reclaim unspent budget to parent.

Constraints:
```
max_depth: 3              # no agent more than 3 levels from root
max_agents: 20            # total across the tree
min_budget_to_spawn: $1   # can't spawn if you can't fund it
```

The only thing you create is the root agent. Everything else — how many sub-agents, what they're called, what they do, how deep the tree goes — emerges from the LLM reasoning about how to decompose its goal.

### Four Novel Components

#### 1. Capability Engine (from Hive, generalized)
Runtime tool synthesis. When any agent in the tree hits a task it can't do:
- Search web for relevant APIs
- Evaluate options (pricing, auth, capabilities)
- Generate Python wrapper code
- Validate the wrapper
- Register it as a tool available to the requesting agent (and optionally the whole tree)

Source: generalized from `hive/tools/capability_agent.py` (~549 lines). The key change: any dynamically spawned agent can invoke it, not just CEO-spawned ones.

#### 2. Organizational Memory
After a goal completes (or fails), snapshot the full agent tree:

```python
@dataclass
class OrgSnapshot:
    goal_description: str
    goal_embedding: list[float]       # for similarity retrieval
    topology: dict                    # tree structure: roles, depths, model assignments
    tools_synthesized: list[str]      # tools built during this run
    tools_reused: list[str]           # tools from previous runs
    outcome: dict                     # success, cost, duration, quality score
    reflections: list[str]            # what worked, what didn't
```

On a new goal: embed it, vector search past snapshots, suggest the topology if similar.
Root agent gets: "Similar goal previously used: [topology]. Adopt or adapt."

**This is the biggest novel contribution.** No existing system remembers organizational topology indexed by goal similarity for runtime retrieval. Prior systems (G-Designer, ADAS) learn statistical patterns during training — they don't store and retrieve explicit blueprints.

#### 3. Critic Layer
Output critics run before results go to parent or user. Task-type-specific rubrics:
- Code: does it pass linting/type checks?
- Prose: does it sound machine-generated?
- Data: does the viz follow accessibility guidelines?
- Research: are claims properly cited?

The key innovation: **critic failures don't just cause retries — they trigger tool discovery.** "This prose sounds AI-generated" → capability engine searches for a humanizer tool → applies it → re-evaluates.

Safeguards: max 2 capability discoveries per task, max 3 re-evaluations per output. If still failing, escalate to parent.

**Honest limitation:** Critics are LLMs judging LLM output. They catch measurable failures (lint, tests, detection scores) reliably. They catch subtle quality issues (sycophancy, logical gaps, "vibes") unreliably. The architecture compensates (adversarial agent patterns, multi-critic consensus) but doesn't eliminate this fundamental constraint.

#### 4. Resource Governor
- Budget flows downward on spawn (parent allocates from its own pool)
- Cost estimated BEFORE task dispatch using routed model's pricing
- Depth, agent count, budget enforced at primitive level
- Agent health tracking: success rate over rolling window → auto-flag/disable broken agents
- Circuit breaker: 3 consecutive failures → auto-disable, escalate to parent

### Model Router

The system knows what models are available and routes tasks to the right one.

**v1 — Task-type routing with tier fallback:**
```python
runtime = Runtime(
    models={
        "strategic": "anthropic/claude-opus-4-20250514",       # root-level planning
        "coordination": "anthropic/claude-sonnet-4-20250514",  # delegation, synthesis
        "execution": "anthropic/claude-haiku-4-5-20251001",    # leaf tasks, search
    },
    task_type_routing={
        "goal_decomposition": "strategic",
        "code_generation": "coordination",
        "web_search": "execution",
        "synthesis": "coordination",
        "simple_extraction": "execution",
    },
    depth_fallback={0: "strategic", 1: "coordination", 2: "execution"},
)
```

When `spawn()` is called: classify sub-agent's goal → look up model → fall back to depth-based tier if unknown → pass model to new agent.

Cost estimation uses routed model's pricing. If over budget → try cheaper tier → if still over → refuse.

**v2 — Learned routing (stretch goal):**
Org memory snapshots include model assignments per agent node. On retrieval: "Last time, researcher agents needed sonnet because haiku failed multi-paper synthesis." System adjusts routing based on historical performance.

### Interface Layer

Three surfaces, layered:

**API (bottom):**
```python
from soar import Runtime

runtime = Runtime(model="anthropic/claude-sonnet-4-20250514", max_budget=50.0)
run = await runtime.start("make $1000 this month")

tree = await run.get_agent_tree()
events = await run.get_events(limit=50)
cost = await run.get_cost()

await run.inject("kill product-builder, reallocate budget to newsletter-operator")
await run.pause()
await run.resume()
await run.update_constraints(max_agents=5)
```

**CLI (wraps API):**
```bash
soar run "make $1000 this month" --budget 25 --max-agents 10
soar status <run_id>
soar events <run_id>
soar inject <run_id> "kill agent-3"
soar pause <run_id>
soar resume <run_id>
```

**Dashboard (FastAPI + websockets):**
- Real-time agent tree visualization
- Event stream
- Cost tracking (total, per-agent, burn rate)
- Org memory browser
- Intervention controls (pause, inject, kill, adjust constraints)

**Example run output:**
```
$ soar run "make $1000 this month" --budget 30

[00:00] root started (budget: $30.00, model: opus)
[00:05] root → web_search("low-cost online revenue strategies march 2026")
[00:12] root → spawn(researcher, "evaluate top 3 opportunities", budget=$4, model: sonnet)
[00:25] researcher → completed: newsletter, digital product, freelance copywriting
[00:26] root → spawn(newsletter-lead, "launch newsletter, get 100 subs", budget=$10, model: sonnet)
[00:26] root → spawn(product-lead, "create and list digital product on gumroad", budget=$10, model: sonnet)
[00:27] newsletter-lead → spawn(writer, "write 3 newsletter issues", budget=$4, model: haiku)
[00:27] newsletter-lead → spawn(growth, "acquire subscribers via reddit/twitter", budget=$4, model: haiku)
[00:30] growth → request_capability("email list management API")
[00:33] capability_engine → synthesized mailchimp_api_wrapper → registered
[00:35] product-lead → spawn(builder, "create python cheatsheet PDF", budget=$3, model: haiku)
[00:36] product-lead → spawn(seller, "set up gumroad listing + copy", budget=$3, model: haiku)
[00:40] seller → request_capability("gumroad storefront API")
[00:43] capability_engine → synthesized gumroad_api_wrapper → registered
[01:10] writer → draft_issue_1 complete
[01:11] critic(draft_issue_1, type="prose") → FAIL: "reads as AI-generated"
[01:12] capability_engine → searching for "text humanizer tool"
[01:15] capability_engine → found humanizer skill → registered
[01:16] writer → revised with humanizer
[01:17] critic(revised_draft) → PASS
[02:00] builder → PDF complete, 12 pages
[02:01] critic(PDF, type="digital_product") → PASS
[02:30] root → observe(newsletter-lead): 47 subs, $6.20 spent
[02:31] root → observe(product-lead): listing live, 0 sales, $4.80 spent
[03:00] root → all agents completed initial tasks. Cost: $22.40. Agents: 7. Tools: 3.

Org snapshot saved. Next "make money online" goal will start from this topology.
```

---

## Context Management (Why This Beats a 26,000-line CLAUDE.md)

A core problem in agentic engineering: agents drown in irrelevant context. Users accumulate rules, skills, memory, and preferences until the agent is reading 14 markdown files before writing a line of code.

SOAR solves this architecturally:
- **Each spawned agent is a fresh context.** The root agent's market research doesn't pollute the leaf agent writing email copy. spawn() is effectively "new session, scoped to exactly what you need."
- **Memory tiering prevents accumulation.** Hot (2 hours, full detail) → warm (7 days, summarized) → cold (archived, query-only). No unbounded growth.
- **Critics replace manual contracts.** Instead of the user writing `{TASK}_CONTRACT.md` files to define task completion, the critic layer evaluates output against rubrics. The agent can't return results to its parent until the critic passes.
- **Separation of research and implementation is structural.** The root agent naturally decomposes: spawn a researcher to evaluate options (fills its context with research), spawn an implementer with the specific decision (clean context, no alternatives). No rule needed — the architecture enforces it.

What this does NOT replace: individual agent preferences (code style, formatting, testing conventions). Those still go in rules/skills per agent type. SOAR operates at the organizational layer above individual agent behavior.

---

## Robustness (Lessons from Hive + VisionClaw Analysis)

### True Async Execution
Hive runs CEOs and tasks sequentially with sleep delays. SOAR uses bounded parallelism:
```python
sem = asyncio.Semaphore(5)  # max 5 in-flight LLM calls
async def bounded_execute(agent, task):
    async with sem:
        return await agent.execute(task)
await asyncio.gather(*[bounded_execute(a, t) for a, t in ready_tasks])
```

### Error Hierarchy
```python
class TransientError: pass   # rate limit, timeout → retry with backoff
class PermanentError: pass   # bad config, auth failure → fail, escalate
class ValidationError: pass  # ran but output wrong → try different approach
```

### Memory Tiering
```
Hot (last 2 hours):   full detail, included in every agent context
Warm (last 7 days):   summarized by cheap model, included when relevant
Cold (older):         archived in SQLite, retrieved on explicit query only
```
Summarize-and-evict runs after every N agent cycles. Prevents context bloat.

### Task Cancellation & Cleanup
- Each dispatched task gets a cancellation token
- On agent kill: cancel all pending, flush state, reclaim budget
- On crash: reconcile in-flight tasks on restart (don't lose completed results)

### Agent Health Tracking
- Rolling window of last N task outcomes per agent
- Success rate < 50% over last 5 tasks → flag to parent
- 3 consecutive failures → auto-disable, escalate (circuit breaker)

---

## What to Keep from Hive

| File/Module | Keep? | Notes |
|-------------|-------|-------|
| `hive/tools/capability_agent.py` | **YES — crown jewel** | Generalize so any agent can invoke it |
| `hive/tools/registry.py` | YES | Dynamic tool registration pattern |
| `hive/tools/bootstrap/` | YES | Core tools: web_search, code_write, memory_* |
| `hive/models/task.py` | YES | TaskGraph + DAG execution (make truly parallel) |
| `hive/state/memory.py` | YES | SQLite storage — add tiering/eviction |
| `hive/config.py` | YES | Pydantic settings |
| `hive/database.py` | YES | SQLite wrapper |
| `hive/orchestrator/graph_runner.py` | PARTIAL | Keep DAG logic, rewrite for true async |

## What to Drop from Hive

| File/Module | Why |
|-------------|-----|
| `hive/board/board.py` | Hardcoded role → replaced by root agent + spawn |
| `hive/ceo/ceo.py` | Hardcoded role → replaced by root agent + spawn |
| `hive/board/prompts.py`, `hive/ceo/prompts.py` | No hardcoded role prompts |
| `hive/board/opportunity_scout.py` | Becomes a general-purpose tool |
| `hive/llm_client.py` | Replace with LiteLLM wrapper |
| `hive/factory/agent_factory.py` | Replace with own tool-use loop over LiteLLM |

---

## Dependency Stack

```
SOAR
│
├── Core (novel — build from scratch)
│   ├── Primitives: spawn, delegate, observe, kill
│   ├── Organizational memory (snapshot/retrieve topologies)
│   ├── Critic layer → capability discovery trigger
│   ├── Resource governor (budget, depth, agent limits)
│   └── Model router (task-type routing, learned routing)
│
├── Capability engine (from hive, generalized)
│   └── capability_agent.py
│
├── Patterns (study papers, reimplement cleanly)
│   ├── Reflexion-style self-evaluation
│   ├── Voyager-style skill retrieval (embed + similarity search over past tools)
│   └── ADAS-style topology archive (but runtime, not design-time)
│
└── Infrastructure (off-the-shelf)
    ├── LiteLLM (model abstraction — 100+ providers, model-agnostic)
    ├── Pydantic (structured output, validation)
    ├── SQLite (state persistence)
    └── FastAPI (dashboard/API)
```

## Repository Structure

```
soar/
├── soar/
│   ├── core/
│   │   ├── primitives.py       # spawn, delegate, observe, kill
│   │   ├── registry.py         # agent tree management
│   │   ├── governor.py         # resource constraints + cost estimation
│   │   ├── router.py           # model routing (task-type + depth fallback)
│   │   └── runner.py           # main execution loop + event stream
│   ├── capability/
│   │   ├── engine.py           # tool discovery & synthesis (from hive)
│   │   ├── critics.py          # output evaluation + discovery trigger
│   │   └── skills.py           # skill library (Voyager-style retrieval)
│   ├── memory/
│   │   ├── org_memory.py       # topology snapshots + embedding + retrieval
│   │   ├── tiered.py           # hot/warm/cold memory management
│   │   └── store.py            # SQLite persistence
│   ├── llm/
│   │   ├── provider.py         # LiteLLM wrapper
│   │   └── tool_loop.py        # model-agnostic tool-use execution loop
│   ├── interface/
│   │   ├── cli.py              # soar run / status / events / inject
│   │   ├── api.py              # FastAPI endpoints
│   │   └── dashboard.py        # web UI (tree, events, cost, org memory)
│   └── tools/
│       └── bootstrap/          # built-in tools (web_search, code_write, etc.)
├── experiments/
│   ├── business/               # "make $1000 this month"
│   ├── research/               # "write a literature review on X"
│   └── trading/                # "build a momentum trading strategy"
├── paper/
│   └── main.tex
└── examples/
    ├── minimal.py
    └── custom_critics.py
```

---

## Implementation Phases

### Phase 1: Architecture Design & Paper Outline (Weeks 1–2)
- Define primitives, constraints, interface layer
- Write paper outline
- Compile full reference list

### Phase 2: Extract & Generalize from Hive (Weeks 2–4)
- Port capability_agent, registry, bootstrap tools, task models, memory, config
- Drop Board/CEO/prompts/opportunity_scout
- Replace llm_client with LiteLLM wrapper
- Build model router v1 (task-type + depth fallback)
- Build own tool-use execution loop (replacing Claude Agent SDK dependency)

### Phase 3: Build the Four Novel Components (Weeks 4–8)
- Primitives & agent registry (spawn/delegate/observe/kill + constraint enforcement)
- Organizational memory (OrgSnapshot, embedding, vector search, topology suggestion)
- Critic layer (task-type rubrics, critic→capability discovery trigger, safeguards)
- Resource governor (budget cascading, cost estimation, health tracking, circuit breaker)

### Phase 4: Integration & Robustness (Weeks 8–10)
- True async execution (semaphore-bounded parallelism)
- Error hierarchy (transient/permanent/validation)
- Memory tiering (hot/warm/cold with summarize-and-evict)
- Task cancellation tokens & crash recovery

### Phase 5: Experiments (Weeks 10–13)
- Three goal types: business automation, research task, trading strategy
- Personal use goal: `soar run "make $1000 this month" --budget 30`
- Three baselines: fixed hierarchy (hive), flat agent, human-designed crews
- Metrics: completion rate, cost, time, org efficiency, org memory benefit, tool discovery rate
- Key hypothesis: different goals → different topologies; org memory → 30%+ cost/time reduction on repeat goals
- Stretch: model router v2 (learned routing via org memory)

### Phase 6: Paper (Weeks 13–16)
- Structure: problem → contribution → method → experiments → results → discussion
- Target: NeurIPS, ICML, ICLR (agent systems track); arXiv preprint for visibility
- Title: "Self-Organizing Agent Architectures: Emergent Hierarchy, Capability Synthesis, and Organizational Memory in LLM-Based Multi-Agent Systems"

### Phase 7: Open Source Release (Weeks 14–16, overlapping)
- Clean repository with examples
- CLI + API + dashboard
- Documentation

---

## Key References

**Emergent organization:**
- G-Designer (ICML '25): GNN-generated task-adaptive topologies
- AgentConductor (Feb '26): RL-trained DAG generation
- MASS (Google '25): interleaved topology+prompt optimization
- HiVA (Aug '25): Bayesian self-organized hierarchy with STEV operators
- FIRMHIVE ('25): recursive Tree of Agents
- Organized-LLM-Agents (NeurIPS '24): emergent leadership via Criticize-Reflect
- MAS-ZERO (NeurIPS '25, Salesforce): inference-time MAS design
- ARG-Designer (Jul '25): autoregressive graph generation from task queries
- MaAS (ICML '25 Oral): agentic supernet with query-dependent sampling
- ReDel ('25): Bayesian recursive delegation
- EvoAgent (NAACL '25): automatic multi-agent generation via evolution

**Tool synthesis:**
- Voyager (Fan et al., '23): skill library, compositional memory
- LATM (Cai et al., '23): LLMs as Tool Makers

**Self-evaluation:**
- Reflexion (Shinn et al., NeurIPS '23): verbal reinforcement learning
- Agent-as-a-Judge ('24): agentic evaluation frameworks

**Architecture search:**
- ADAS (Hu, Lu, Clune — ICLR '25): meta-agent search with agent archive
- AgentBreeder (ICLR '25): evolutionary scaffold search with MAP-Elites
- AgentSquare (ICLR '25): modularized agent search
- EvoMAS (Feb '26): evolutionary MAS generation

**Memory:**
- G-Memory (NeurIPS '25): hierarchical graph memory for MAS
- Agent Workflow Memory ('24): reusable workflow patterns

**Resource management:**
- AIOS (Mei et al., COLM '25): agent OS with scheduling and resource management

**Position papers:**
- "Topological Structure Learning Should Be A Research Priority for LLM-Based MAS" (May '25) — explicitly calls out the gap SOAR fills

---

## Verification Plan

### Unit Tests
- Primitives respect depth/count/budget limits; kill reclaims budget; observe returns accurate metrics
- Org memory stores/retrieves topology snapshots; similarity search returns relevant patterns
- Critics produce consistent scores; critic failure triggers capability discovery (not just retry)
- Governor prevents over-budget execution; constraints cascade through hierarchy
- Model router classifies task types correctly; falls back to depth tiers; respects budget on model selection

### Integration Tests
- End-to-end: goal → spawn agents → delegate → produce output → snapshot topology
- Tool synthesis: agent encounters missing capability → engine discovers/builds tool → agent uses it
- Org memory: same goal twice → second run uses stored topology → completes faster/cheaper
- Multi-model: same goal with Claude, GPT-4o, Llama → verify model-agnostic behavior
- Closed loop: critic fails → triggers capability discovery → tool synthesized → re-evaluation passes
- Resource governance: run with tight budget → verify system stays within constraints

### Experiment Validation
- 3 goal types each run to completion
- Different organizational structures emerge for different goals (quantify structural differences)
- Org memory measurably improves second-run performance (target: 30%+ cost/time reduction)
- Baselines run successfully for fair comparison
- Resource governance keeps all runs within budget
- Personal use test: "make $1000 this month" produces actionable output with real tool integrations
