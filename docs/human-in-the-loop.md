# Human-in-the-Loop Patterns for Agentic Systems

The question isn't whether humans should be in the loop. It's *where*.

Too many checkpoints and you've built a fancy autocomplete. Too few and the system silently burns $50 on garbage before you notice. SOAR's approach: **humans are an escalation target, not a gate.** The system runs autonomously but has structured points where it surfaces problems upward until they reach a person.

---

## The Escalation Hierarchy

SOAR has a three-level escalation chain that mirrors how real organizations handle problems:

```
Agent fails
  → Retry with backoff (TransientError: rate limits, timeouts)
  → Feed critic feedback back to agent (ValidationError: bad output)
  → Trigger capability discovery (critic identifies a tool gap)
  → Escalate to parent agent (exhausted retries / permanent error)
    → Parent decides: re-delegate, spawn different agent, or escalate further
      → Root agent escalation → HUMAN
```

### Level 1: Agent Self-Recovery

Before anything reaches a parent, agents handle their own problems:

**Transient errors** (rate limits, network timeouts): Retry with exponential backoff (2s, 5s, 15s). Up to 3 attempts before escalating.

**Critic failures:** The critic feeds back specific feedback as a user message:
```
CRITIC FEEDBACK (your previous answer was rejected, score 0.35):
No citations or references found. Research output should cite sources.

Please revise your answer based on this feedback. Do additional research
if needed, then provide a corrected final answer.
```

The agent sees the feedback and re-runs with the additional context. Up to 3 critic retries before escalation.

**Capability gaps:** When a critic identifies a missing capability (e.g., `capability_gap: "pdf_reader"`), the capability engine attempts to discover, build, and register a new tool. If successful, the agent re-runs with the new tool available. Up to 2 capability discoveries per task.

### Level 2: Parent Agent Resolution

When an agent exhausts self-recovery, it escalates to its parent. The escalation is:
1. Queued in `_pending_escalations[parent_id]`
2. Injected into the parent's tiered memory with tags `["escalation", severity]`
3. The parent sees it in context at its next iteration

The parent agent — an LLM — then decides what to do:
- Kill the failing child and spawn a replacement with different parameters
- Re-delegate the task to an existing healthy child
- Absorb the task and do it directly
- Escalate further up the chain

This is the *interesting* level. The parent doesn't follow rules — it makes a judgment call. Sometimes it makes bad calls. That's okay. The system has circuit breakers to prevent infinite loops.

### Level 3: Human Escalation

When the root agent (depth 0) needs to escalate, it goes to the human operator:

```python
if agent.parent_id is None:
    # Root agent — escalate to human
    emit(ESCALATION_TO_HUMAN, severity=escalation.severity, message=...)

    if severity == CRITICAL and auto_pause_on_critical:
        await self.pause()
```

The human sees:
- What went wrong (the escalation message)
- The severity level (INFO / WARNING / CRITICAL)
- Which agent originated the problem
- The current state of the run (paused or continuing)

---

## Where to Put Humans: A Decision Framework

Based on building and running SOAR, here's when human involvement adds value and when it doesn't:

### Humans Add Value At:

**Goal specification.** The most important human decision is the input. "Make $1000 this month" vs. "Make $1000 this month using only legal methods that don't require upfront capital" are very different goals, and the system can't know the constraints unless you specify them.

**Budget allocation.** How much to spend is a human decision. The system will spend whatever you give it. Setting the budget is setting the ambition level.

**Critical escalation review.** When the system hits something it genuinely can't handle — a tool that requires manual authentication, a task that requires judgment the LLM can't make, a constraint it didn't anticipate — pause and let a human look.

**Post-run review.** After a run completes, reading the trace file is the highest-ROI human activity. You see exactly what happened: which agents were spawned, what they tried, where they failed, what the critics thought. This feeds back into better goal specification and system configuration for the next run.

**Topology review (occasionally).** If the system consistently spawns inefficient hierarchies for a class of goals, a human can review the organizational memory snapshots and either inject better topology suggestions or adjust the constraints (max_depth, max_agents, min_budget_to_spawn).

### Humans Don't Add Value At:

**Per-agent output approval.** If you're reviewing every agent's output before it's accepted, you've eliminated the value of the system. The critic layer exists for this.

**Spawn decisions.** Should the system spawn a researcher or a coder for this sub-task? The LLM makes this call. It's often wrong. But human approval of every spawn decision would make the system 10x slower with marginal improvement.

**Tool call approval.** Web searches, code execution, file reads — these happen hundreds of times per run. Gate them at the permission level (sandboxing, network allowlists), not the individual call level.

**Retry decisions.** A transient error should be retried automatically. A human doesn't need to approve "yes, retry that rate-limited API call."

---

## The Pause/Resume Mechanism

SOAR supports run-level pause and resume:

```python
async def pause(self):
    self._paused = True
    emit(RUN_PAUSED)

async def resume(self):
    self._paused = False
    emit(RUN_RESUMED)
```

When paused, every agent's execution loop blocks:
```python
while self._paused:
    await asyncio.sleep(1)
```

**When to auto-pause:**
- Critical escalation reaches human level (configurable via `escalation_auto_pause_on_critical`)
- Budget exhausted on a critical-path agent
- Circuit breaker trips on the root agent

**What a human can do while paused:**
- Read the trace file to understand what happened
- Inspect the agent tree to see current topology
- Inject a message into the root agent's context (via `run.inject("...")`)
- Kill or reconfigure agents (if exposed via CLI/API)
- Resume when ready

### Message Injection

The `inject()` method lets a human add a message to the root agent's context:

```python
async def inject(self, message: str):
    root = self.registry.get_root()
    if root:
        emit(USER_INJECTION, agent_id=root.agent_id, data={"message": message})
```

This is a mid-run course correction. If you see the system heading in the wrong direction (via traces or events), you can steer it without restarting.

---

## Tool Failure Detection

Humans don't need to watch for broken tools. The system detects them:

```python
# Track consecutive failures per tool per agent
if failure_count >= tool_failure_threshold:
    broken_tools.add(tool_name)
    emit(TOOL_BROKEN, tool_name=tool_name, failure_count=count)
```

Once a tool is marked broken, agents stop using it. The event is observable, so a human *can* investigate, but the system doesn't wait for them.

**Smart failure classification:** Not all errors are tool failures. The system distinguishes:
- "Unsupported content type" → informational, tool worked fine
- "Not found" → informational, query returned empty
- Network error, auth failure, crash → real tool failure, count it

---

## Designing Your Own Human-in-the-Loop Strategy

If you're building an agentic system, here's the framework:

### 1. Default to Autonomous, Add Gates for Irreversibility

If an action is reversible and cheap (web search, code generation, file write to sandbox), let it happen. If an action is irreversible or expensive (sending email, making a purchase, deploying code), gate it.

SOAR's primitives are all reversible: spawn (can kill), delegate (can cancel), write (sandboxed). The one irreversible resource is budget — once spent on LLM calls, it's gone.

### 2. Use Escalation Severity to Filter Human Attention

Not everything deserves human attention. Severity levels let you set thresholds:
- **INFO:** Logged, visible in trace. No human action needed.
- **WARNING:** Prominent in trace. Human should review post-run.
- **CRITICAL:** Auto-pause (if configured). Human should review immediately.

### 3. Make the System Observable, Not Approvable

The temptation is to add approval gates ("human, should I spawn this agent?"). Resist it. Instead, make the system *observable* so humans can intervene when they see something wrong, rather than blocking on approval for every action.

Traces, events, and the agent health model are observability surfaces. Pause/resume and inject are intervention mechanisms. Together, they let a human be in the loop without being in the *critical path*.

### 4. Budget Is Your Best Gate

If you're worried about runaway costs, don't add approval gates — set a lower budget. The budget constraint is enforced at the primitive level (spawn fails if budget insufficient). A $2.00 run literally cannot spend $2.01.

This is cheaper (in human time) and more reliable than asking a human to approve each spawn. The human sets the budget once; the system self-governs within it.

### 5. Post-Run Review > In-Run Approval

Reading a trace file after a run takes 5 minutes and gives you complete understanding of what happened. Approving actions mid-run takes 10x longer and gives you fragmented context.

For non-critical workloads, the best human-in-the-loop pattern is: set goal, set budget, run, review trace, adjust for next run. Save real-time intervention for production systems where the cost of a bad outcome is high.

---

## What SOAR Gets Right (and Wrong)

**Right:**
- Escalation follows the hierarchy naturally — agents escalate to parents, parents to their parents, root to human.
- Auto-pause on critical escalation prevents runaway behavior.
- Budget is a hard constraint, not a suggestion.
- Tool failure detection is automatic and doesn't require human monitoring.

**Could be better:**
- Message injection is infrastructure-only — no CLI or UI for mid-run injection yet.
- No approval workflow for specific action types (e.g., "pause before any agent makes an external API call").
- No notification mechanism beyond logging — a production system would want webhooks or push notifications for CRITICAL escalations.
- The line between WARNING and CRITICAL is drawn by the escalating agent (an LLM), which means severity classification is itself imperfect.

These are known gaps, not design flaws. The architecture supports all of them; they just need implementation.
