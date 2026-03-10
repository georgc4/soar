# Evaluating Agentic Systems

Evaluating a single LLM call is well-understood: compare output to a reference, compute BLEU/ROUGE/exact-match, done. Evaluating an agentic *system* — where multiple agents collaborate, spawn each other, synthesize tools, and produce emergent behavior — is a fundamentally different problem.

This doc covers how SOAR approaches evaluation at every level, and more broadly, how to think about evaluating agentic systems.

---

## Why Standard Evaluation Breaks

### The Output Problem
A single-agent system produces one output. A multi-agent system produces a tree of intermediate outputs, each evaluated by critics, some triggering capability discovery, some escalated. The "final answer" is just the root agent's last response — but the quality of that answer depends on decisions made three levels deep in the hierarchy.

### The Attribution Problem
When a multi-agent run fails, *which agent* failed? Was it the root that decomposed the goal poorly? The researcher that missed a source? The critic that passed bad output? The capability engine that built a broken tool? Evaluation has to operate at multiple granularities simultaneously.

### The Baseline Problem
What do you compare against? A single agent with the same budget? A single agent with a better model? A fixed hierarchy? The same system on a different run (non-determinism)? Every baseline has a different cost profile, so raw accuracy comparisons are misleading without cost normalization.

---

## SOAR's Evaluation Layers

Evaluation happens at four distinct levels, each with different mechanisms and purposes.

### Layer 1: Inline Critics (Per-Agent Output)

Every agent's output is evaluated before it's accepted. The critic is selected by task type:

| Task Type | Critic | What It Checks |
|-----------|--------|----------------|
| `CODE_GENERATION` | `critique_code` | Syntax (ast.parse), length, placeholder stubs |
| `PROSE_WRITING` | `critique_prose` | Word count, AI-detection heuristics, LLM quality judge |
| `RESEARCH` | `critique_research` | Citations, hedging vs. absolute claims, depth |
| Everything else | `critique_general` | Length, LLM-as-judge for goal alignment |

**The critic loop:**
```
Agent produces output
    → Critic evaluates
    → PASS (score >= 0.6): accept, emit CRITIC_PASS
    → FAIL:
        → capability_gap identified? → trigger capability engine → re-evaluate
        → no gap? → feed feedback back to agent → re-run (up to 3 retries)
        → exhausted retries? → escalate to parent or accept with low score
```

This isn't post-hoc evaluation. It's *inline* — the critic result affects the system's behavior in real time. A failing critic can trigger tool synthesis, agent re-runs, or escalation.

### Layer 2: LLM-as-Judge

For task types where heuristics aren't enough (prose quality, goal alignment), SOAR uses an LLM as the evaluator. The judge receives:

```
System: You are an output quality critic. Your PRIMARY job is to check
whether the answer ACTUALLY ANSWERS the specific question that was asked.

CRITICAL CHECKS (in order of importance):
1. ANSWER-QUESTION ALIGNMENT: Does the final answer directly answer
   what was asked?
2. REASONING QUALITY: Is the reasoning logical and well-supported?
3. COMPLETENESS: Does it address all parts of the question?
```

The judge returns structured JSON: `{score, passed, feedback, capability_gap}`.

**Why this works better than you'd expect:**

The LLM-as-judge pattern has a reputation for being unreliable. In practice, the failure modes are specific and manageable:

1. **Sycophancy.** Judges tend to be too nice. SOAR's system prompt is adversarial on purpose: it tells the judge to focus on answer-question alignment *first*, and explicitly says to fail outputs that transform or paraphrase what was asked for.

2. **Cost.** The judge runs on the cheapest model tier (Haiku). A judge call costs ~$0.001. Running it on every agent output is cheap compared to the cost of accepting bad output and having a parent agent waste budget on garbage.

3. **Circularity.** "You're using an LLM to evaluate an LLM." Yes. The judge isn't checking factual accuracy — it's checking structural alignment (did the agent answer what was asked) and basic quality (is this obviously incomplete or off-topic). These are things LLMs are actually good at, even cheap ones.

**Where LLM-as-judge fails:**
- Subtle factual errors (the judge doesn't have ground truth)
- Sycophantic reasoning chains that sound good but are wrong
- Domain-specific quality (code that compiles but has logic bugs)

For these, you need heuristic critics or external validation (tests, benchmarks).

### Layer 3: Heuristic Critics

Some quality signals don't need an LLM:

**Code critic** — `ast.parse()` catches syntax errors with 100% accuracy, zero cost, zero latency. Placeholder detection (TODO/FIXME/pass stubs) catches a common LLM failure mode where the model outlines code structure but doesn't fill in the implementation.

**AI-detection heuristics** — A cheap scoring function that checks for:
- Em-dash overuse (>3 per text)
- AI filler phrases ("it's worth noting", "delve", "tapestry", "landscape")
- Excessive bullet points (>10)
- Rule-of-three patterns ("X, Y, and Z" appearing 3+ times)
- Uniform paragraph lengths (low variance = AI-generated)
- Sycophantic openers ("I'd be happy to", "Certainly!")

If the AI-detection score > 0.7, the critic fails the output and sets `capability_gap = "text_humanizer"` — triggering the capability engine to synthesize a humanization tool.

**Research critic** — Checks for citations (regex: `[1]`, `(Author, YYYY)`, URLs), hedging language (good: "suggests", "may", "appears"), and absolute claims (bad: "always", "proves", "definitely"). Research without citations or with unsupported absolutes gets flagged.

### Layer 4: Benchmark Evaluation (GAIA)

For system-level evaluation, SOAR uses the GAIA benchmark (ICLR 2024): 165 tasks across 3 difficulty levels with known correct answers.

**The harness:**
```python
# Exact-match scoring with normalization
def check_answer(predicted, expected):
    return normalize(predicted) == normalize(expected)

def normalize(text):
    return text.lower().strip().replace(",", "").replace(".", "")
```

**Three comparison modes:**

| Mode | Description | Why |
|------|-------------|-----|
| `soar` | Full emergent hierarchy, critics, capability engine | The real system |
| `flat` | Single agent, no spawning, cheapest model | Cost-equivalent baseline |
| `fixed` | 2-level hierarchy, max 5 agents | Hive-style fixed topology |

The comparison isn't just accuracy. The metrics matrix includes:

```
cost, agents_spawned, max_depth, tasks_completed, tasks_failed,
tools_synthesized, duration, topology_shape
```

This lets you answer questions like: "SOAR got 60% accuracy at $2.34/task with 4.2 agents average. Flat got 45% at $0.89/task. Fixed got 55% at $1.67/task. Is the extra cost worth the accuracy gain?"

---

## How to Actually Evaluate Your Agentic System

Based on building SOAR, here's what I'd recommend for anyone building multi-agent systems:

### 1. Evaluate at Every Level Simultaneously

Don't just check final output. Instrument the intermediate steps:
- Did the root agent decompose the goal well? (Check sub-goals against original)
- Did workers produce quality outputs? (Critic scores per agent)
- Did the system waste resources? (Budget efficiency: cost per completed task)
- Did the hierarchy make sense? (Topology depth/breadth vs. task complexity)

### 2. Separate Correctness from Efficiency

Two orthogonal axes:
- **Correctness:** Did the system produce the right answer?
- **Efficiency:** How much did it cost to get there?

A system that gets 100% accuracy at $50/task is useless. A system that gets 30% at $0.01/task is also useless. Plot the Pareto frontier and pick your operating point.

### 3. Use Multiple Baselines

Every system looks good if you only compare it to nothing. SOAR compares against:
- **Flat (single agent):** Is multi-agent even helping?
- **Fixed hierarchy:** Is emergent organization better than pre-planned?
- **Same system, different models:** Is this a model quality effect or an architecture effect?

### 4. Account for Non-Determinism

LLM outputs are stochastic. Run each configuration multiple times and report variance. A system that scores 70% +/- 20% is very different from one that scores 65% +/- 3%.

### 5. Measure What the System Does, Not Just What It Produces

Track these meta-metrics:
- **Spawn rate:** How many agents per goal? (Over-spawning wastes budget, under-spawning underutilizes hierarchy)
- **Escalation rate:** How often do problems bubble up? (Too many = poor capability matching, too few = problems being swallowed)
- **Critic pass rate:** What fraction of outputs pass on first try? (Low = bad task routing or model quality, high = critic is too lenient)
- **Capability discovery rate:** How often does the system need new tools? (Measures self-sufficiency)
- **Topology depth vs. task complexity:** Does the system scale hierarchy with task difficulty? (The whole point of emergent organization)

### 6. Build Your Evaluation Into the System

SOAR's critics aren't a testing framework bolted on afterward. They're part of the runtime — every agent output is evaluated before acceptance, and evaluation failures trigger behavioral changes (retries, capability discovery, escalation).

This is the key architectural insight: **evaluation should be a closed loop, not an open one.** When your evaluation system can't just score output but can *change the system's behavior* in response to scores, it becomes a core component of the runtime, not just a test suite.

---

## The Honest Limitations

What SOAR's evaluation *can't* catch:

- **Sycophancy.** An agent that agrees with bad premises will produce output that sounds good and passes LLM-as-judge. The system has no ground truth for "is this reasoning actually correct?"

- **Subtle factual errors.** The research critic checks for citations and hedging but can't verify that cited papers exist or that claims are accurate.

- **Emergent misalignment.** The system could develop a topology that "works" (passes critics) but does so by gaming the evaluation criteria rather than actually solving the problem. This is the evaluation version of Goodhart's Law.

- **The vibes.** Some outputs are technically correct, pass all checks, and still feel wrong. There's no critic for that.

The mitigation: human-in-the-loop at critical decision points. See [human-in-the-loop.md](./human-in-the-loop.md).
