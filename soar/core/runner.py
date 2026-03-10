"""Runner: the main execution loop that ties everything together.

Takes a goal and budget, creates the root agent, runs agents as asyncio tasks,
handles the critic->capability discovery loop, and produces org snapshots.

Phase 4 additions:
- Retry with backoff for TransientError
- Escalation for PermanentError
- Critic re-evaluation loop with safeguards
- Task cancellation via asyncio
- Crash recovery (persist in-flight state, reconcile on restart)
- Memory tiering integration
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import datetime, timezone
from typing import Any

from soar.capability.critics import evaluate
from soar.capability.engine import CapabilityEngine
from soar.config import Settings
from soar.core.registry import AgentRegistry
from soar.core.router import ModelRouter, classify_task_type
from soar.llm.provider import LLMProvider
from soar.llm.tool_loop import tool_use_loop
from soar.memory.org_memory import OrgMemory
from soar.memory.store import MemoryStore
from soar.memory.tiered import TieredMemory
from soar.models import (
    AgentNode,
    AgentStatus,
    Escalation,
    EscalationSeverity,
    Event,
    EventType,
    PermanentError,
    RunOutcome,
    Task,
    TaskStatus,
    TransientError,
    ValidationError,
)
from soar.core.tracer import RunTracer
from soar.tools.base import BaseTool
from soar.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)

RETRY_DELAYS = [2, 5, 15]


def _now() -> datetime:
    return datetime.now(timezone.utc)


class Run:
    """A single SOAR run. Created by Runtime.start()."""

    def __init__(
        self,
        run_id: str,
        goal: str,
        budget: float,
        registry: AgentRegistry,
        tool_registry: ToolRegistry,
        provider: LLMProvider,
        router: ModelRouter,
        capability_engine: CapabilityEngine,
        org_memory: OrgMemory,
        store: MemoryStore,
        settings: Settings,
    ):
        self.run_id = run_id
        self.goal = goal
        self.budget = budget
        self.registry = registry
        self.tool_registry = tool_registry
        self.provider = provider
        self.router = router
        self.capability_engine = capability_engine
        self.org_memory = org_memory
        self.store = store
        self.settings = settings

        self._agent_tasks: dict[str, asyncio.Task] = {}
        self._semaphore = asyncio.Semaphore(settings.max_concurrent_llm_calls)
        self._started_at = time.time()
        self._paused = False
        self._stop_event = asyncio.Event()

        # Escalation state
        self._escalations: list[Escalation] = []
        self._pending_escalations: dict[str, list[Escalation]] = {}
        self._tool_failures: dict[str, dict[str, int]] = {}  # {agent_id: {tool_name: count}}
        self._broken_tools: set[str] = set()
        self._tiered_memory = TieredMemory(
            provider=provider,
            model=settings.model_execution,
        )
        self.tracer = RunTracer(run_id)

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    async def run(self):
        """Execute the full run: create root, run agents, save snapshot."""
        # Persist run start
        self.store.create_run(self.run_id, self.goal, self.budget, _now().isoformat())
        self.registry._emit(EventType.RUN_STARTED, data={"goal": self.goal, "budget": self.budget})

        # Check org memory for similar past runs
        topology_suggestion = await self.org_memory.suggest_topology(self.goal)

        # Create root agent
        root_model = self.router.route(self.goal, depth=0)
        root_tools = ["spawn", "delegate", "observe", "get_result", "kill", "escalate"] + self.tool_registry.list_tools()
        root = self.registry.create_root(self.goal, root_model, root_tools, self.budget)

        # Persist root agent
        self.store.save_agent(
            root.agent_id, self.run_id, root.role, root.goal,
            root.model, None, 0, self.budget, root.created_at.isoformat(),
        )

        # Run root agent
        try:
            await self._run_agent(root, topology_suggestion)
        except Exception as e:
            logger.error("Root agent failed: %s", e, exc_info=True)

        # Wait for all child agents to finish (with timeout)
        if self._agent_tasks:
            pending = list(self._agent_tasks.values())
            done, still_pending = await asyncio.wait(
                pending,
                timeout=self.settings.llm_timeout * 2,
                return_when=asyncio.ALL_COMPLETED,
            )
            # Cancel any stuck tasks
            for task in still_pending:
                task.cancel()
                try:
                    await task
                except (asyncio.CancelledError, Exception):
                    pass

        # Build and save outcome
        outcome = self._build_outcome(root)

        topology = self.registry.get_tree()
        reflections = await self.org_memory.generate_reflections(self.goal, topology, outcome)

        await self.org_memory.save_snapshot(
            goal=self.goal,
            topology=topology,
            tools_synthesized=[],
            tools_reused=[],
            outcome=outcome,
            reflections=reflections,
        )

        self.store.update_run(self.run_id, status="completed", completed_at=_now().isoformat(),
                              total_cost=outcome.total_cost)
        self.registry._emit(EventType.RUN_COMPLETED, data=outcome.model_dump())

        # Persist events to store
        self._flush_events()

        # Trace
        self.tracer.run_completed(outcome.total_cost, outcome.agents_spawned,
                                  outcome.duration_seconds)

        logger.info(
            "Run %s completed: cost=$%.2f, agents=%d, tasks=%d/%d | Trace: %s",
            self.run_id, outcome.total_cost, outcome.agents_spawned,
            outcome.tasks_completed, outcome.tasks_completed + outcome.tasks_failed,
            self.tracer.trace_file,
        )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    async def get_agent_tree(self) -> dict:
        return self.registry.get_tree()

    async def get_events(self, limit: int = 50) -> list[Event]:
        return self.registry.get_events(limit)

    async def get_cost(self) -> float:
        return self.registry.get_total_cost()

    async def pause(self):
        self._paused = True
        self.registry._emit(EventType.RUN_PAUSED)

    async def resume(self):
        self._paused = False
        self.registry._emit(EventType.RUN_RESUMED)

    async def inject(self, message: str):
        """Inject a user message into the root agent's context."""
        root = self.registry.get_root()
        if root:
            self.registry._emit(EventType.USER_INJECTION, agent_id=root.agent_id,
                                data={"message": message})

    # ------------------------------------------------------------------
    # Escalation handling
    # ------------------------------------------------------------------

    async def handle_escalation(self, agent: AgentNode, escalation: Escalation):
        """Process an escalation from an agent upward through the hierarchy."""
        self._escalations.append(escalation)

        # Track tool failures
        if escalation.tool_name:
            agent_failures = self._tool_failures.setdefault(agent.agent_id, {})
            agent_failures[escalation.tool_name] = agent_failures.get(escalation.tool_name, 0) + 1
            count = agent_failures[escalation.tool_name]

            if count >= self.settings.tool_failure_threshold and escalation.tool_name not in self._broken_tools:
                self._broken_tools.add(escalation.tool_name)
                self.registry._emit(EventType.TOOL_BROKEN, agent_id=agent.agent_id, data={
                    "tool_name": escalation.tool_name, "failure_count": count,
                })
                self.tracer.tool_broken(escalation.tool_name, count)
                logger.warning("Tool '%s' marked as broken after %d failures", escalation.tool_name, count)

        # Route: parent or human
        parent_id = agent.parent_id
        if parent_id:
            # Queue for parent agent
            self._pending_escalations.setdefault(parent_id, []).append(escalation)
            # Inject into tiered memory so parent sees it
            self._tiered_memory.store(
                key=f"escalation-{agent.agent_id}-{time.time():.0f}",
                content=f"[ESCALATION from {agent.role}] ({escalation.severity.value}): {escalation.message}",
                agent_id=parent_id,
                run_id=self.run_id,
                tags=["escalation", escalation.severity.value],
            )
            self.tracer.escalation(
                agent.agent_id, escalation.severity.value, escalation.message,
                escalation.tool_name, parent_id,
            )
            self.registry._emit(EventType.ESCALATION, agent_id=agent.agent_id, data={
                "severity": escalation.severity.value, "message": escalation.message,
                "tool_name": escalation.tool_name, "escalated_to": parent_id,
            })

            # Persist
            self.store.save_escalation(
                self.run_id, agent.agent_id, escalation.severity.value,
                escalation.message, escalation.tool_name, parent_id,
                escalation.timestamp.isoformat(),
            )
        else:
            # Root agent — escalate to human
            self.tracer.escalation_to_human(agent.agent_id, escalation.severity.value, escalation.message)
            self.registry._emit(EventType.ESCALATION_TO_HUMAN, agent_id=agent.agent_id, data={
                "severity": escalation.severity.value, "message": escalation.message,
                "tool_name": escalation.tool_name,
            })
            self.store.save_escalation(
                self.run_id, agent.agent_id, escalation.severity.value,
                escalation.message, escalation.tool_name, "human",
                escalation.timestamp.isoformat(),
            )
            logger.warning(
                "[ESCALATION TO HUMAN] %s from agent %s (%s): %s",
                escalation.severity.value.upper(), agent.agent_id, agent.role, escalation.message,
            )
            if escalation.severity == EscalationSeverity.CRITICAL and self.settings.escalation_auto_pause_on_critical:
                logger.warning("Critical escalation — auto-pausing run %s", self.run_id)
                await self.pause()

    def _check_tool_failure(self, agent: AgentNode, tool_name: str, result: Any):
        """Check if a tool call result indicates failure and track it.

        Not all errors are tool failures. Content-type mismatches and similar
        informational errors mean the tool worked but the content wasn't suitable.
        Only count actual tool breakage (network errors, crashes, auth failures).
        """
        is_failure = False
        if isinstance(result, dict) and result.get("error"):
            error_msg = str(result["error"]).lower()
            # These are informational, not tool failures
            non_failure_patterns = [
                "unsupported content type",
                "not found",
                "no results",
            ]
            if not any(p in error_msg for p in non_failure_patterns):
                is_failure = True
        elif isinstance(result, str) and result.startswith("Error:"):
            is_failure = True

        if not is_failure:
            return

        agent_failures = self._tool_failures.setdefault(agent.agent_id, {})
        agent_failures[tool_name] = agent_failures.get(tool_name, 0) + 1
        count = agent_failures[tool_name]

        if count >= self.settings.tool_failure_threshold and tool_name not in self._broken_tools:
            self._broken_tools.add(tool_name)
            self.registry._emit(EventType.TOOL_BROKEN, agent_id=agent.agent_id, data={
                "tool_name": tool_name, "failure_count": count,
            })
            self.tracer.tool_broken(tool_name, count)
            logger.warning("Tool '%s' auto-detected as broken after %d consecutive failures", tool_name, count)

    # ------------------------------------------------------------------
    # Agent execution with retry + escalation
    # ------------------------------------------------------------------

    async def _run_agent(self, agent: AgentNode, extra_context: str | None = None):
        """Run a single agent's tool-use loop with retry and critic evaluation."""
        if agent.status != AgentStatus.ALIVE:
            return

        # Check pause
        while self._paused:
            await asyncio.sleep(1)

        self.tracer.agent_started(
            agent.agent_id, agent.role, agent.goal,
            agent.model, agent.budget_allocated, agent.depth,
        )

        system_prompt = self._build_system_prompt(agent, extra_context)

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": agent.goal},
        ]

        tools = self._build_tools(agent)

        # Outer loop: critic retries (re-run agent with feedback)
        critic_retries = 0
        while True:
            # Inner loop: transient error retries
            last_error = None
            result = None
            for attempt in range(self.settings.max_retries_per_task):
                try:
                    async with self._semaphore:
                        result = await tool_use_loop(
                            provider=self.provider,
                            model=agent.model,
                            messages=messages,
                            tools=tools,
                            on_tool_call=lambda name, args, res: self._on_tool_call(agent, name, args, res),
                            on_llm_response=lambda resp: self._on_llm_response(agent, resp),
                        )
                    break  # tool loop succeeded

                except TransientError as e:
                    last_error = e
                    delay = RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)]
                    logger.warning(
                        "Agent %s transient error (attempt %d/%d): %s. Retrying in %ds...",
                        agent.agent_id, attempt + 1, self.settings.max_retries_per_task,
                        e, delay,
                    )
                    await asyncio.sleep(delay)

                except PermanentError as e:
                    self.registry.record_task_outcome(agent.agent_id, False, 0)
                    logger.error("Agent %s permanent error: %s", agent.agent_id, e)
                    self._tiered_memory.store(
                        key=f"agent-{agent.agent_id}-error",
                        content=f"Permanent error: {e}",
                        agent_id=agent.agent_id,
                        run_id=self.run_id,
                        tags=[agent.role, "error"],
                    )
                    return

                except asyncio.CancelledError:
                    logger.info("Agent %s cancelled", agent.agent_id)
                    self.registry.record_task_outcome(agent.agent_id, False, 0)
                    raise

                except Exception as e:
                    last_error = e
                    self.registry.record_task_outcome(agent.agent_id, False, 0)
                    logger.error("Agent %s unexpected error: %s", agent.agent_id, e, exc_info=True)
                    return

            if result is None:
                # Exhausted transient retries
                self.registry.record_task_outcome(agent.agent_id, False, 0)
                logger.error(
                    "Agent %s failed after %d retries: %s",
                    agent.agent_id, self.settings.max_retries_per_task, last_error,
                )
                return

            # Record cost and store output
            self.registry.record_task_outcome(agent.agent_id, True, result.cost)
            agent.output = result.content or ""

            self._tiered_memory.store(
                key=f"agent-{agent.agent_id}-output",
                content=result.content[:2000],
                agent_id=agent.agent_id,
                run_id=self.run_id,
                tags=[agent.role, "output"],
            )

            # Critic evaluation
            critic_feedback = await self._critic_loop(agent, result.content)

            if critic_feedback is None:
                # Critic passed — done
                await self._tiered_memory.tick()
                logger.info(
                    "Agent %s (%s) completed: cost=$%.4f, iterations=%d, tools=%d",
                    agent.agent_id, agent.role, result.cost, result.iterations, result.tool_calls_made,
                )
                return

            # Critic failed — check if we can retry
            critic_retries += 1
            if critic_retries >= self.settings.max_critic_retries:
                logger.warning(
                    "Agent %s: critic failed %d times, accepting last output",
                    agent.agent_id, critic_retries,
                )
                await self._tiered_memory.tick()
                return

            # Feed critic feedback back to the agent and re-run
            logger.info(
                "Agent %s: critic retry %d/%d — re-running with feedback",
                agent.agent_id, critic_retries, self.settings.max_critic_retries,
            )
            self.tracer.critic_retry(agent.agent_id, critic_retries, critic_feedback)

            # Append feedback as a user message so the agent sees it
            messages.append({
                "role": "user",
                "content": (
                    f"CRITIC FEEDBACK (your previous answer was rejected, score {agent.critic_score:.2f}):\n"
                    f"{critic_feedback}\n\n"
                    f"Please revise your answer based on this feedback. "
                    f"Do additional research if needed, then provide a corrected final answer."
                ),
            })

    # ------------------------------------------------------------------
    # Critic loop with capability discovery
    # ------------------------------------------------------------------

    async def _critic_loop(self, agent: AgentNode, output: str) -> str | None:
        """Evaluate output, trigger capability discovery if needed.

        Returns critic feedback string if the output failed evaluation,
        or None if it passed (or no actionable feedback).
        """
        task_type = classify_task_type(agent.goal)
        capability_discoveries = 0
        last_feedback = None

        for eval_attempt in range(self.settings.max_critic_reevaluations):
            critic_result = await evaluate(
                output=output,
                goal=agent.goal,
                task_type=task_type,
                provider=self.provider,
                model=self.router.get_model("execution"),
            )

            agent.critic_score = critic_result.score

            self.tracer.critic_result(
                agent.agent_id, critic_result.passed, critic_result.score,
                critic_result.feedback, critic_result.capability_gap,
            )

            if critic_result.passed:
                self.registry._emit(EventType.CRITIC_PASS, agent_id=agent.agent_id, data={
                    "score": critic_result.score,
                    "critic_type": critic_result.critic_type,
                    "attempt": eval_attempt + 1,
                })
                return None  # passed

            last_feedback = critic_result.feedback

            self.registry._emit(EventType.CRITIC_FAIL, agent_id=agent.agent_id, data={
                "score": critic_result.score,
                "feedback": critic_result.feedback,
                "capability_gap": critic_result.capability_gap,
                "attempt": eval_attempt + 1,
            })

            # Capability discovery trigger
            # Guard: capability_gap must be a short tool name, not prose feedback
            gap = critic_result.capability_gap
            if gap and (len(gap) > 60 or len(gap.split()) > 8):
                logger.debug("Skipping capability_gap (too long, likely prose): %s", gap[:80])
                gap = None

            if (
                gap
                and capability_discoveries < self.settings.max_capability_discoveries_per_task
            ):
                self.registry._emit(EventType.CAPABILITY_REQUESTED, agent_id=agent.agent_id, data={
                    "gap": critic_result.capability_gap,
                })
                try:
                    cap_result = await self.capability_engine.integrate(
                        capability=critic_result.capability_gap,
                        reason=f"Critic identified gap: {critic_result.feedback}",
                        tool_registry=self.tool_registry,
                    )
                    capability_discoveries += 1
                    if cap_result["status"] == "success":
                        self.registry._emit(EventType.CAPABILITY_DISCOVERED, agent_id=agent.agent_id, data={
                            "tool_name": cap_result.get("tool_name"),
                        })
                except Exception as e:
                    self.registry._emit(EventType.CAPABILITY_SYNTHESIS_FAILED, agent_id=agent.agent_id, data={
                        "error": str(e),
                    })
            else:
                # No capability gap or exhausted discoveries — stop re-evaluating
                break

        logger.info(
            "Critic loop for agent %s: %d evaluations, %d capability discoveries",
            agent.agent_id, eval_attempt + 1, capability_discoveries,
        )
        return last_feedback  # failed — return feedback for retry

    # ------------------------------------------------------------------
    # Tool wiring
    # ------------------------------------------------------------------

    def _build_tools(self, agent: AgentNode) -> list[BaseTool]:
        """Build the tool list for an agent: primitives + domain tools."""
        tools: list[BaseTool] = []
        tools.append(_SpawnTool(self, agent))
        tools.append(_DelegateTool(self, agent))
        tools.append(_ObserveTool(self, agent))
        tools.append(_GetResultTool(self, agent))
        tools.append(_KillTool(self, agent))
        tools.append(_EscalateTool(self, agent))

        primitives = {"spawn", "delegate", "observe", "get_result", "kill", "escalate"}
        domain_tool_names = [t for t in agent.tools if t not in primitives and t not in self._broken_tools]
        tools.extend(self.tool_registry.get_tools(domain_tool_names))

        return tools

    def _build_system_prompt(self, agent: AgentNode, extra_context: str | None = None) -> str:
        """Build the system prompt for an agent."""
        # Resolve the run output directory
        run_output_dir = f"data/outputs/{self.run_id}"

        prompt = (
            f"You are a {agent.role} agent in an autonomous multi-agent system.\n"
            f"Your goal: {agent.goal}\n\n"
            f"You have a budget of ${agent.budget_allocated:.2f}. "
            f"Every LLM call and tool use costs money. Be efficient.\n\n"
            f"You have tools for web search, web page reading, code execution, and file operations.\n"
            f"RESEARCH WORKFLOW: Use web_search to find relevant URLs, then web_fetch to read full page content.\n"
            f"Do NOT rely on search snippets alone — always fetch and read the actual pages.\n\n"
            f"DELEGATION:\n"
            f"  spawn(role, goal, budget) — creates a sub-agent with its own tools\n"
            f"  get_result(agent_id) — BLOCKS until the sub-agent finishes, returns its output\n"
            f"  observe(agent_id) — check status without blocking\n"
            f"  kill(agent_id) — terminate an underperforming sub-agent\n\n"
            f"If you encounter a problem you cannot solve (broken tools, capability gaps, blockers), "
            f"use `escalate` to report it upward. Use severity 'critical' for showstoppers, "
            f"'warning' for degraded capability, 'info' for advisory notes.\n\n"
            f"FILE RULES: All files you create MUST go under `{run_output_dir}/`. "
            f"Never write files to the project root or any directory outside your output folder.\n\n"
            f"BEFORE GIVING YOUR FINAL ANSWER:\n"
            f"  1. Re-read the original question word by word.\n"
            f"  2. Check: does your answer actually answer EXACTLY what was asked?\n"
            f"  3. If the question asks for a word/name/value from a specific source, "
            f"use the EXACT form as it appears in that source — do not paraphrase or transform it.\n"
            f"  4. Check any format or phrasing requirements in the original goal.\n"
            f"Then respond with your final output as text.\n"
        )

        if agent.depth == 0:
            # Root agent: coordinator role
            tiers = self.router._tiers
            prompt += (
                "\nYou are the ROOT AGENT — the coordinator responsible for delivering the final answer.\n\n"
                "YOUR ROLE: You are a MANAGER, not a worker. Your job is to decompose tasks, "
                "delegate to sub-agents, and synthesize their results into a final answer.\n\n"
                "DELEGATION STRATEGY:\n"
                "  1. Break the task into independent research/computation steps.\n"
                "  2. Spawn a sub-agent for EACH step (they're cheap — use 'execution' tier).\n"
                "  3. Wait for results with get_result().\n"
                "  4. Synthesize sub-agent outputs into your final answer.\n\n"
                "WHEN TO DELEGATE (almost always):\n"
                "  - Any web research → spawn a researcher agent\n"
                "  - Any calculation or code → spawn a coder agent\n"
                "  - Multi-hop questions → spawn one agent per hop, run in parallel\n"
                "  - ONLY do work yourself if it's pure synthesis of sub-agent results\n\n"
                "WHEN NOT TO DELEGATE:\n"
                "  - Trivial one-step lookups where spawning costs more than doing it\n"
                "  - Final synthesis/formatting of collected results\n\n"
                "RULES:\n"
                "  - NEVER delegate the entire goal to a single sub-agent. That adds overhead for nothing.\n"
                "  - Give each sub-agent a SPECIFIC sub-task, not the whole problem.\n"
                "  - Spawn 2-4 agents for most tasks. More agents = faster parallel work.\n"
                "  - After collecting results, verify the answer actually answers the EXACT question asked.\n"
                "    Read the question again carefully before giving your final answer.\n\n"
                "MODEL TIERS (use `model_tier` parameter in spawn):\n"
                f"  - 'strategic': {tiers['strategic'].split('/')[-1]} — complex reasoning, planning, synthesis. Most expensive.\n"
                f"  - 'coordination': {tiers['coordination'].split('/')[-1]} — moderate complexity.\n"
                f"  - 'execution': {tiers['execution'].split('/')[-1]} — simple leaf tasks, cheapest.\n"
                "Default to 'execution' for sub-agents unless the sub-task requires deep reasoning.\n"
            )

        if agent.depth > 0 and agent.depth < self.settings.max_depth - 1:
            prompt += (
                "\nYou are a sub-agent assigned a SPECIFIC task. Focus on completing it directly "
                "using your tools. Only spawn further sub-agents if your task has genuinely "
                "independent parts that benefit from parallel work.\n"
            )

        if agent.depth >= self.settings.max_depth - 1:
            prompt += (
                "\nYou are a LEAF agent at maximum depth. Do NOT spawn sub-agents. "
                "Do all work directly using your available tools.\n"
            )

        if "code_execute" in agent.tools:
            prompt += (
                "\nCRITICAL — Code verification protocol:\n"
                "Before trusting any simulation or calculation result, you MUST:\n"
                "1. First run with a TINY input (5 items) and print every step\n"
                "2. Manually verify the trace matches the problem rules\n"
                "3. Check edge cases (what happens at the end? do results sum correctly?)\n"
                "4. Only then scale up to the full input\n"
                "Skipping verification leads to subtle bugs that produce confident but wrong answers.\n"
            )

        # Broken tool warnings
        if self._broken_tools:
            broken_list = ", ".join(sorted(self._broken_tools))
            prompt += (
                f"\nWARNING: These tools are known broken and have been removed: {broken_list}. "
                f"Do NOT attempt to use them. Adapt your strategy accordingly.\n"
            )

        # Pending escalations from children
        pending = self._pending_escalations.get(agent.agent_id, [])
        if pending:
            prompt += "\nESCALATIONS FROM SUB-AGENTS:\n"
            for esc in pending:
                prompt += f"  [{esc.severity.value.upper()}] {esc.message}\n"
            prompt += "\n"

        # Tiered memory context
        memory_context = self._tiered_memory.build_context(
            agent_id=agent.agent_id,
            run_id=self.run_id,
        )
        if memory_context:
            prompt += f"\n{memory_context}\n"

        if extra_context:
            prompt += extra_context

        return prompt

    async def _on_tool_call(self, agent: AgentNode, tool_name: str, args: dict, result: Any):
        """Callback after each tool call for logging and memory."""
        logger.debug("Agent %s called %s(%s) -> %s", agent.agent_id, tool_name,
                      {k: str(v)[:50] for k, v in args.items()}, str(result)[:100])

        # Trace
        self.tracer.tool_call(agent.agent_id, tool_name, args, result)

        # Check for tool failures (auto-detect broken tools)
        if tool_name not in ("spawn", "delegate", "observe", "kill", "escalate"):
            self._check_tool_failure(agent, tool_name, result)

        # Store tool results in tiered memory
        self._tiered_memory.store(
            key=f"tool-{agent.agent_id}-{tool_name}-{time.time():.0f}",
            content=f"Tool {tool_name}: {str(result)[:500]}",
            agent_id=agent.agent_id,
            run_id=self.run_id,
            tags=[agent.role, "tool_call", tool_name],
        )

    async def _on_llm_response(self, agent: AgentNode, response):
        """Callback after each LLM response for tracing."""
        # Capture last text response as partial output (fallback for cancelled agents)
        if response.content and response.content.strip():
            agent._last_response = response.content

        tool_calls_data = [
            {"name": tc.name, "args": tc.arguments}
            for tc in response.tool_calls
        ]
        self.tracer.llm_response(
            agent_id=agent.agent_id,
            content=response.content,
            tool_calls=tool_calls_data,
            cost=response.cost,
            input_tokens=response.input_tokens,
            output_tokens=response.output_tokens,
        )

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    def _build_outcome(self, root: AgentNode) -> RunOutcome:
        all_agents = self.registry.get_all_agents()
        return RunOutcome(
            success=root.tasks_completed > 0 and root.tasks_failed == 0,
            total_cost=self.registry.get_total_cost(),
            duration_seconds=time.time() - self._started_at,
            agents_spawned=len(all_agents),
            max_depth_reached=max((a.depth for a in all_agents), default=0),
            tasks_completed=sum(a.tasks_completed for a in all_agents),
            tasks_failed=sum(a.tasks_failed for a in all_agents),
        )

    def _flush_events(self):
        """Persist in-memory events to SQLite store."""
        for event in self.registry.get_events(limit=10000):
            try:
                self.store.log_event(
                    event_id=event.event_id,
                    run_id=self.run_id,
                    timestamp=event.timestamp.isoformat(),
                    event_type=event.event_type.value,
                    agent_id=event.agent_id,
                    task_id=event.task_id,
                    data=event.data,
                )
            except Exception:
                pass  # ignore duplicates


# ---------------------------------------------------------------------------
# Primitive tools (wired to the registry on each agent's behalf)
# ---------------------------------------------------------------------------


class _SpawnTool(BaseTool):
    name = "spawn"
    description = (
        "Create a sub-agent to handle part of your goal. Specify their role, goal, "
        "budget (deducted from yours), and optionally a model tier. "
        "The sub-agent runs autonomously."
    )
    parameters = {
        "type": "object",
        "properties": {
            "role": {"type": "string", "description": "Role name for the sub-agent (e.g., 'researcher', 'writer')"},
            "goal": {"type": "string", "description": "The sub-agent's goal (be specific)"},
            "budget": {"type": "number", "description": "Budget in USD to allocate (deducted from your budget)"},
            "model_tier": {
                "type": "string",
                "enum": ["strategic", "coordination", "execution"],
                "description": (
                    "Model tier for this agent. Use 'strategic' for complex reasoning/planning, "
                    "'coordination' for managing sub-tasks, 'execution' for simple leaf work. "
                    "Higher tiers cost more. Default: auto-routed based on task type."
                ),
            },
        },
        "required": ["role", "goal", "budget"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        role = kwargs.get("role", "worker")
        goal = kwargs.get("goal", "")
        budget = kwargs.get("budget", 1.0)
        model_tier = kwargs.get("model_tier")

        try:
            if model_tier and model_tier in ("strategic", "coordination", "execution"):
                model = self._run.router.get_model(model_tier)
            else:
                model = self._run.router.route(goal, self._agent.depth + 1)
            tools = ["spawn", "delegate", "observe", "get_result", "kill", "escalate"] + self._run.tool_registry.list_tools()

            child = self._run.registry.spawn(
                parent_id=self._agent.agent_id,
                role=role, goal=goal, model=model, tools=tools, budget=budget,
            )

            # Persist agent
            self._run.store.save_agent(
                child.agent_id, self._run.run_id, role, goal, model,
                self._agent.agent_id, child.depth, budget, child.created_at.isoformat(),
            )

            # Trace the spawn
            self._run.tracer.spawn(
                parent_id=self._agent.agent_id,
                child_id=child.agent_id,
                role=role, goal=goal, budget=budget,
            )

            # Start child as asyncio task (cancellable)
            task = asyncio.create_task(
                self._run._run_agent(child),
                name=f"agent-{child.agent_id}",
            )
            self._run._agent_tasks[child.agent_id] = task

            return {
                "success": True,
                "agent_id": child.agent_id,
                "role": role,
                "model": model.split("/")[-1],
                "budget": budget,
                "message": f"Sub-agent '{role}' spawned with ${budget:.2f} budget.",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


class _DelegateTool(BaseTool):
    name = "delegate"
    description = "Send a task to one of your sub-agents. They must be alive."
    parameters = {
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "ID of the sub-agent to delegate to"},
            "task": {"type": "string", "description": "Task description for the sub-agent"},
        },
        "required": ["agent_id", "task"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        agent_id = kwargs.get("agent_id", "")
        task_desc = kwargs.get("task", "")

        try:
            task = self._run.registry.delegate(self._agent.agent_id, agent_id, task_desc)
            return {"success": True, "task_id": task.task_id, "delegated_to": agent_id}
        except Exception as e:
            return {"success": False, "error": str(e)}


class _ObserveTool(BaseTool):
    name = "observe"
    description = "Get the status of one of your sub-agents: health, budget, task progress."
    parameters = {
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "ID of the sub-agent to observe"},
        },
        "required": ["agent_id"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        agent_id = kwargs.get("agent_id", "")

        try:
            obs = self._run.registry.observe(self._agent.agent_id, agent_id)
            return obs.model_dump()
        except Exception as e:
            return {"success": False, "error": str(e)}


class _GetResultTool(BaseTool):
    name = "get_result"
    description = (
        "Wait for a sub-agent to finish and return its output. "
        "This BLOCKS until the agent completes. Use this after spawn to collect results."
    )
    parameters = {
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "ID of the sub-agent to wait for"},
        },
        "required": ["agent_id"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        agent_id = kwargs.get("agent_id", "")

        try:
            # Verify parent-child relationship
            target = self._run.registry._get_agent(agent_id)
            if target.parent_id != self._agent.agent_id:
                return {"success": False, "error": f"{agent_id} is not your child agent"}

            # Wait for the asyncio task to complete
            agent_task = self._run._agent_tasks.get(agent_id)
            if agent_task and not agent_task.done():
                try:
                    await asyncio.wait_for(agent_task, timeout=self._run.settings.llm_timeout)
                except asyncio.TimeoutError:
                    return {
                        "success": False,
                        "error": f"Agent {agent_id} timed out after {self._run.settings.llm_timeout}s",
                        "status": "timeout",
                    }
                except (asyncio.CancelledError, Exception):
                    pass

            # Return the agent's output (fall back to last LLM response if no final output)
            target = self._run.registry._get_agent(agent_id)
            output = target.output or getattr(target, '_last_response', None) or "(no output produced)"

            result = {
                "success": True,
                "agent_id": agent_id,
                "role": target.role,
                "status": target.status.value,
                "output": output[:4000],  # cap to avoid context bloat
                "budget_spent": target.budget_spent,
            }
            if target.critic_score is not None:
                result["critic_score"] = target.critic_score
                result["critic_verified"] = target.critic_score >= 0.6
            return result
        except Exception as e:
            return {"success": False, "error": str(e)}


class _KillTool(BaseTool):
    name = "kill"
    description = "Terminate a sub-agent and reclaim its unspent budget."
    parameters = {
        "type": "object",
        "properties": {
            "agent_id": {"type": "string", "description": "ID of the sub-agent to kill"},
        },
        "required": ["agent_id"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        agent_id = kwargs.get("agent_id", "")

        try:
            # Cancel the asyncio task for this agent
            agent_task = self._run._agent_tasks.get(agent_id)
            if agent_task and not agent_task.done():
                agent_task.cancel()
                try:
                    await agent_task
                except (asyncio.CancelledError, Exception):
                    pass

            result = self._run.registry.kill(self._agent.agent_id, agent_id)

            # Trace the kill
            self._run.tracer.kill(
                parent_id=self._agent.agent_id,
                child_id=agent_id,
                agents_killed=result.agents_killed,
                budget_reclaimed=result.budget_reclaimed,
            )

            # Update persisted state
            self._run.store.update_agent(agent_id, status="killed", killed_at=_now().isoformat())

            return result.model_dump()
        except Exception as e:
            return {"success": False, "error": str(e)}


class _EscalateTool(BaseTool):
    name = "escalate"
    description = (
        "Report a problem upward to your parent agent (or to the human if you are root). "
        "Use this when you hit a blocker, a tool is broken, or you lack a critical capability. "
        "Severity: 'info' for advisory, 'warning' for degraded capability, 'critical' for showstoppers."
    )
    parameters = {
        "type": "object",
        "properties": {
            "severity": {
                "type": "string",
                "enum": ["info", "warning", "critical"],
                "description": "How severe is the problem?",
            },
            "message": {"type": "string", "description": "Description of the problem"},
            "tool_name": {
                "type": "string",
                "description": "Name of the broken tool (if applicable)",
            },
        },
        "required": ["severity", "message"],
    }

    def __init__(self, run: Run, agent: AgentNode):
        self._run = run
        self._agent = agent

    async def execute(self, **kwargs) -> dict:
        severity_str = kwargs.get("severity", "info")
        message = kwargs.get("message", "")
        tool_name = kwargs.get("tool_name")

        try:
            severity = EscalationSeverity(severity_str)
        except ValueError:
            severity = EscalationSeverity.INFO

        escalation = Escalation(
            agent_id=self._agent.agent_id,
            severity=severity,
            message=message,
            tool_name=tool_name,
        )

        try:
            await self._run.handle_escalation(self._agent, escalation)
            parent_id = self._agent.parent_id
            escalated_to = parent_id if parent_id else "human"
            return {
                "success": True,
                "escalated_to": escalated_to,
                "severity": severity.value,
                "message": f"Escalation ({severity.value}) sent to {escalated_to}.",
            }
        except Exception as e:
            return {"success": False, "error": str(e)}


# ---------------------------------------------------------------------------
# Runtime: top-level entry point
# ---------------------------------------------------------------------------


class Runtime:
    """Top-level SOAR runtime. Creates and manages runs."""

    def __init__(
        self,
        settings: Settings | None = None,
        max_budget: float | None = None,
    ):
        self.settings = settings or Settings()
        if max_budget is not None:
            self.settings.max_budget_usd = max_budget

        self.provider = LLMProvider(timeout=self.settings.llm_timeout)
        self.router = ModelRouter(self.settings)
        self.store = MemoryStore()
        self.tool_registry = ToolRegistry(self.store.db)
        self.tool_registry.load_dynamic_tools(self.settings.tools_dir)

        self.capability_engine = CapabilityEngine(
            provider=self.provider,
            model_discovery=self.settings.model_coordination,
            model_build=self.settings.model_coordination,
            memory=self.store,
        )
        self.org_memory = OrgMemory(store=self.store, provider=self.provider)

    async def start(self, goal: str, budget: float | None = None) -> Run:
        """Start a new run with the given goal."""
        from soar.models import _uuid

        run_id = f"run-{_uuid()}"
        actual_budget = budget or self.settings.max_budget_usd

        registry = AgentRegistry(
            run_id=run_id,
            max_depth=self.settings.max_depth,
            max_agents=self.settings.max_agents,
            min_budget_to_spawn=self.settings.min_budget_to_spawn,
            circuit_breaker_threshold=self.settings.circuit_breaker_threshold,
            health_window_size=self.settings.health_window_size,
        )

        run = Run(
            run_id=run_id,
            goal=goal,
            budget=actual_budget,
            registry=registry,
            tool_registry=self.tool_registry,
            provider=self.provider,
            router=self.router,
            capability_engine=self.capability_engine,
            org_memory=self.org_memory,
            store=self.store,
            settings=self.settings,
        )

        logger.info("Starting run %s: goal='%.60s', budget=$%.2f", run_id, goal, actual_budget)
        return run

    async def recover(self, run_id: str) -> dict | None:
        """Recover state from a crashed run.

        Returns a summary of what was recovered, or None if run not found.
        """
        run_data = self.store.get_run(run_id)
        if not run_data:
            return None

        if run_data["status"] in ("completed", "recovered"):
            return {"run_id": run_id, "status": "already_completed"}

        agents = self.store.get_agents(run_id)
        events = self.store.get_events(run_id, limit=1000)

        # Mark the run as recovered
        self.store.update_run(run_id, status="recovered", completed_at=_now().isoformat())

        # Mark any alive agents as killed (they were in-flight when crash happened)
        recovered_agents = 0
        for agent in agents:
            if agent["status"] == "alive":
                self.store.update_agent(agent["agent_id"], status="killed",
                                        killed_at=_now().isoformat())
                recovered_agents += 1

        logger.info(
            "Recovered run %s: %d agents cleaned up, %d events preserved",
            run_id, recovered_agents, len(events),
        )

        return {
            "run_id": run_id,
            "goal": run_data["goal"],
            "status": "recovered",
            "agents_recovered": recovered_agents,
            "events_preserved": len(events),
            "total_cost": run_data.get("total_cost", 0),
        }

    async def list_runs(self) -> list[dict]:
        """List all runs from the store."""
        rows = self.store.db.fetch_all("SELECT * FROM runs ORDER BY started_at DESC LIMIT 50")
        return rows or []
