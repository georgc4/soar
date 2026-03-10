"""Agent registry: manages the agent tree and enforces structural constraints.

This is the source of truth for what agents exist, their parent-child
relationships, and their lifecycle state. The four primitives
(spawn/delegate/observe/kill) are methods on this class.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime, timezone
from typing import Any

from soar.models import (
    AgentHealth,
    AgentNode,
    AgentObservation,
    AgentStatus,
    ConstraintViolationError,
    Event,
    EventType,
    KillResult,
    Task,
    TaskStatus,
    BudgetExceededError,
)

logger = logging.getLogger(__name__)


def _now() -> datetime:
    return datetime.now(timezone.utc)


class AgentRegistry:
    """Manages the agent tree. Enforces depth, count, and budget constraints.

    All four primitives are methods here. The runner calls these on behalf
    of agents when they invoke the spawn/delegate/observe/kill tools.
    """

    def __init__(
        self,
        run_id: str,
        max_depth: int = 3,
        max_agents: int = 20,
        min_budget_to_spawn: float = 0.10,
        circuit_breaker_threshold: int = 3,
        health_window_size: int = 5,
    ):
        self.run_id = run_id
        self.max_depth = max_depth
        self.max_agents = max_agents
        self.min_budget_to_spawn = min_budget_to_spawn
        self.circuit_breaker_threshold = circuit_breaker_threshold
        self.health_window_size = health_window_size

        self._agents: dict[str, AgentNode] = {}
        self._tasks: dict[str, Task] = {}
        self._events: list[Event] = []
        self._work_queues: dict[str, asyncio.Queue] = {}

    # ------------------------------------------------------------------
    # Primitive: spawn
    # ------------------------------------------------------------------

    def spawn(
        self,
        parent_id: str,
        role: str,
        goal: str,
        model: str,
        tools: list[str],
        budget: float,
    ) -> AgentNode:
        """Create a child agent. Runtime-enforced constraints — not LLM-decided.

        Raises ConstraintViolationError or BudgetExceededError on failure.
        """
        parent = self._agents.get(parent_id)
        if parent is None:
            raise ConstraintViolationError("parent_exists", parent_id, "must exist")

        # Constraint: depth
        child_depth = parent.depth + 1
        if child_depth > self.max_depth:
            raise ConstraintViolationError("max_depth", child_depth, self.max_depth)

        # Constraint: agent count
        alive_count = sum(1 for a in self._agents.values() if a.status == AgentStatus.ALIVE)
        if alive_count >= self.max_agents:
            raise ConstraintViolationError("max_agents", alive_count, self.max_agents)

        # Constraint: minimum budget
        if budget < self.min_budget_to_spawn:
            raise BudgetExceededError(self.min_budget_to_spawn, budget)

        # Constraint: parent can fund
        if budget > parent.budget_remaining:
            raise BudgetExceededError(budget, parent.budget_remaining)

        # Create the agent
        child = AgentNode(
            run_id=self.run_id,
            role=role,
            goal=goal,
            model=model,
            tools=tools,
            parent_id=parent_id,
            depth=child_depth,
            budget_allocated=budget,
        )

        # Deduct from parent
        parent.children_allocated += budget
        parent.children.append(child.agent_id)

        # Register
        self._agents[child.agent_id] = child
        self._work_queues[child.agent_id] = asyncio.Queue()

        self._emit(EventType.AGENT_SPAWNED, agent_id=child.agent_id, data={
            "role": role, "goal": goal, "model": model, "budget": budget,
            "depth": child_depth, "parent_id": parent_id,
        })
        self._emit(EventType.BUDGET_ALLOCATED, agent_id=child.agent_id, data={
            "amount": budget, "parent_id": parent_id,
        })

        logger.info(
            "Spawned agent %s (role=%s, depth=%d, budget=$%.2f, parent=%s)",
            child.agent_id, role, child_depth, budget, parent_id,
        )
        return child

    # ------------------------------------------------------------------
    # Primitive: delegate
    # ------------------------------------------------------------------

    def delegate(self, caller_id: str, agent_id: str, description: str) -> Task:
        """Send a task to a child agent.

        Caller must be the direct parent of the target agent.
        """
        caller = self._get_agent(caller_id)
        target = self._get_agent(agent_id)

        if target.parent_id != caller_id:
            raise ConstraintViolationError("parent_child", caller_id, f"{agent_id} is not a child")
        if target.status != AgentStatus.ALIVE:
            raise ConstraintViolationError("agent_alive", target.status.value, "alive")

        task = Task(
            agent_id=agent_id,
            delegated_to=agent_id,
            description=description,
        )
        self._tasks[task.task_id] = task

        # Enqueue
        queue = self._work_queues.get(agent_id)
        if queue:
            queue.put_nowait(task)

        self._emit(EventType.TASK_DELEGATED, agent_id=agent_id, task_id=task.task_id, data={
            "description": description, "from": caller_id,
        })

        logger.info("Delegated task %s to %s: %.60s", task.task_id, agent_id, description)
        return task

    # ------------------------------------------------------------------
    # Primitive: observe
    # ------------------------------------------------------------------

    def observe(self, caller_id: str, agent_id: str) -> AgentObservation:
        """Get status of a child agent. Caller must be direct parent."""
        caller = self._get_agent(caller_id)
        target = self._get_agent(agent_id)

        if target.parent_id != caller_id:
            raise ConstraintViolationError("parent_child", caller_id, f"{agent_id} is not a child")

        # Find current task
        current_task = None
        for t in self._tasks.values():
            if t.agent_id == agent_id and t.status == TaskStatus.RUNNING:
                current_task = t.description
                break

        # Include output if the agent has finished
        output = target.output if target.output else None

        return AgentObservation(
            agent_id=agent_id,
            role=target.role,
            status=target.status,
            budget_remaining=target.budget_remaining,
            budget_spent=target.budget_spent,
            tasks_completed=target.tasks_completed,
            tasks_failed=target.tasks_failed,
            success_rate=target.success_rate,
            current_task=current_task,
            children_count=len(target.children),
            health=self.compute_health(target),
            output=output,
        )

    # ------------------------------------------------------------------
    # Primitive: kill
    # ------------------------------------------------------------------

    def kill(self, caller_id: str, agent_id: str) -> KillResult:
        """Kill a child agent and reclaim budget. Recursive — kills descendants."""
        caller = self._get_agent(caller_id)
        target = self._get_agent(agent_id)

        if target.parent_id != caller_id:
            raise ConstraintViolationError("parent_child", caller_id, f"{agent_id} is not a child")
        if target.status == AgentStatus.KILLED:
            raise ConstraintViolationError("not_killed", target.status.value, "not killed")

        result = KillResult()
        self._kill_recursive(target, result)

        # Reclaim budget to parent
        caller.children_allocated -= target.budget_allocated
        # The actual reclaimed amount is what wasn't spent
        caller.children_allocated = max(0, caller.children_allocated)

        self._emit(EventType.BUDGET_RECLAIMED, agent_id=caller_id, data={
            "amount": result.budget_reclaimed, "from_agent": agent_id,
        })

        logger.info(
            "Killed agent %s: %d agents killed, %d tasks cancelled, $%.2f reclaimed",
            agent_id, result.agents_killed, result.tasks_cancelled, result.budget_reclaimed,
        )
        return result

    def _kill_recursive(self, agent: AgentNode, result: KillResult):
        """Kill an agent and all its descendants depth-first."""
        # Kill children first
        for child_id in list(agent.children):
            child = self._agents.get(child_id)
            if child and child.status != AgentStatus.KILLED:
                self._kill_recursive(child, result)

        # Cancel pending/running tasks
        for task in self._tasks.values():
            if task.agent_id == agent.agent_id and task.status in (TaskStatus.PENDING, TaskStatus.RUNNING):
                task.status = TaskStatus.CANCELLED
                result.tasks_cancelled += 1

        # Reclaim unspent budget
        result.budget_reclaimed += agent.budget_remaining
        result.agents_killed += 1

        agent.status = AgentStatus.KILLED
        agent.killed_at = _now()

        self._emit(EventType.AGENT_KILLED, agent_id=agent.agent_id, data={
            "budget_remaining": agent.budget_remaining,
        })

    # ------------------------------------------------------------------
    # Root agent
    # ------------------------------------------------------------------

    def create_root(self, goal: str, model: str, tools: list[str], budget: float) -> AgentNode:
        """Create the root agent. Only called once per run."""
        root = AgentNode(
            run_id=self.run_id,
            role="root",
            goal=goal,
            model=model,
            tools=tools,
            depth=0,
            budget_allocated=budget,
        )
        self._agents[root.agent_id] = root
        self._work_queues[root.agent_id] = asyncio.Queue()

        self._emit(EventType.AGENT_SPAWNED, agent_id=root.agent_id, data={
            "role": "root", "goal": goal, "model": model, "budget": budget, "depth": 0,
        })

        logger.info("Created root agent %s (budget=$%.2f)", root.agent_id, budget)
        return root

    # ------------------------------------------------------------------
    # Health
    # ------------------------------------------------------------------

    def compute_health(self, agent: AgentNode) -> AgentHealth:
        """Compute agent health from recent outcomes."""
        if agent.consecutive_failures >= self.circuit_breaker_threshold:
            return AgentHealth.CIRCUIT_BROKEN
        recent = agent.recent_outcomes[-self.health_window_size:]
        if not recent:
            return AgentHealth.HEALTHY
        success_rate = sum(1 for o in recent if o) / len(recent)
        if success_rate <= 0.5:
            return AgentHealth.DEGRADED
        return AgentHealth.HEALTHY

    def record_task_outcome(self, agent_id: str, success: bool, cost: float):
        """Record a task outcome and check circuit breaker."""
        agent = self._get_agent(agent_id)
        agent.budget_spent += cost
        agent.recent_outcomes.append(success)
        # Keep window bounded
        if len(agent.recent_outcomes) > self.health_window_size * 2:
            agent.recent_outcomes = agent.recent_outcomes[-self.health_window_size:]

        if success:
            agent.tasks_completed += 1
            agent.consecutive_failures = 0
        else:
            agent.tasks_failed += 1
            agent.consecutive_failures += 1

            # Circuit breaker
            if agent.consecutive_failures >= self.circuit_breaker_threshold:
                agent.status = AgentStatus.DISABLED
                agent.disabled_at = _now()
                self._emit(EventType.AGENT_DISABLED, agent_id=agent_id, data={
                    "consecutive_failures": agent.consecutive_failures,
                    "reason": "circuit_breaker",
                })
                logger.warning(
                    "Circuit breaker tripped for %s (%s): %d consecutive failures",
                    agent_id, agent.role, agent.consecutive_failures,
                )

    # ------------------------------------------------------------------
    # Queries
    # ------------------------------------------------------------------

    def get_agent(self, agent_id: str) -> AgentNode | None:
        return self._agents.get(agent_id)

    def get_root(self) -> AgentNode | None:
        for a in self._agents.values():
            if a.parent_id is None:
                return a
        return None

    def get_children(self, agent_id: str) -> list[AgentNode]:
        agent = self._agents.get(agent_id)
        if not agent:
            return []
        return [self._agents[cid] for cid in agent.children if cid in self._agents]

    def get_alive_agents(self) -> list[AgentNode]:
        return [a for a in self._agents.values() if a.status == AgentStatus.ALIVE]

    def get_all_agents(self) -> list[AgentNode]:
        return list(self._agents.values())

    def get_events(self, limit: int = 100) -> list[Event]:
        return self._events[-limit:]

    def get_tree(self) -> dict:
        """Serialize the full agent tree for snapshots and display."""
        root = self.get_root()
        if not root:
            return {}
        return self._serialize_node(root)

    def get_work_queue(self, agent_id: str) -> asyncio.Queue | None:
        return self._work_queues.get(agent_id)

    def get_total_cost(self) -> float:
        return sum(a.budget_spent for a in self._agents.values())

    # ------------------------------------------------------------------
    # Internal
    # ------------------------------------------------------------------

    def _get_agent(self, agent_id: str) -> AgentNode:
        agent = self._agents.get(agent_id)
        if agent is None:
            raise ConstraintViolationError("agent_exists", agent_id, "must exist")
        return agent

    def _emit(self, event_type: EventType, agent_id: str | None = None,
              task_id: str | None = None, data: dict | None = None):
        event = Event(
            run_id=self.run_id,
            event_type=event_type,
            agent_id=agent_id,
            task_id=task_id,
            data=data or {},
        )
        self._events.append(event)

    def _serialize_node(self, agent: AgentNode) -> dict:
        return {
            "agent_id": agent.agent_id,
            "role": agent.role,
            "goal": agent.goal[:100],
            "model": agent.model,
            "model_tier": _extract_tier(agent.model),
            "tools": agent.tools,
            "status": agent.status.value,
            "depth": agent.depth,
            "budget_allocated": agent.budget_allocated,
            "budget_spent": agent.budget_spent,
            "budget_remaining": agent.budget_remaining,
            "tasks_completed": agent.tasks_completed,
            "tasks_failed": agent.tasks_failed,
            "health": self.compute_health(agent).value,
            "children": [
                self._serialize_node(self._agents[cid])
                for cid in agent.children
                if cid in self._agents
            ],
        }


def _extract_tier(model: str) -> str:
    """Extract human-readable tier from model string."""
    m = model.lower()
    if "opus" in m:
        return "strategic"
    if "sonnet" in m:
        return "coordination"
    if "haiku" in m:
        return "execution"
    if "gpt-4o" in m:
        return "coordination"
    if "gpt-4" in m:
        return "strategic"
    if "gpt-3" in m or "gpt-4o-mini" in m:
        return "execution"
    return "unknown"
