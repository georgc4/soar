"""Core data models for SOAR runtime."""

from __future__ import annotations

from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, Field


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _uuid() -> str:
    return uuid4().hex[:12]


# ---------------------------------------------------------------------------
# Enums
# ---------------------------------------------------------------------------


class AgentStatus(str, Enum):
    ALIVE = "alive"
    DISABLED = "disabled"
    KILLED = "killed"


class AgentHealth(str, Enum):
    HEALTHY = "healthy"
    DEGRADED = "degraded"
    CIRCUIT_BROKEN = "circuit_broken"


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


class EscalationSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    CRITICAL = "critical"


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
    BUDGET_WARNING = "budget_warning"

    # Org memory
    ORG_SNAPSHOT_SAVED = "org_snapshot_saved"
    ORG_SNAPSHOT_RETRIEVED = "org_snapshot_retrieved"

    # Escalation
    ESCALATION = "escalation"
    ESCALATION_TO_HUMAN = "escalation_to_human"
    TOOL_BROKEN = "tool_broken"

    # Run
    RUN_STARTED = "run_started"
    RUN_COMPLETED = "run_completed"
    RUN_PAUSED = "run_paused"
    RUN_RESUMED = "run_resumed"
    USER_INJECTION = "user_injection"


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------


class AgentNode(BaseModel):
    agent_id: str = Field(default_factory=_uuid)
    run_id: str = ""
    role: str = ""
    goal: str = ""
    model: str = ""
    tools: list[str] = Field(default_factory=list)
    parent_id: str | None = None
    children: list[str] = Field(default_factory=list)
    depth: int = 0
    status: AgentStatus = AgentStatus.ALIVE

    # Budget
    budget_allocated: float = 0.0
    budget_spent: float = 0.0
    children_allocated: float = 0.0

    # Metrics
    tasks_completed: int = 0
    tasks_failed: int = 0
    consecutive_failures: int = 0
    recent_outcomes: list[bool] = Field(default_factory=list)

    # Output (set when agent finishes its tool loop)
    output: str = ""
    critic_score: float | None = None

    # Timestamps
    created_at: datetime = Field(default_factory=_now)
    disabled_at: datetime | None = None
    killed_at: datetime | None = None

    @property
    def budget_remaining(self) -> float:
        return self.budget_allocated - self.budget_spent - self.children_allocated

    @property
    def success_rate(self) -> float:
        total = self.tasks_completed + self.tasks_failed
        return self.tasks_completed / total if total > 0 else 1.0


# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------


class Task(BaseModel):
    task_id: str = Field(default_factory=_uuid)
    agent_id: str = ""
    delegated_to: str | None = None
    description: str = ""
    task_type: TaskType | None = None
    status: TaskStatus = TaskStatus.PENDING
    result: Any = None
    error: str | None = None
    cost: float = 0.0
    attempts: int = 0
    capability_discoveries: int = 0
    created_at: datetime = Field(default_factory=_now)
    completed_at: datetime | None = None
    cancellation_token: str = Field(default_factory=_uuid)


# ---------------------------------------------------------------------------
# Event
# ---------------------------------------------------------------------------


class Event(BaseModel):
    event_id: str = Field(default_factory=_uuid)
    run_id: str = ""
    timestamp: datetime = Field(default_factory=_now)
    event_type: EventType
    agent_id: str | None = None
    task_id: str | None = None
    data: dict = Field(default_factory=dict)


# ---------------------------------------------------------------------------
# Observation (returned by observe() primitive)
# ---------------------------------------------------------------------------


class AgentObservation(BaseModel):
    agent_id: str
    role: str
    status: AgentStatus
    budget_remaining: float
    budget_spent: float
    tasks_completed: int
    tasks_failed: int
    success_rate: float
    current_task: str | None = None
    children_count: int = 0
    health: AgentHealth = AgentHealth.HEALTHY
    output: str | None = None  # populated when agent has finished


# ---------------------------------------------------------------------------
# Kill result
# ---------------------------------------------------------------------------


class KillResult(BaseModel):
    agents_killed: int = 0
    tasks_cancelled: int = 0
    budget_reclaimed: float = 0.0


# ---------------------------------------------------------------------------
# Escalation
# ---------------------------------------------------------------------------


class Escalation(BaseModel):
    agent_id: str
    severity: EscalationSeverity
    message: str
    tool_name: str | None = None
    timestamp: datetime = Field(default_factory=_now)


# ---------------------------------------------------------------------------
# Critic result
# ---------------------------------------------------------------------------


class CriticResult(BaseModel):
    passed: bool
    score: float = 0.0
    feedback: str = ""
    capability_gap: str | None = None
    critic_type: str = "general"


# ---------------------------------------------------------------------------
# Org snapshot (organizational memory)
# ---------------------------------------------------------------------------


class RunOutcome(BaseModel):
    success: bool = False
    total_cost: float = 0.0
    duration_seconds: float = 0.0
    agents_spawned: int = 0
    max_depth_reached: int = 0
    tasks_completed: int = 0
    tasks_failed: int = 0
    quality_score: float | None = None


class OrgSnapshot(BaseModel):
    snapshot_id: str = Field(default_factory=_uuid)
    goal_description: str = ""
    goal_embedding: list[float] = Field(default_factory=list)
    topology: dict = Field(default_factory=dict)
    tools_synthesized: list[str] = Field(default_factory=list)
    tools_reused: list[str] = Field(default_factory=list)
    outcome: RunOutcome = Field(default_factory=RunOutcome)
    reflections: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_now)


# ---------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------


class SOARError(Exception):
    """Base error for SOAR runtime."""


class TransientError(SOARError):
    """Rate limit, timeout, temporary network issue. Retry with backoff."""


class PermanentError(SOARError):
    """Bad config, auth failure, invalid tool. Fail immediately."""


class ValidationError(SOARError):
    """Ran successfully but output is wrong. Try different approach."""


class BudgetExceededError(PermanentError):
    def __init__(self, estimated: float, remaining: float):
        self.estimated = estimated
        self.remaining = remaining
        super().__init__(f"Estimated cost ${estimated:.4f} exceeds remaining budget ${remaining:.4f}")


class ConstraintViolationError(PermanentError):
    def __init__(self, constraint: str, current: Any, maximum: Any):
        self.constraint = constraint
        self.current = current
        self.maximum = maximum
        super().__init__(f"Constraint '{constraint}' violated: {current} >= {maximum}")
