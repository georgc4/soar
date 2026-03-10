"""SQLite persistence layer for SOAR runtime state."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from soar.database import Database

logger = logging.getLogger(__name__)

SCHEMA = """\
-- Runs
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    goal TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'running',
    budget REAL NOT NULL,
    total_cost REAL NOT NULL DEFAULT 0,
    started_at TEXT NOT NULL,
    completed_at TEXT
);

-- Agents
CREATE TABLE IF NOT EXISTS agents (
    agent_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    role TEXT NOT NULL,
    goal TEXT NOT NULL,
    model TEXT NOT NULL,
    parent_id TEXT,
    depth INTEGER NOT NULL,
    status TEXT NOT NULL DEFAULT 'alive',
    budget_allocated REAL NOT NULL DEFAULT 0,
    budget_spent REAL NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    killed_at TEXT,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);

-- Events (append-only log)
CREATE TABLE IF NOT EXISTS events (
    event_id TEXT PRIMARY KEY,
    run_id TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    event_type TEXT NOT NULL,
    agent_id TEXT,
    task_id TEXT,
    data TEXT NOT NULL DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id, timestamp);

-- Org snapshots (organizational memory)
CREATE TABLE IF NOT EXISTS org_snapshots (
    snapshot_id TEXT PRIMARY KEY,
    goal_description TEXT NOT NULL,
    goal_embedding BLOB,
    topology TEXT NOT NULL,
    tools_synthesized TEXT NOT NULL DEFAULT '[]',
    tools_reused TEXT NOT NULL DEFAULT '[]',
    outcome TEXT NOT NULL DEFAULT '{}',
    reflections TEXT NOT NULL DEFAULT '[]',
    created_at TEXT NOT NULL
);

-- Tool registry
CREATE TABLE IF NOT EXISTS tools (
    tool_name TEXT PRIMARY KEY,
    source TEXT NOT NULL DEFAULT 'bootstrap',
    code TEXT,
    provider TEXT DEFAULT '',
    created_at TEXT NOT NULL,
    last_used_at TEXT
);

-- Escalations
CREATE TABLE IF NOT EXISTS escalations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    severity TEXT NOT NULL,
    message TEXT NOT NULL,
    tool_name TEXT,
    escalated_to TEXT,
    created_at TEXT NOT NULL,
    FOREIGN KEY (run_id) REFERENCES runs(run_id)
);
CREATE INDEX IF NOT EXISTS idx_escalations_run ON escalations(run_id);

-- Integration lessons (from capability engine)
CREATE TABLE IF NOT EXISTS integration_lessons (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    capability TEXT NOT NULL,
    phase TEXT NOT NULL,
    lesson TEXT NOT NULL,
    severity TEXT NOT NULL DEFAULT 'warning',
    created_at TEXT NOT NULL DEFAULT (datetime('now'))
);
"""


class MemoryStore:
    """Persistence layer for SOAR state: events, org snapshots, tools, lessons."""

    def __init__(self, db_path: str | Path = "data/soar.db"):
        self.db = Database(db_path)
        self.db.executescript(SCHEMA)

    def close(self):
        self.db.close()

    # ------------------------------------------------------------------
    # Events
    # ------------------------------------------------------------------

    def log_event(self, event_id: str, run_id: str, timestamp: str, event_type: str,
                  agent_id: str | None = None, task_id: str | None = None, data: dict | None = None):
        self.db.execute(
            "INSERT INTO events (event_id, run_id, timestamp, event_type, agent_id, task_id, data) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (event_id, run_id, timestamp, event_type, agent_id, task_id, json.dumps(data or {})),
        )
        self.db.commit()

    def get_events(self, run_id: str, limit: int = 100) -> list[dict]:
        rows = self.db.fetch_all(
            "SELECT * FROM events WHERE run_id = ? ORDER BY timestamp DESC LIMIT ?",
            (run_id, limit),
        )
        for r in rows:
            r["data"] = json.loads(r["data"]) if r.get("data") else {}
        return rows

    # ------------------------------------------------------------------
    # Org snapshots
    # ------------------------------------------------------------------

    def save_snapshot(self, snapshot_id: str, goal: str, embedding: bytes | None,
                      topology: dict, tools_synthesized: list, tools_reused: list,
                      outcome: dict, reflections: list, created_at: str):
        self.db.execute(
            "INSERT INTO org_snapshots (snapshot_id, goal_description, goal_embedding, "
            "topology, tools_synthesized, tools_reused, outcome, reflections, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (snapshot_id, goal, embedding,
             json.dumps(topology), json.dumps(tools_synthesized), json.dumps(tools_reused),
             json.dumps(outcome), json.dumps(reflections), created_at),
        )
        self.db.commit()

    def get_all_snapshots(self) -> list[dict]:
        rows = self.db.fetch_all("SELECT * FROM org_snapshots ORDER BY created_at DESC")
        for r in rows:
            r["topology"] = json.loads(r["topology"])
            r["tools_synthesized"] = json.loads(r["tools_synthesized"])
            r["tools_reused"] = json.loads(r["tools_reused"])
            r["outcome"] = json.loads(r["outcome"])
            r["reflections"] = json.loads(r["reflections"])
        return rows

    # ------------------------------------------------------------------
    # Integration lessons
    # ------------------------------------------------------------------

    def add_integration_lesson(self, capability: str, phase: str, lesson: str,
                                provider: str = "", severity: str = "warning"):
        self.db.execute(
            "INSERT INTO integration_lessons (capability, phase, lesson, severity) VALUES (?, ?, ?, ?)",
            (capability, phase, lesson, severity),
        )
        self.db.commit()

    def get_integration_lessons(self, limit: int = 30) -> list[dict]:
        return self.db.fetch_all(
            "SELECT * FROM integration_lessons ORDER BY id DESC LIMIT ?", (limit,),
        )

    # ------------------------------------------------------------------
    # Escalations
    # ------------------------------------------------------------------

    def save_escalation(self, run_id: str, agent_id: str, severity: str, message: str,
                        tool_name: str | None, escalated_to: str | None, created_at: str):
        self.db.execute(
            "INSERT INTO escalations (run_id, agent_id, severity, message, tool_name, escalated_to, created_at) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (run_id, agent_id, severity, message, tool_name, escalated_to, created_at),
        )
        self.db.commit()

    def get_escalations(self, run_id: str) -> list[dict]:
        return self.db.fetch_all(
            "SELECT * FROM escalations WHERE run_id = ? ORDER BY created_at", (run_id,),
        )

    # ------------------------------------------------------------------
    # Runs
    # ------------------------------------------------------------------

    def create_run(self, run_id: str, goal: str, budget: float, started_at: str):
        self.db.execute(
            "INSERT INTO runs (run_id, goal, budget, started_at) VALUES (?, ?, ?, ?)",
            (run_id, goal, budget, started_at),
        )
        self.db.commit()

    def update_run(self, run_id: str, **kwargs):
        sets = ", ".join(f"{k} = ?" for k in kwargs)
        vals = list(kwargs.values()) + [run_id]
        self.db.execute(f"UPDATE runs SET {sets} WHERE run_id = ?", tuple(vals))
        self.db.commit()

    def get_run(self, run_id: str) -> dict | None:
        return self.db.fetch_one("SELECT * FROM runs WHERE run_id = ?", (run_id,))

    # ------------------------------------------------------------------
    # Agents
    # ------------------------------------------------------------------

    def save_agent(self, agent_id: str, run_id: str, role: str, goal: str, model: str,
                   parent_id: str | None, depth: int, budget_allocated: float, created_at: str):
        self.db.execute(
            "INSERT INTO agents (agent_id, run_id, role, goal, model, parent_id, depth, "
            "budget_allocated, created_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (agent_id, run_id, role, goal, model, parent_id, depth, budget_allocated, created_at),
        )
        self.db.commit()

    def update_agent(self, agent_id: str, **kwargs):
        sets = ", ".join(f"{k} = ?" for k in kwargs)
        vals = list(kwargs.values()) + [agent_id]
        self.db.execute(f"UPDATE agents SET {sets} WHERE agent_id = ?", tuple(vals))
        self.db.commit()

    def get_agents(self, run_id: str) -> list[dict]:
        return self.db.fetch_all(
            "SELECT * FROM agents WHERE run_id = ? ORDER BY depth, created_at", (run_id,),
        )
