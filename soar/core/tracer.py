"""Run tracer: captures every LLM call, tool call, and response for inspection.

Writes a human-readable trace file per run to data/traces/<run_id>.md
"""

from __future__ import annotations

import json
import time
from datetime import datetime, timezone
from pathlib import Path


class RunTracer:
    """Captures detailed trace of every interaction in a run."""

    def __init__(self, run_id: str, trace_dir: str = "data/traces"):
        self.run_id = run_id
        self._entries: list[dict] = []
        self._start_time = time.time()
        self._trace_dir = Path(trace_dir)
        self._trace_dir.mkdir(parents=True, exist_ok=True)
        self._file = self._trace_dir / f"{run_id}.md"
        self._enabled = True

    def disable(self):
        self._enabled = False

    def agent_started(self, agent_id: str, role: str, goal: str, model: str, budget: float, depth: int):
        self._append({
            "type": "agent_started",
            "agent_id": agent_id,
            "role": role,
            "goal": goal,
            "model": model,
            "budget": budget,
            "depth": depth,
        })

    def llm_request(self, agent_id: str, model: str, messages: list[dict], tools: list[str]):
        self._append({
            "type": "llm_request",
            "agent_id": agent_id,
            "model": model,
            "message_count": len(messages),
            "last_message": _format_message(messages[-1]) if messages else None,
            "tools_available": tools,
        })

    def llm_response(self, agent_id: str, content: str, tool_calls: list[dict],
                     cost: float, input_tokens: int, output_tokens: int):
        self._append({
            "type": "llm_response",
            "agent_id": agent_id,
            "content": content,
            "tool_calls": tool_calls,
            "cost": cost,
            "input_tokens": input_tokens,
            "output_tokens": output_tokens,
        })

    def tool_call(self, agent_id: str, tool_name: str, args: dict, result: dict | str):
        self._append({
            "type": "tool_call",
            "agent_id": agent_id,
            "tool_name": tool_name,
            "args": {k: str(v) for k, v in args.items()},
            "result": str(result),
        })

    def critic_result(self, agent_id: str, passed: bool, score: float,
                      feedback: str, capability_gap: str | None):
        self._append({
            "type": "critic",
            "agent_id": agent_id,
            "passed": passed,
            "score": score,
            "feedback": feedback,
            "capability_gap": capability_gap,
        })

    def spawn(self, parent_id: str, child_id: str, role: str, goal: str, budget: float):
        self._append({
            "type": "spawn",
            "parent_id": parent_id,
            "child_id": child_id,
            "role": role,
            "goal": goal,
            "budget": budget,
        })

    def kill(self, parent_id: str, child_id: str, agents_killed: int, budget_reclaimed: float):
        self._append({
            "type": "kill",
            "parent_id": parent_id,
            "child_id": child_id,
            "agents_killed": agents_killed,
            "budget_reclaimed": budget_reclaimed,
        })

    def escalation(self, agent_id: str, severity: str, message: str,
                   tool_name: str | None, escalated_to: str):
        self._append({
            "type": "escalation",
            "agent_id": agent_id,
            "severity": severity,
            "message": message,
            "tool_name": tool_name,
            "escalated_to": escalated_to,
        })

    def escalation_to_human(self, agent_id: str, severity: str, message: str):
        self._append({
            "type": "escalation_to_human",
            "agent_id": agent_id,
            "severity": severity,
            "message": message,
        })

    def critic_retry(self, agent_id: str, retry_number: int, feedback: str):
        self._append({
            "type": "critic_retry",
            "agent_id": agent_id,
            "retry_number": retry_number,
            "feedback": feedback,
        })

    def tool_broken(self, tool_name: str, failure_count: int):
        self._append({
            "type": "tool_broken",
            "tool_name": tool_name,
            "failure_count": failure_count,
        })

    def error(self, agent_id: str, error_type: str, message: str):
        self._append({
            "type": "error",
            "agent_id": agent_id,
            "error_type": error_type,
            "message": message,
        })

    def run_completed(self, total_cost: float, agents_spawned: int, duration: float):
        self._append({
            "type": "run_completed",
            "total_cost": total_cost,
            "agents_spawned": agents_spawned,
            "duration_seconds": duration,
        })

    # ------------------------------------------------------------------
    # Output
    # ------------------------------------------------------------------

    def _append(self, entry: dict):
        if not self._enabled:
            return
        entry["timestamp"] = time.time() - self._start_time
        self._entries.append(entry)
        # Write incrementally
        self._write_entry_to_file(entry)

    def _write_entry_to_file(self, entry: dict):
        """Append a single entry to the trace file in readable markdown."""
        ts = entry["timestamp"]
        etype = entry["type"]

        with open(self._file, "a") as f:
            if len(self._entries) == 1:
                f.write(f"# Trace: {self.run_id}\n")
                f.write(f"Started: {datetime.now(timezone.utc).isoformat()}\n\n")

            f.write(f"---\n### [{ts:6.1f}s] {etype}\n\n")

            if etype == "agent_started":
                f.write(f"**Agent:** `{entry['agent_id']}` | "
                        f"**Role:** {entry['role']} | "
                        f"**Model:** {entry['model']} | "
                        f"**Budget:** ${entry['budget']:.2f} | "
                        f"**Depth:** {entry['depth']}\n\n"
                        f"**Goal:** {entry['goal']}\n\n")

            elif etype == "llm_request":
                f.write(f"**Agent:** `{entry['agent_id']}` → `{entry['model']}`\n"
                        f"Messages: {entry['message_count']} | "
                        f"Tools: {', '.join(entry['tools_available'])}\n\n")
                if entry.get("last_message"):
                    f.write(f"```\n{entry['last_message']}\n```\n\n")

            elif etype == "llm_response":
                f.write(f"**Agent:** `{entry['agent_id']}` | "
                        f"Cost: ${entry['cost']:.4f} | "
                        f"Tokens: {entry['input_tokens']}→{entry['output_tokens']}\n\n")
                if entry["tool_calls"]:
                    f.write("**Tool calls:**\n")
                    for tc in entry["tool_calls"]:
                        f.write(f"- `{tc['name']}({json.dumps(tc.get('args', {}), default=str)})`\n")
                    f.write("\n")
                if entry["content"]:
                    f.write(f"**Response:**\n```\n{entry['content']}\n```\n\n")

            elif etype == "tool_call":
                f.write(f"**Agent:** `{entry['agent_id']}` | "
                        f"Tool: `{entry['tool_name']}`\n\n"
                        f"**Args:** `{json.dumps(entry['args'], default=str)}`\n\n"
                        f"**Result:**\n```\n{entry['result']}\n```\n\n")

            elif etype == "critic":
                icon = "PASS" if entry["passed"] else "FAIL"
                f.write(f"**Agent:** `{entry['agent_id']}` | "
                        f"**{icon}** | Score: {entry['score']:.2f}\n\n"
                        f"Feedback: {entry['feedback']}\n")
                if entry.get("capability_gap"):
                    f.write(f"Capability gap: `{entry['capability_gap']}`\n")
                f.write("\n")

            elif etype == "spawn":
                f.write(f"`{entry['parent_id']}` → spawned → "
                        f"`{entry['child_id']}` ({entry['role']}, ${entry['budget']:.2f})\n\n"
                        f"Goal: {entry['goal']}\n\n")

            elif etype == "kill":
                f.write(f"`{entry['parent_id']}` → killed → "
                        f"`{entry['child_id']}` "
                        f"({entry['agents_killed']} killed, ${entry['budget_reclaimed']:.2f} reclaimed)\n\n")

            elif etype == "escalation":
                tool_info = f" (tool: `{entry['tool_name']}`)" if entry.get("tool_name") else ""
                f.write(f"**ESCALATION** [{entry['severity'].upper()}] "
                        f"from `{entry['agent_id']}` → `{entry['escalated_to']}`{tool_info}\n\n"
                        f"{entry['message']}\n\n")

            elif etype == "escalation_to_human":
                f.write(f"**ESCALATION TO HUMAN** [{entry['severity'].upper()}] "
                        f"from `{entry['agent_id']}`\n\n"
                        f"{entry['message']}\n\n")

            elif etype == "critic_retry":
                f.write(f"**CRITIC RETRY** #{entry['retry_number']} for "
                        f"`{entry['agent_id']}`\n\n"
                        f"Feedback:\n```\n{entry['feedback']}\n```\n\n")

            elif etype == "tool_broken":
                f.write(f"**TOOL BROKEN:** `{entry['tool_name']}` "
                        f"(after {entry['failure_count']} failures)\n\n")

            elif etype == "error":
                f.write(f"**Agent:** `{entry['agent_id']}` | "
                        f"**{entry['error_type']}**\n\n"
                        f"```\n{entry['message']}\n```\n\n")

            elif etype == "run_completed":
                f.write(f"**Total cost:** ${entry['total_cost']:.4f} | "
                        f"**Agents:** {entry['agents_spawned']} | "
                        f"**Duration:** {entry['duration_seconds']:.1f}s\n\n")

    def get_entries(self) -> list[dict]:
        return list(self._entries)

    @property
    def trace_file(self) -> Path:
        return self._file


def _format_message(msg: dict) -> str:
    role = msg.get("role", "?")
    content = msg.get("content", "")
    return f"[{role}] {content}"
