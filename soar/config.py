from __future__ import annotations

from pathlib import Path

from pydantic_settings import BaseSettings

_PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    # LiteLLM — model-agnostic (overridden by .env SOAR_MODEL_* vars)
    model_strategic: str = "anthropic/claude-opus-4-20250514"
    model_coordination: str = "anthropic/claude-sonnet-4-20250514"
    model_execution: str = "anthropic/claude-haiku-4-5-20251001"

    # Budget
    max_budget_usd: float = 50.0

    # Runtime constraints
    max_depth: int = 3
    max_agents: int = 20
    min_budget_to_spawn: float = 0.10
    max_concurrent_llm_calls: int = 5
    max_retries_per_task: int = 3
    max_capability_discoveries_per_task: int = 1
    max_critic_reevaluations: int = 2
    max_critic_retries: int = 2  # re-run agent with critic feedback on failure
    circuit_breaker_threshold: int = 3
    health_window_size: int = 5

    # Directories
    data_dir: str = "data"
    tools_dir: str = "data/tools"

    # Server (dashboard)
    server_port: int = 8000

    # Web search provider for capability engine
    web_search_provider: str = "tavily"  # tavily | serper | brave
    tavily_api_key: str = ""
    serper_api_key: str = ""
    brave_api_key: str = ""

    # Escalation
    tool_failure_threshold: int = 3
    escalation_auto_pause_on_critical: bool = True

    # Timeouts
    llm_timeout: int = 120
    tool_timeout: int = 60
    code_execution_timeout: int = 30

    # Logging
    log_level: str = "INFO"

    model_config = {"env_file": str(_PROJECT_ROOT / ".env"), "env_prefix": "SOAR_", "extra": "ignore"}
