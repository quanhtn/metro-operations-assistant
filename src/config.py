"""Settings, read from environment variables or a .env file."""

from pathlib import Path
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict

ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=ROOT / ".env", extra="ignore")

    ollama_base_url: str = "http://127.0.0.1:11434"
    chat_model: str = "qwen3:8b"
    chat_thinking: bool = False  # True lets Qwen reason before each reply: slower
    context_tokens: int = 8192
    embedding_model: str = "qwen3-embedding:0.6b"
    reranker_model: str = "ms-marco-MiniLM-L-12-v2"
    database_path: Path = ROOT / "metro.db"

    max_model_calls: int = 10
    max_tool_calls: int = 15
    max_run_seconds: float = 180
    max_malformed_replies: int = 3  # in a row
    max_rejections: int = 2
    tool_timeout_seconds: float = 5
    search_timeout_seconds: float = 15  # then keywords alone
    tool_retries: int = 2
    retry_delay_seconds: float = 0.5
    history_runs: int = 5  # earlier runs of a session shown to the agent

    # Makes the mock incident system save the incident and then time out.
    mock_incident_behaviour: Literal["normal", "timeout_after_create"] = "normal"

    @property
    def checkpoint_path(self) -> Path:
        return self.database_path.with_suffix(".checkpoints.db")
