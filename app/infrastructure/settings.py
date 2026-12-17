from __future__ import annotations

from pathlib import Path
from typing import Literal

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


def _parse_map(raw: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for part in raw.split(","):
        part = part.strip()
        if not part:
            continue
        key, _, tenant = part.partition("=")
        if key.strip():
            out[key.strip()] = tenant.strip() or "default"
    return out


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=str(Path(__file__).resolve().parents[2] / ".env"), extra="ignore")

    api_keys: str
    operator_keys: str = ""
    llm_provider: Literal["claude", "gemini"] = "claude"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-3.5-flash-lite"
    extraction_model: str = "claude-opus-5-5"
    digest_model: str = "claude-opus-5-5"
    digest_max_tokens: int = 500
    embed_model: str = "BAAI/bge-small-en-v1.5"
    embed_enabled: bool = True
    semantic_min_cosine: float = 0.5
    extract_every_n_turns: int = 8
    session_idle_minutes: int = 30
    cache_max_entries: int = 10000
    cache_ttl_seconds: float = 60
    worker_enabled: bool = True
    worker_poll_seconds: float = 0.5

    @field_validator("api_keys")
    @classmethod
    def _non_empty(cls, v: str) -> str:
        if not _parse_map(v):
            raise ValueError("api_keys must not be empty")
        return v

    @property
    def api_key_map(self) -> dict[str, str]:
        return _parse_map(self.api_keys)

    @property
    def operator_key_set(self) -> set[str]:
        return {k.strip() for k in self.operator_keys.split(",") if k.strip()}
