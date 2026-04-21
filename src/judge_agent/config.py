from __future__ import annotations

import os
from dataclasses import dataclass, field


def _parse_csv_ids(raw_value: str | None) -> set[int]:
    if not raw_value:
        return set()
    values: set[int] = set()
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        values.add(int(item))
    return values


def _parse_csv_strings(raw_value: str | None) -> list[str]:
    if not raw_value:
        return []
    values: list[str] = []
    for item in raw_value.split(","):
        item = item.strip()
        if not item:
            continue
        values.append(item)
    return values


@dataclass(slots=True)
class Settings:
    bridge_access_token: str = ""
    onebot_api_base_url: str = "http://127.0.0.1:5700"
    onebot_access_token: str = ""
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    llm_review_models: list[str] = field(default_factory=list)
    llm_timeout: float = 30.0
    default_window_minutes: int = 15
    max_window_minutes: int = 60
    message_cache_size: int = 1000
    message_ttl_seconds: int = 7200
    allowed_operator_ids: set[int] = field(default_factory=set)
    log_dir: str = "logs"

    @classmethod
    def from_env(cls) -> "Settings":
        return cls(
            bridge_access_token=os.getenv("BRIDGE_ACCESS_TOKEN", ""),
            onebot_api_base_url=os.getenv("ONEBOT_API_BASE_URL", "http://127.0.0.1:5700"),
            onebot_access_token=os.getenv("ONEBOT_ACCESS_TOKEN", ""),
            llm_base_url=os.getenv("LLM_BASE_URL", ""),
            llm_api_key=os.getenv("LLM_API_KEY", ""),
            llm_model=os.getenv("LLM_MODEL", ""),
            llm_review_models=_parse_csv_strings(os.getenv("LLM_REVIEW_MODELS")),
            llm_timeout=float(os.getenv("LLM_TIMEOUT", "30")),
            default_window_minutes=int(os.getenv("DEFAULT_WINDOW_MINUTES", "15")),
            max_window_minutes=int(os.getenv("MAX_WINDOW_MINUTES", "60")),
            message_cache_size=int(os.getenv("MESSAGE_CACHE_SIZE", "1000")),
            message_ttl_seconds=int(os.getenv("MESSAGE_TTL_SECONDS", "7200")),
            allowed_operator_ids=_parse_csv_ids(os.getenv("ALLOWED_OPERATOR_IDS")),
            log_dir=os.getenv("LOG_DIR", "logs"),
        )
