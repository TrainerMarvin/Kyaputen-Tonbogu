from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path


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


@dataclass(slots=True)
class ProviderConfig:
    name: str
    base_url: str
    api_key: str
    models: list[str]
    timeout: float = 30.0


@dataclass(slots=True)
class ModelTarget:
    provider: str
    model: str


@dataclass(slots=True)
class LLMRoutingConfig:
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    default_aggregator: ModelTarget | None = None
    review_models: list[ModelTarget] = field(default_factory=list)

    def get_provider(self, provider_name: str) -> ProviderConfig | None:
        return self.providers.get(provider_name)


@dataclass(slots=True)
class Settings:
    bridge_access_token: str = ""
    onebot_api_base_url: str = "http://127.0.0.1:5700"
    onebot_access_token: str = ""
    llm_config_path: str = "llm_config.json"
    llm_config: LLMRoutingConfig = field(default_factory=LLMRoutingConfig)
    default_window_minutes: int = 15
    max_window_minutes: int = 60
    message_cache_size: int = 1000
    message_ttl_seconds: int = 7200
    allowed_operator_ids: set[int] = field(default_factory=set)
    log_dir: str = "logs"

    @classmethod
    def from_env(cls) -> "Settings":
        llm_config_path = os.getenv("LLM_CONFIG_PATH", "llm_config.json")
        return cls(
            bridge_access_token=os.getenv("BRIDGE_ACCESS_TOKEN", ""),
            onebot_api_base_url=os.getenv("ONEBOT_API_BASE_URL", "http://127.0.0.1:5700"),
            onebot_access_token=os.getenv("ONEBOT_ACCESS_TOKEN", ""),
            llm_config_path=llm_config_path,
            llm_config=load_llm_routing_config(llm_config_path),
            default_window_minutes=int(os.getenv("DEFAULT_WINDOW_MINUTES", "15")),
            max_window_minutes=int(os.getenv("MAX_WINDOW_MINUTES", "60")),
            message_cache_size=int(os.getenv("MESSAGE_CACHE_SIZE", "1000")),
            message_ttl_seconds=int(os.getenv("MESSAGE_TTL_SECONDS", "7200")),
            allowed_operator_ids=_parse_csv_ids(os.getenv("ALLOWED_OPERATOR_IDS")),
            log_dir=os.getenv("LOG_DIR", "logs"),
        )


def load_llm_routing_config(path: str) -> LLMRoutingConfig:
    config_path = Path(path)
    if not config_path.exists():
        return LLMRoutingConfig()

    payload = json.loads(config_path.read_text(encoding="utf-8"))
    providers: dict[str, ProviderConfig] = {}
    for item in payload.get("providers", []):
        name = str(item["name"])
        providers[name] = ProviderConfig(
            name=name,
            base_url=str(item["base_url"]).rstrip("/"),
            api_key=_resolve_api_key(item),
            models=[str(model) for model in item.get("models", [])],
            timeout=float(item.get("timeout", 30)),
        )

    default_aggregator_payload = payload.get("default_aggregator")
    default_aggregator = (
        ModelTarget(
            provider=str(default_aggregator_payload["provider"]),
            model=str(default_aggregator_payload["model"]),
        )
        if default_aggregator_payload
        else None
    )

    review_models = [
        ModelTarget(provider=str(item["provider"]), model=str(item["model"]))
        for item in payload.get("review_models", [])
    ]

    return LLMRoutingConfig(
        providers=providers,
        default_aggregator=default_aggregator,
        review_models=review_models,
    )


def _resolve_api_key(provider_payload: dict) -> str:
    if provider_payload.get("api_key"):
        return str(provider_payload["api_key"])
    api_key_env = provider_payload.get("api_key_env")
    if api_key_env:
        return os.getenv(str(api_key_env), "")
    return ""
