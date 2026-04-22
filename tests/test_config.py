from __future__ import annotations

from pathlib import Path

from judge_agent.config import load_llm_routing_config


def test_load_llm_routing_config_reads_providers_and_targets(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "openai-secret")
    config_path = tmp_path / "llm_config.json"
    config_path.write_text(
        """
{
  "providers": [
    {
      "name": "openai",
      "base_url": "https://api.openai.com/v1",
      "api_key_env": "OPENAI_API_KEY",
      "timeout": 31,
      "models": ["gpt-4o-mini", "gpt-4.1-mini"]
    },
    {
      "name": "siliconflow",
      "base_url": "https://api.siliconflow.cn/v1",
      "api_key": "sf-token",
      "timeout": 22,
      "models": ["deepseek-chat"]
    }
  ],
  "default_aggregator": {
    "provider": "openai",
    "model": "gpt-4o-mini"
  },
  "review_models": [
    {
      "provider": "openai",
      "model": "gpt-4.1-mini"
    },
    {
      "provider": "siliconflow",
      "model": "deepseek-chat"
    }
  ]
}
""".strip(),
        encoding="utf-8",
    )

    routing = load_llm_routing_config(str(config_path))

    assert routing.default_aggregator is not None
    assert routing.default_aggregator.provider == "openai"
    assert routing.default_aggregator.model == "gpt-4o-mini"
    assert [f"{item.provider}:{item.model}" for item in routing.review_models] == [
        "openai:gpt-4.1-mini",
        "siliconflow:deepseek-chat",
    ]
    assert routing.providers["openai"].api_key == "openai-secret"
    assert routing.providers["siliconflow"].api_key == "sf-token"
    assert routing.providers["siliconflow"].timeout == 22.0
