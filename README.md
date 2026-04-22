# Group Judgment Agent

基于 `FastAPI + LangChain` 的群聊争议判定服务。它接收 OneBot v11 群消息事件，缓存最近消息，在收到 `判定 @甲 @乙 [10m]` 之类的命令后，先调用多个模型做初判，再将全部初判交给默认模型汇总，输出总评、每模型短评与评分，并通过 OneBot HTTP API 回发到群里。

## 功能范围

- 仅处理 OneBot v11 `group` 消息事件
- 仅处理中文纯文本争议
- 命令触发，不做自动触发
- 只保留运行期缓存和 JSON Lines 日志，不建数据库

## 运行要求

- Python 3.11+
- 一个支持 OneBot v11 HTTP 上报和 HTTP API 的外部进程
- 一个或多个兼容 OpenAI Chat Completions 的模型接口
- 一个 JSON 路由配置文件，用于定义不同 API 及其对应模型

## 环境变量

| 变量 | 说明 |
| --- | --- |
| `BRIDGE_ACCESS_TOKEN` | 入站事件鉴权 token，放在 `Authorization: Bearer <token>` 或 `X-Bridge-Token` |
| `ONEBOT_API_BASE_URL` | OneBot HTTP API 根地址，例如 `http://127.0.0.1:3000` |
| `ONEBOT_ACCESS_TOKEN` | OneBot HTTP API token |
| `LLM_CONFIG_PATH` | LLM JSON 配置文件路径，默认 `llm_config.json` |
| `DEFAULT_WINDOW_MINUTES` | 命令默认时间窗，默认 `15` |
| `MAX_WINDOW_MINUTES` | 最大时间窗，默认 `60` |
| `MESSAGE_CACHE_SIZE` | 每个群缓存消息数，默认 `1000` |
| `MESSAGE_TTL_SECONDS` | 消息 TTL，默认 `7200` |
| `ALLOWED_OPERATOR_IDS` | 允许触发命令的 QQ 号列表，逗号分隔 |
| `LOG_DIR` | 结构化日志目录，默认 `logs` |

## 安装

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .[dev]
```

## 启动

```bash
uvicorn judge_agent.main:app --host 0.0.0.0 --port 8000
```

## LLM JSON 配置

`LLM_CONFIG_PATH` 指向一个 JSON 文件。示例见仓库中的 `llm_config.example.json`。

```json
{
  "providers": [
    {
      "name": "openai",
      "base_url": "https://api.openai.com/v1",
      "api_key_env": "OPENAI_API_KEY",
      "timeout": 30,
      "models": ["gpt-4o-mini", "gpt-4.1-mini"]
    },
    {
      "name": "siliconflow",
      "base_url": "https://api.siliconflow.cn/v1",
      "api_key_env": "SILICONFLOW_API_KEY",
      "timeout": 30,
      "models": ["deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-72B-Instruct"]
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
      "model": "deepseek-ai/DeepSeek-V3"
    }
  ]
}
```

说明：

- 每个 `provider` 单独配置自己的 `base_url`、`api_key` 或 `api_key_env`、`timeout` 和 `models`
- `default_aggregator` 指定最终汇总模型
- `review_models` 指定参与初判的多个模型
- 建议使用 `api_key_env` 读取环境变量，不直接把密钥写进 JSON

## OneBot 接入

将外部 OneBot 进程的 HTTP 上报地址配置为：

```text
POST /onebot/v11/events
```

推荐同时配置请求头：

```text
Authorization: Bearer <BRIDGE_ACCESS_TOKEN>
```

## 命令格式

```text
判定 @甲 @乙
判定 @甲 @乙 10m
```

命令触发者必须是管理员、群主，或出现在 `ALLOWED_OPERATOR_IDS` 白名单中。
