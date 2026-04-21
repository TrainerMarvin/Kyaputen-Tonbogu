from __future__ import annotations

import json
import time
from dataclasses import dataclass

from pydantic import ValidationError

from .models import EvidenceBundle, JudgmentResult


SYSTEM_PROMPT = """你是一个群聊争议判定助手。
你只能根据给定证据作答，不能补充群外信息，不能想象未提供的事实。
你需要同时判断：
1. 哪一方的论点更站得住脚；
2. 双方行为上的过错比例。

输出必须是 JSON，字段必须与指定 schema 完全一致，不能输出额外文本。
允许的状态为 ok、insufficient_evidence、not_applicable、model_error。
允许的 winner 为 side_a、side_b、tie、unclear。
若证据不足，就输出 insufficient_evidence 和 unclear。
禁止给出法律建议、医疗建议、现实惩戒建议。"""


@dataclass(slots=True)
class LLMConfig:
    base_url: str
    api_key: str
    model: str
    timeout: float


class LLMJudge:
    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    async def judge(self, evidence: EvidenceBundle) -> tuple[JudgmentResult, float]:
        started_at = time.perf_counter()
        if not all([self._config.base_url, self._config.api_key, self._config.model]):
            fallback = _build_model_error_result(
                evidence=evidence,
                reason="LLM 配置不完整，无法发起判定",
            )
            return fallback, (time.perf_counter() - started_at) * 1000

        last_error = "模型输出异常，无法生成可信结果"
        for _ in range(2):
            try:
                raw_content = await self._invoke_model(evidence)
                data = json.loads(raw_content)
                result = JudgmentResult.model_validate(data)
                return result, (time.perf_counter() - started_at) * 1000
            except (json.JSONDecodeError, ValidationError, ValueError):
                last_error = "模型输出异常，无法生成可信结果"
            except Exception as exc:  # noqa: BLE001
                last_error = f"模型调用失败：{exc.__class__.__name__}"

        fallback = _build_model_error_result(
            evidence=evidence,
            reason=last_error,
        )
        return fallback, (time.perf_counter() - started_at) * 1000

    async def _invoke_model(self, evidence: EvidenceBundle) -> str:
        from langchain_openai import ChatOpenAI
        from langchain_core.messages import HumanMessage, SystemMessage

        model = ChatOpenAI(
            base_url=self._config.base_url,
            api_key=self._config.api_key,
            model=self._config.model,
            timeout=self._config.timeout,
            temperature=0,
        )
        response = await model.ainvoke(
            [
                SystemMessage(content=SYSTEM_PROMPT),
                HumanMessage(content=_render_human_prompt(evidence)),
            ]
        )
        return str(response.content)


def _render_human_prompt(evidence: EvidenceBundle) -> str:
    lines = [
        "请只基于以下证据输出 JSON。",
        "字段要求：status,winner,fault_ratio_a,fault_ratio_b,confidence,summary,reasons,evidence_message_ids,safety_note",
        f"side_a={evidence.side_a_user_id}",
        f"side_b={evidence.side_b_user_id}",
        f"time_window_minutes={evidence.time_window_minutes}",
        "main_messages:",
    ]
    for message in evidence.main_messages:
        lines.append(
            (
                f"- id={message.message_id} user={message.user_id} time={message.timestamp.isoformat()} "
                f"text={message.plain_text!r}"
            )
        )
    if evidence.auxiliary_messages:
        lines.append("auxiliary_messages:")
        for message in evidence.auxiliary_messages:
            lines.append(
                (
                    f"- id={message.message_id} user={message.user_id} time={message.timestamp.isoformat()} "
                    f"text={message.plain_text!r}"
                )
            )
    else:
        lines.append("auxiliary_messages: []")
    lines.append(
        "safety_note 必须固定为：基于当前证据的自动分析，不构成正式仲裁"
    )
    return "\n".join(lines)


def _build_model_error_result(evidence: EvidenceBundle, reason: str) -> JudgmentResult:
    return JudgmentResult(
        status="model_error",
        winner="unclear",
        fault_ratio_a=50,
        fault_ratio_b=50,
        confidence=0.0,
        summary="本次判定失败，请稍后再试。",
        reasons=[reason],
        evidence_message_ids=evidence.evidence_message_ids,
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
    )
