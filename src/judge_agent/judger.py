from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass

from pydantic import BaseModel, Field, ValidationError, model_validator

from .config import LLMRoutingConfig, ModelTarget, ProviderConfig
from .models import EvidenceBundle, JudgmentResult, JudgmentStatus, ModelReview, Winner


EXPERT_SYSTEM_PROMPT = """你是一个群聊争议初判助手。
你只能根据给定证据作答，不能补充群外信息，不能想象未提供的事实。
你需要同时判断：
1. 哪一方的论点更站得住脚；
2. 双方行为上的过错比例。

输出必须是 JSON，字段必须与指定 schema 完全一致，不能输出额外文本。
允许的状态为 ok、insufficient_evidence、not_applicable、model_error。
允许的 winner 为 side_a、side_b、tie、unclear。
若证据不足，就输出 insufficient_evidence 和 unclear。
禁止给出法律建议、医疗建议、现实惩戒建议。"""

AGGREGATOR_SYSTEM_PROMPT = """你是一个群聊争议汇总助手。
你会收到多个模型的初判结果。你的职责是：
1. 汇总这些初判，形成一个总评；
2. 将每个模型的结论压缩成短评和评分；
3. 输出最终 JSON，不能输出额外文本。

最终输出必须保持中立、简洁、可公开发到群里。
评分使用 score_a 和 score_b，范围 0-100，且和必须为 100。
comment 必须是每个模型的精简评语，长度要短。
safety_note 必须固定为：基于当前证据的自动分析，不构成正式仲裁
禁止给出法律建议、医疗建议、现实惩戒建议。"""


@dataclass(slots=True)
class LLMConfig:
    routing: LLMRoutingConfig


class ExpertJudgment(BaseModel):
    status: JudgmentStatus
    winner: Winner
    fault_ratio_a: int = Field(ge=0, le=100)
    fault_ratio_b: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1, max_length=220)
    reasons: list[str] = Field(min_length=0, max_length=3)

    @model_validator(mode="after")
    def validate_fault_ratio_sum(self) -> "ExpertJudgment":
        if self.fault_ratio_a + self.fault_ratio_b != 100:
            raise ValueError("fault ratios must sum to 100")
        return self


class AggregateJudgmentPayload(BaseModel):
    status: JudgmentStatus
    winner: Winner
    fault_ratio_a: int = Field(ge=0, le=100)
    fault_ratio_b: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1, max_length=200)
    reasons: list[str] = Field(min_length=0, max_length=3)
    safety_note: str = Field(min_length=1, max_length=60)
    model_reviews: list[ModelReview] = Field(min_length=1, max_length=8)

    @model_validator(mode="after")
    def validate_fault_ratio_sum(self) -> "AggregateJudgmentPayload":
        if self.fault_ratio_a + self.fault_ratio_b != 100:
            raise ValueError("fault ratios must sum to 100")
        return self


@dataclass(slots=True)
class ExpertCallResult:
    target: ModelTarget
    judgment: ExpertJudgment | None
    error: str | None = None

    @property
    def label(self) -> str:
        return f"{self.target.provider}:{self.target.model}"


class LLMJudge:
    def __init__(self, config: LLMConfig) -> None:
        self._config = config

    async def judge(self, evidence: EvidenceBundle) -> tuple[JudgmentResult, float]:
        started_at = time.perf_counter()
        aggregator = self._config.routing.default_aggregator
        review_models = self._config.routing.review_models or ([aggregator] if aggregator else [])
        if aggregator is None or not review_models:
            fallback = _build_model_error_result(
                evidence=evidence,
                reason="LLM JSON 配置不完整，无法发起判定",
            )
            return fallback, (time.perf_counter() - started_at) * 1000

        expert_results = await asyncio.gather(
            *(self._run_expert_model(target, evidence) for target in review_models)
        )
        successful_experts = [item for item in expert_results if item.judgment is not None]
        if not successful_experts:
            fallback = _build_model_error_result(
                evidence=evidence,
                reason="所有初判模型都调用失败",
            )
            return fallback, (time.perf_counter() - started_at) * 1000

        aggregated = await self._aggregate_results(evidence, aggregator, expert_results)
        if aggregated is None:
            fallback = _build_fallback_from_experts(evidence, expert_results)
            return fallback, (time.perf_counter() - started_at) * 1000

        result = JudgmentResult(
            status=aggregated.status,
            winner=aggregated.winner,
            fault_ratio_a=aggregated.fault_ratio_a,
            fault_ratio_b=aggregated.fault_ratio_b,
            confidence=aggregated.confidence,
            summary=aggregated.summary,
            reasons=aggregated.reasons,
            evidence_message_ids=evidence.evidence_message_ids,
            safety_note=aggregated.safety_note,
            model_reviews=aggregated.model_reviews,
        )
        return result, (time.perf_counter() - started_at) * 1000

    async def _run_expert_model(self, target: ModelTarget, evidence: EvidenceBundle) -> ExpertCallResult:
        provider = self._resolve_provider(target)
        if provider is None:
            return ExpertCallResult(target=target, judgment=None, error="provider_not_found")
        if target.model not in provider.models:
            return ExpertCallResult(target=target, judgment=None, error="model_not_allowed")
        if not provider.api_key or not provider.base_url:
            return ExpertCallResult(target=target, judgment=None, error="provider_credentials_missing")

        last_error = "模型输出异常，无法生成可信结果"
        for _ in range(2):
            try:
                raw_content = await self._invoke_model(
                    provider=provider,
                    model_name=target.model,
                    system_prompt=EXPERT_SYSTEM_PROMPT,
                    user_prompt=_render_expert_prompt(evidence),
                )
                data = json.loads(raw_content)
                judgment = ExpertJudgment.model_validate(data)
                return ExpertCallResult(target=target, judgment=judgment)
            except (json.JSONDecodeError, ValidationError, ValueError):
                last_error = "模型输出异常，无法生成可信结果"
            except Exception as exc:  # noqa: BLE001
                last_error = f"模型调用失败：{exc.__class__.__name__}"
        return ExpertCallResult(target=target, judgment=None, error=last_error)

    async def _aggregate_results(
        self,
        evidence: EvidenceBundle,
        aggregator: ModelTarget,
        expert_results: list[ExpertCallResult],
    ) -> AggregateJudgmentPayload | None:
        provider = self._resolve_provider(aggregator)
        if provider is None or aggregator.model not in provider.models:
            return None
        if not provider.api_key or not provider.base_url:
            return None

        for _ in range(2):
            try:
                raw_content = await self._invoke_model(
                    provider=provider,
                    model_name=aggregator.model,
                    system_prompt=AGGREGATOR_SYSTEM_PROMPT,
                    user_prompt=_render_aggregator_prompt(evidence, expert_results),
                )
                data = json.loads(raw_content)
                return AggregateJudgmentPayload.model_validate(data)
            except (json.JSONDecodeError, ValidationError, ValueError):
                continue
            except Exception:  # noqa: BLE001
                continue
        return None

    def _resolve_provider(self, target: ModelTarget) -> ProviderConfig | None:
        return self._config.routing.get_provider(target.provider)

    async def _invoke_model(
        self,
        provider: ProviderConfig,
        model_name: str,
        system_prompt: str,
        user_prompt: str,
    ) -> str:
        from langchain_core.messages import HumanMessage, SystemMessage
        from langchain_openai import ChatOpenAI

        model = ChatOpenAI(
            base_url=provider.base_url,
            api_key=provider.api_key,
            model=model_name,
            timeout=provider.timeout,
            temperature=0,
        )
        response = await model.ainvoke(
            [
                SystemMessage(content=system_prompt),
                HumanMessage(content=user_prompt),
            ]
        )
        return str(response.content)


def _render_expert_prompt(evidence: EvidenceBundle) -> str:
    lines = [
        "请只基于以下证据输出 JSON。",
        "字段要求：status,winner,fault_ratio_a,fault_ratio_b,confidence,summary,reasons",
        f"side_a={evidence.side_a_user_id}",
        f"side_b={evidence.side_b_user_id}",
        f"time_window_minutes={evidence.time_window_minutes}",
        "main_messages:",
    ]
    for message in evidence.main_messages:
        lines.append(
            f"- id={message.message_id} user={message.user_id} time={message.timestamp.isoformat()} text={message.plain_text!r}"
        )
    if evidence.auxiliary_messages:
        lines.append("auxiliary_messages:")
        for message in evidence.auxiliary_messages:
            lines.append(
                f"- id={message.message_id} user={message.user_id} time={message.timestamp.isoformat()} text={message.plain_text!r}"
            )
    else:
        lines.append("auxiliary_messages: []")
    return "\n".join(lines)


def _render_aggregator_prompt(
    evidence: EvidenceBundle, expert_results: list[ExpertCallResult]
) -> str:
    lines = [
        "请根据以下多模型初判结果输出最终 JSON。",
        "字段要求：status,winner,fault_ratio_a,fault_ratio_b,confidence,summary,reasons,safety_note,model_reviews",
        "其中 model_reviews 每项字段为：model,winner,score_a,score_b,comment",
        f"side_a={evidence.side_a_user_id}",
        f"side_b={evidence.side_b_user_id}",
        f"evidence_message_ids={evidence.evidence_message_ids}",
        "expert_results:",
    ]
    for expert in expert_results:
        if expert.judgment is None:
            lines.append(f"- label={expert.label} error={expert.error!r}")
            continue
        lines.append(
            "- "
            + json.dumps(
                {
                    "model": expert.label,
                    "status": expert.judgment.status,
                    "winner": expert.judgment.winner,
                    "fault_ratio_a": expert.judgment.fault_ratio_a,
                    "fault_ratio_b": expert.judgment.fault_ratio_b,
                    "confidence": expert.judgment.confidence,
                    "summary": expert.judgment.summary,
                    "reasons": expert.judgment.reasons,
                },
                ensure_ascii=False,
            )
        )
    lines.append("safety_note 必须固定为：基于当前证据的自动分析，不构成正式仲裁")
    return "\n".join(lines)


def _build_fallback_from_experts(
    evidence: EvidenceBundle, expert_results: list[ExpertCallResult]
) -> JudgmentResult:
    reviews: list[ModelReview] = []
    successful = [item for item in expert_results if item.judgment is not None]
    for expert in successful[:8]:
        assert expert.judgment is not None
        reviews.append(
            ModelReview(
                model=expert.label,
                winner=expert.judgment.winner,
                score_a=expert.judgment.fault_ratio_a,
                score_b=expert.judgment.fault_ratio_b,
                comment=_shorten_comment(expert.judgment.summary, "汇总失败，保留原始摘要"),
            )
        )

    if successful:
        avg_fault_a = round(sum(item.judgment.fault_ratio_a for item in successful if item.judgment) / len(successful))
        avg_fault_b = 100 - avg_fault_a
        winner = _winner_from_scores(avg_fault_a, avg_fault_b)
        reasons = ["汇总模型失败，以下为各初判模型的简化结果"]
    else:
        avg_fault_a = 50
        avg_fault_b = 50
        winner = "unclear"
        reasons = ["所有初判模型都调用失败"]

    return JudgmentResult(
        status="ok" if successful else "model_error",
        winner=winner,
        fault_ratio_a=avg_fault_a,
        fault_ratio_b=avg_fault_b,
        confidence=0.0 if not successful else 0.4,
        summary="多模型已完成初判，但汇总模型失败，展示简化结果。",
        reasons=reasons,
        evidence_message_ids=evidence.evidence_message_ids,
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
        model_reviews=reviews,
    )


def _winner_from_scores(score_a: int, score_b: int) -> Winner:
    if score_a == score_b:
        return "tie"
    if score_a < score_b:
        return "side_a"
    return "side_b"


def _shorten_comment(text: str, fallback: str) -> str:
    value = text.strip() or fallback
    return value[:77] + "..." if len(value) > 80 else value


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
        model_reviews=[],
    )
