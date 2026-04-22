from __future__ import annotations

import uuid
from dataclasses import dataclass
from typing import Any, Protocol

import httpx

from .cache import MessageCache
from .command_parser import is_operator_allowed, parse_judge_command
from .config import Settings
from .evidence import insufficient_evidence_result, select_evidence
from .json_logger import DailyJsonLogger
from .judger import LLMConfig, LLMJudge
from .models import JudgmentResult
from .onebot import is_group_message_event, normalize_message_event
from .sender import OneBotSender


class JudgeProtocol(Protocol):
    async def judge(self, evidence: Any) -> tuple[JudgmentResult, float]:
        ...


class SenderProtocol(Protocol):
    async def send_group_message(self, group_id: int, message: str) -> None:
        ...


@dataclass(slots=True)
class AppServices:
    settings: Settings
    cache: MessageCache
    sender: SenderProtocol
    judger: JudgeProtocol
    logger: DailyJsonLogger


def build_services(settings: Settings) -> AppServices:
    return AppServices(
        settings=settings,
        cache=MessageCache(
            max_messages_per_group=settings.message_cache_size,
            ttl_seconds=settings.message_ttl_seconds,
        ),
        sender=OneBotSender(
            base_url=settings.onebot_api_base_url,
            access_token=settings.onebot_access_token,
        ),
        judger=LLMJudge(
            LLMConfig(
                routing=settings.llm_config,
            )
        ),
        logger=DailyJsonLogger(settings.log_dir),
    )


class EventService:
    def __init__(self, services: AppServices) -> None:
        self._services = services

    async def process_event(self, event: dict[str, Any]) -> dict[str, Any]:
        if not is_group_message_event(event):
            return {"status": "ignored", "reason": "not_group_message"}

        message = normalize_message_event(event)
        inserted = self._services.cache.add(message)
        if not inserted:
            return {"status": "ignored", "reason": "duplicate_message"}

        command = parse_judge_command(
            message,
            default_window_minutes=self._services.settings.default_window_minutes,
            max_window_minutes=self._services.settings.max_window_minutes,
        )
        if command is None:
            return {"status": "accepted", "reason": "message_cached"}

        if not is_operator_allowed(message, self._services.settings.allowed_operator_ids):
            denial = "仅管理员或白名单成员可以触发争议判定。"
            await self._safe_send(message.group_id, denial)
            return {"status": "rejected", "reason": "operator_not_allowed"}

        request_id = uuid.uuid4().hex
        evidence = select_evidence(self._services.cache, command)
        if evidence is None:
            result = insufficient_evidence_result(command)
            latency_ms = 0.0
        else:
            result, latency_ms = await self._services.judger.judge(evidence)

        text = self._format_group_reply(command.target_user_ids, command.window_minutes, result)
        await self._safe_send(message.group_id, text)
        self._services.logger.log(
            {
                "request_id": request_id,
                "group_id": command.group_id,
                "operator_user_id": command.operator_user_id,
                "target_user_ids": list(command.target_user_ids),
                "window_minutes": command.window_minutes,
                "selected_message_ids": result.evidence_message_ids,
                "aggregator_model": (
                    f"{self._services.settings.llm_config.default_aggregator.provider}:"
                    f"{self._services.settings.llm_config.default_aggregator.model}"
                    if self._services.settings.llm_config.default_aggregator
                    else ""
                ),
                "review_models": [
                    f"{item.provider}:{item.model}"
                    for item in self._services.settings.llm_config.review_models
                ],
                "status": result.status,
                "latency_ms": round(latency_ms, 2),
            }
        )
        return {"status": "completed", "request_id": request_id, "result_status": result.status}

    async def _safe_send(self, group_id: int, message: str) -> None:
        try:
            await self._services.sender.send_group_message(group_id, message)
        except httpx.HTTPError as exc:
            self._services.logger.log(
                {
                    "status": "send_error",
                    "group_id": group_id,
                    "error": str(exc),
                }
            )

    @staticmethod
    def _format_group_reply(
        target_user_ids: tuple[int, int],
        window_minutes: int,
        result: JudgmentResult,
    ) -> str:
        target_a, target_b = target_user_ids
        header = (
            "【争议判定】\n"
            f"对象：[CQ:at,qq={target_a}] vs [CQ:at,qq={target_b}]\n"
            f"时间窗：{window_minutes}m\n"
        )
        if result.status == "insufficient_evidence":
            return (
                header
                + f"结论：{result.summary}\n"
                + "说明：证据不足，未调用模型。\n"
                + f"{result.safety_note}"
            )
        if result.status == "model_error":
            return header + "结论：本次判定失败，请稍后再试。\n基于当前证据的自动分析，不构成正式仲裁"

        reasons = "；".join(result.reasons) if result.reasons else "无"
        review_lines = []
        if result.model_reviews:
            review_lines.append("分模型：")
            for review in result.model_reviews:
                review_lines.append(
                    f"- {review.model}：{review.score_a}/{review.score_b}，{review.comment}"
                )
        review_block = "\n".join(review_lines)
        winner_text = {
            "side_a": f"[CQ:at,qq={target_a}] 更占理",
            "side_b": f"[CQ:at,qq={target_b}] 更占理",
            "tie": "双方各有道理",
            "unclear": "当前无法明确判断",
        }[result.winner]
        return (
            header
            + f"结论：{winner_text}。{result.summary}\n"
            + f"过错比例：{target_a}={result.fault_ratio_a} / {target_b}={result.fault_ratio_b}\n"
            + f"理由：{reasons}\n"
            + (f"{review_block}\n" if review_block else "")
            + f"{result.safety_note}"
        )
