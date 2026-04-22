from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from judge_agent.cache import MessageCache
from judge_agent.config import LLMRoutingConfig, ModelTarget, ProviderConfig, Settings
from judge_agent.json_logger import DailyJsonLogger
from judge_agent.models import JudgmentResult, ModelReview
from judge_agent.onebot import normalize_message_event
from judge_agent.service import AppServices, EventService

from .conftest import make_group_event


@dataclass
class FakeSender:
    messages: list[tuple[int, str]] = field(default_factory=list)

    async def send_group_message(self, group_id: int, message: str) -> None:
        self.messages.append((group_id, message))


class FakeJudger:
    def __init__(self, result: JudgmentResult) -> None:
        self._result = result
        self.calls = 0

    async def judge(self, evidence) -> tuple[JudgmentResult, float]:
        self.calls += 1
        return self._result, 12.34


def build_event_service(tmp_path: Path, judger: FakeJudger, sender: FakeSender | None = None) -> EventService:
    settings = Settings(
        allowed_operator_ids={9001},
        llm_config=LLMRoutingConfig(
            providers={
                "mock-provider-a": ProviderConfig(
                    name="mock-provider-a",
                    base_url="https://example-a.invalid/v1",
                    api_key="token-a",
                    models=["mock-a"],
                    timeout=30.0,
                ),
                "mock-provider-b": ProviderConfig(
                    name="mock-provider-b",
                    base_url="https://example-b.invalid/v1",
                    api_key="token-b",
                    models=["mock-b", "mock-agg"],
                    timeout=30.0,
                ),
            },
            default_aggregator=ModelTarget(provider="mock-provider-b", model="mock-agg"),
            review_models=[
                ModelTarget(provider="mock-provider-a", model="mock-a"),
                ModelTarget(provider="mock-provider-b", model="mock-b"),
            ],
        ),
        log_dir=str(tmp_path),
    )
    services = AppServices(
        settings=settings,
        cache=MessageCache(max_messages_per_group=1000, ttl_seconds=7200),
        sender=sender or FakeSender(),
        judger=judger,
        logger=DailyJsonLogger(str(tmp_path)),
    )
    return EventService(services)


def test_process_event_rejects_duplicate_messages(tmp_path: Path) -> None:
    result = JudgmentResult(
        status="ok",
        winner="side_a",
        fault_ratio_a=40,
        fault_ratio_b=60,
        confidence=0.7,
        summary="甲的论点更完整，但双方语气都不佳。",
        reasons=["甲回应了核心争议", "乙存在人身攻击"],
        evidence_message_ids=[1, 2, 3, 4, 5, 6],
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
    )
    service = build_event_service(tmp_path, FakeJudger(result))
    event = make_group_event(message_id=1, user_id=1001, text="普通消息")

    first = asyncio.run(service.process_event(event))
    second = asyncio.run(service.process_event(event))

    assert first["status"] == "accepted"
    assert second == {"status": "ignored", "reason": "duplicate_message"}


def test_process_event_sends_insufficient_evidence_reply_without_model_call(tmp_path: Path) -> None:
    result = JudgmentResult(
        status="ok",
        winner="side_a",
        fault_ratio_a=40,
        fault_ratio_b=60,
        confidence=0.7,
        summary="unused",
        reasons=["unused"],
        evidence_message_ids=[1],
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
    )
    sender = FakeSender()
    judger = FakeJudger(result)
    service = build_event_service(tmp_path, judger, sender=sender)
    base_time = normalize_message_event(make_group_event(message_id=1, user_id=1)).timestamp

    seed_events = [
        make_group_event(message_id=10, user_id=1001, text="一句话", seconds_offset=-200, base_time=base_time),
        make_group_event(message_id=11, user_id=1002, text="另一句话", seconds_offset=-190, base_time=base_time),
    ]
    for event in seed_events:
        asyncio.run(service.process_event(event))

    command_event = make_group_event(
        message_id=99,
        user_id=9001,
        text="判定",
        mentions=[1001, 1002],
        sender_role="member",
        base_time=base_time,
    )

    response = asyncio.run(service.process_event(command_event))

    assert response["status"] == "completed"
    assert response["result_status"] == "insufficient_evidence"
    assert judger.calls == 0
    assert len(sender.messages) == 1
    assert "证据不足" in sender.messages[0][1]


def test_process_event_runs_judger_for_authorized_command(tmp_path: Path) -> None:
    result = JudgmentResult(
        status="ok",
        winner="side_b",
        fault_ratio_a=30,
        fault_ratio_b=70,
        confidence=0.8,
        summary="乙的论点更站得住脚，但双方都有过错。",
        reasons=["乙回应了关键指控", "甲多次打断且先升级语气"],
        evidence_message_ids=[10, 11, 12, 13, 14, 15],
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
        model_reviews=[
            ModelReview(
                model="mock-a",
                winner="side_b",
                score_a=35,
                score_b=65,
                comment="认为乙回应更完整，但双方语气都有问题",
            ),
            ModelReview(
                model="mock-b",
                winner="side_b",
                score_a=25,
                score_b=75,
                comment="认为甲更先升级冲突",
            ),
        ],
    )
    sender = FakeSender()
    judger = FakeJudger(result)
    service = build_event_service(tmp_path, judger, sender=sender)
    base_time = normalize_message_event(make_group_event(message_id=1, user_id=1)).timestamp

    seed_events = [
        make_group_event(message_id=10, user_id=1001, text="你先听我说", seconds_offset=-300, base_time=base_time),
        make_group_event(message_id=11, user_id=1002, text="我已经听过了", seconds_offset=-290, base_time=base_time),
        make_group_event(message_id=12, user_id=1001, text="你还是没回应重点", seconds_offset=-280, base_time=base_time),
        make_group_event(message_id=13, user_id=1002, text="我回应了，是你忽略了", seconds_offset=-270, base_time=base_time),
        make_group_event(message_id=14, user_id=1001, text="那你解释这个问题", seconds_offset=-260, base_time=base_time),
        make_group_event(message_id=15, user_id=1002, text="这就是我的解释", seconds_offset=-250, base_time=base_time),
    ]
    for event in seed_events:
        asyncio.run(service.process_event(event))

    command_event = make_group_event(
        message_id=99,
        user_id=9001,
        text="判定 10m",
        mentions=[1001, 1002],
        sender_role="member",
        base_time=base_time,
    )

    response = asyncio.run(service.process_event(command_event))

    assert response["status"] == "completed"
    assert response["result_status"] == "ok"
    assert judger.calls == 1
    assert len(sender.messages) == 1
    assert "乙的论点更站得住脚" in sender.messages[0][1]
    assert "分模型：" in sender.messages[0][1]
    assert "mock-a：35/65" in sender.messages[0][1]


def test_process_event_rejects_non_admin_non_whitelist_operator(tmp_path: Path) -> None:
    result = JudgmentResult(
        status="ok",
        winner="side_a",
        fault_ratio_a=40,
        fault_ratio_b=60,
        confidence=0.7,
        summary="unused",
        reasons=["unused"],
        evidence_message_ids=[1],
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
    )
    sender = FakeSender()
    judger = FakeJudger(result)
    service = build_event_service(tmp_path, judger, sender=sender)
    command_event = make_group_event(
        message_id=100,
        user_id=9002,
        text="判定",
        mentions=[1001, 1002],
        sender_role="member",
    )

    response = asyncio.run(service.process_event(command_event))

    assert response == {"status": "rejected", "reason": "operator_not_allowed"}
    assert judger.calls == 0
    assert "仅管理员或白名单成员" in sender.messages[0][1]
