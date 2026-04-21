from __future__ import annotations

from judge_agent.cache import MessageCache
from judge_agent.evidence import insufficient_evidence_result, select_evidence
from judge_agent.models import JudgeCommand
from judge_agent.onebot import normalize_message_event

from .conftest import make_group_event


def test_select_evidence_filters_by_targets_and_time_window() -> None:
    cache = MessageCache(max_messages_per_group=1000, ttl_seconds=7200)
    base_time_event = make_group_event(message_id=1, user_id=1001)
    base_time = normalize_message_event(base_time_event).timestamp

    events = [
        make_group_event(message_id=10, user_id=1001, text="先说观点 A", seconds_offset=-300, base_time=base_time),
        make_group_event(message_id=11, user_id=1002, text="我不同意", seconds_offset=-290, base_time=base_time),
        make_group_event(message_id=12, user_id=1001, text="你的理由不成立", seconds_offset=-280, base_time=base_time),
        make_group_event(message_id=13, user_id=1002, text="你曲解了我的意思", seconds_offset=-270, base_time=base_time),
        make_group_event(message_id=14, user_id=1001, text="请别转移话题", seconds_offset=-260, base_time=base_time),
        make_group_event(message_id=15, user_id=1002, text="我是在回应你的指控", seconds_offset=-250, base_time=base_time),
        make_group_event(message_id=16, user_id=3001, text="围观群众", seconds_offset=-240, base_time=base_time),
    ]
    for event in events:
        cache.add(normalize_message_event(event))

    command = JudgeCommand(
        operator_user_id=9999,
        group_id=10001,
        target_user_ids=(1001, 1002),
        window_minutes=10,
        command_message_id=99,
        command_timestamp=base_time,
    )

    evidence = select_evidence(cache, command)

    assert evidence is not None
    assert [message.message_id for message in evidence.main_messages] == [10, 11, 12, 13, 14, 15]
    assert evidence.auxiliary_messages == []


def test_select_evidence_adds_auxiliary_messages_from_third_party_mentions() -> None:
    cache = MessageCache(max_messages_per_group=1000, ttl_seconds=7200)
    base_time_event = make_group_event(message_id=1, user_id=1001)
    base_time = normalize_message_event(base_time_event).timestamp

    events = [
        make_group_event(message_id=20, user_id=1001, text="他先挑事", mentions=[3001], seconds_offset=-300, base_time=base_time),
        make_group_event(message_id=21, user_id=1002, text="你别乱说", seconds_offset=-290, base_time=base_time),
        make_group_event(message_id=22, user_id=1001, text="你刚才也骂人了", seconds_offset=-280, base_time=base_time),
        make_group_event(message_id=23, user_id=1002, text="我是在解释", seconds_offset=-270, base_time=base_time),
        make_group_event(message_id=24, user_id=1001, text="你一直在激化矛盾", seconds_offset=-260, base_time=base_time),
        make_group_event(message_id=25, user_id=1002, text="你在断章取义", seconds_offset=-250, base_time=base_time),
        make_group_event(message_id=26, user_id=3001, text="我看到的是你先阴阳怪气", mentions=[1001], seconds_offset=-240, base_time=base_time),
        make_group_event(message_id=27, user_id=3001, text="后来他也回嘴了", mentions=[1002], seconds_offset=-230, base_time=base_time),
    ]
    for event in events:
        cache.add(normalize_message_event(event))

    command = JudgeCommand(
        operator_user_id=9999,
        group_id=10001,
        target_user_ids=(1001, 1002),
        window_minutes=10,
        command_message_id=199,
        command_timestamp=base_time,
    )

    evidence = select_evidence(cache, command)

    assert evidence is not None
    assert [message.message_id for message in evidence.auxiliary_messages] == [26, 27]


def test_insufficient_evidence_result_uses_fixed_copy() -> None:
    command = JudgeCommand(
        operator_user_id=9999,
        group_id=10001,
        target_user_ids=(1001, 1002),
        window_minutes=15,
        command_message_id=88,
        command_timestamp=normalize_message_event(make_group_event(message_id=1, user_id=1)).timestamp,
    )

    result = insufficient_evidence_result(command)

    assert result.status == "insufficient_evidence"
    assert result.fault_ratio_a == 50
    assert "证据不足" in result.summary
