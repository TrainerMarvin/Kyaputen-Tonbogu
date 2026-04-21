from __future__ import annotations

from judge_agent.command_parser import is_operator_allowed, parse_judge_command
from judge_agent.onebot import normalize_message_event

from .conftest import make_group_event


def test_parse_judge_command_with_default_window() -> None:
    event = make_group_event(message_id=1, user_id=42, text="判定", mentions=[1001, 1002], sender_role="admin")
    message = normalize_message_event(event)

    command = parse_judge_command(message, default_window_minutes=15, max_window_minutes=60)

    assert command is not None
    assert command.target_user_ids == (1001, 1002)
    assert command.window_minutes == 15


def test_parse_judge_command_with_custom_window_and_cap() -> None:
    event = make_group_event(message_id=1, user_id=42, text="判定 120m", mentions=[1001, 1002], sender_role="admin")
    message = normalize_message_event(event)

    command = parse_judge_command(message, default_window_minutes=15, max_window_minutes=60)

    assert command is not None
    assert command.window_minutes == 60


def test_parse_judge_command_rejects_invalid_suffix_or_mentions() -> None:
    event = make_group_event(message_id=1, user_id=42, text="判定 马上", mentions=[1001, 1002], sender_role="admin")
    message = normalize_message_event(event)
    assert parse_judge_command(message, default_window_minutes=15, max_window_minutes=60) is None

    extra_mentions_event = make_group_event(
        message_id=2,
        user_id=42,
        text="判定 10m",
        mentions=[1001, 1002, 1003],
        sender_role="admin",
    )
    extra_mentions_message = normalize_message_event(extra_mentions_event)
    assert parse_judge_command(extra_mentions_message, default_window_minutes=15, max_window_minutes=60) is None


def test_operator_allowed_for_admin_or_whitelist() -> None:
    admin_message = normalize_message_event(
        make_group_event(message_id=1, user_id=42, text="普通消息", sender_role="admin")
    )
    member_message = normalize_message_event(
        make_group_event(message_id=2, user_id=43, text="普通消息", sender_role="member")
    )

    assert is_operator_allowed(admin_message, allowed_operator_ids=set())
    assert is_operator_allowed(member_message, allowed_operator_ids={43})
    assert not is_operator_allowed(member_message, allowed_operator_ids={99})
