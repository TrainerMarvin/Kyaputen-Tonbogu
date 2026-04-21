from __future__ import annotations

from judge_agent.onebot import is_group_message_event, normalize_message_event, parse_message_content

from .conftest import make_group_event


def test_parse_message_content_from_segments() -> None:
    plain_text, mentions, reply_id = parse_message_content(
        [
            {"type": "reply", "data": {"id": "55"}},
            {"type": "text", "data": {"text": "判定 10m"}},
            {"type": "at", "data": {"qq": "1001"}},
            {"type": "at", "data": {"qq": "1002"}},
        ]
    )

    assert plain_text == "判定 10m"
    assert mentions == [1001, 1002]
    assert reply_id == 55


def test_parse_message_content_from_cq_string() -> None:
    plain_text, mentions, reply_id = parse_message_content(
        "[CQ:reply,id=77]判定 15m[CQ:at,qq=1001][CQ:at,qq=1002]"
    )

    assert plain_text == "判定 15m"
    assert mentions == [1001, 1002]
    assert reply_id == 77


def test_normalize_message_event_extracts_group_fields() -> None:
    message = normalize_message_event(
        make_group_event(message_id=1, user_id=42, text="你好", mentions=[1001], sender_role="owner")
    )

    assert message.group_id == 10001
    assert message.message_id == 1
    assert message.user_id == 42
    assert message.plain_text == "你好"
    assert message.mentions == [1001]
    assert message.sender_role == "owner"


def test_is_group_message_event_rejects_non_group_message() -> None:
    group_event = make_group_event(message_id=1, user_id=42, text="你好")
    private_event = dict(group_event)
    private_event["message_type"] = "private"

    assert is_group_message_event(group_event)
    assert not is_group_message_event(private_event)
