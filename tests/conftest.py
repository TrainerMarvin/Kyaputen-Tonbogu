from __future__ import annotations

from datetime import datetime, timedelta, timezone


def make_group_event(
    *,
    message_id: int,
    user_id: int,
    group_id: int = 10001,
    text: str = "",
    mentions: list[int] | None = None,
    sender_role: str = "member",
    seconds_offset: int = 0,
    base_time: datetime | None = None,
    reply_to_message_id: int | None = None,
) -> dict:
    now = base_time or datetime(2026, 4, 21, 12, 0, tzinfo=timezone.utc)
    timestamp = int((now + timedelta(seconds=seconds_offset)).timestamp())
    message_segments: list[dict] = []
    if reply_to_message_id is not None:
        message_segments.append({"type": "reply", "data": {"id": str(reply_to_message_id)}})
    if text:
        message_segments.append({"type": "text", "data": {"text": text}})
    for mention in mentions or []:
        message_segments.append({"type": "at", "data": {"qq": str(mention)}})
    return {
        "time": timestamp,
        "self_id": 999999,
        "post_type": "message",
        "message_type": "group",
        "sub_type": "normal",
        "message_id": message_id,
        "group_id": group_id,
        "user_id": user_id,
        "sender": {
            "user_id": user_id,
            "nickname": f"user-{user_id}",
            "card": "",
            "role": sender_role,
        },
        "message": message_segments,
        "raw_message": text,
        "font": 0,
    }
