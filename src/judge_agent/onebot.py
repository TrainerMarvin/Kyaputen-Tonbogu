from __future__ import annotations

import re
from datetime import datetime, timezone
from typing import Any

from .models import NormalizedMessage


CQ_AT_PATTERN = re.compile(r"\[CQ:at,qq=(\d+)\]")
CQ_REPLY_PATTERN = re.compile(r"\[CQ:reply,id=(-?\d+)\]")


def is_group_message_event(event: dict[str, Any]) -> bool:
    return event.get("post_type") == "message" and event.get("message_type") == "group"


def normalize_message_event(event: dict[str, Any]) -> NormalizedMessage:
    sender = event.get("sender") or {}
    group_id = int(event["group_id"])
    message_id = int(event["message_id"])
    user_id = int(event["user_id"])
    timestamp = datetime.fromtimestamp(int(event["time"]), tz=timezone.utc)
    message = event.get("message", "")
    plain_text, mentions, reply_to_message_id = parse_message_content(message)
    display_name = str(sender.get("card") or sender.get("nickname") or user_id)
    sender_role = str(sender.get("role") or "member")
    return NormalizedMessage(
        group_id=group_id,
        message_id=message_id,
        user_id=user_id,
        display_name=display_name,
        timestamp=timestamp,
        plain_text=plain_text.strip(),
        mentions=mentions,
        reply_to_message_id=reply_to_message_id,
        sender_role=sender_role,
        raw_event=event,
    )


def parse_message_content(message: Any) -> tuple[str, list[int], int | None]:
    if isinstance(message, str):
        mentions = [int(match.group(1)) for match in CQ_AT_PATTERN.finditer(message)]
        reply_match = CQ_REPLY_PATTERN.search(message)
        reply_to_message_id = int(reply_match.group(1)) if reply_match else None
        plain_text = CQ_REPLY_PATTERN.sub("", CQ_AT_PATTERN.sub("", message))
        return plain_text, mentions, reply_to_message_id

    plain_parts: list[str] = []
    mentions: list[int] = []
    reply_to_message_id: int | None = None

    if not isinstance(message, list):
        return "", mentions, reply_to_message_id

    for segment in message:
        if not isinstance(segment, dict):
            continue
        segment_type = segment.get("type")
        data = segment.get("data") or {}
        if segment_type == "text":
            plain_parts.append(str(data.get("text", "")))
            continue
        if segment_type == "at":
            qq = data.get("qq")
            if qq is not None:
                mentions.append(int(qq))
            continue
        if segment_type == "reply":
            message_id = data.get("id")
            if message_id is not None:
                reply_to_message_id = int(message_id)
            continue

    return "".join(plain_parts), mentions, reply_to_message_id
