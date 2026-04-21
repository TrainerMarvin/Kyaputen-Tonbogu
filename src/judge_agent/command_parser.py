from __future__ import annotations

import re

from .models import JudgeCommand, NormalizedMessage


WINDOW_PATTERN = re.compile(r"(\d+)\s*m\s*$", re.IGNORECASE)


def parse_judge_command(
    message: NormalizedMessage,
    default_window_minutes: int,
    max_window_minutes: int,
) -> JudgeCommand | None:
    text = message.plain_text.strip()
    if not text.startswith("判定"):
        return None

    if len(message.mentions) != 2:
        return None

    mentions = message.mentions
    suffix = text[len("判定") :].strip()
    window_minutes = default_window_minutes
    if suffix:
        match = WINDOW_PATTERN.fullmatch(suffix)
        if not match:
            return None
        window_minutes = min(int(match.group(1)), max_window_minutes)

    return JudgeCommand(
        operator_user_id=message.user_id,
        group_id=message.group_id,
        target_user_ids=(mentions[0], mentions[1]),
        window_minutes=window_minutes,
        command_message_id=message.message_id,
        command_timestamp=message.timestamp,
    )


def is_operator_allowed(message: NormalizedMessage, allowed_operator_ids: set[int]) -> bool:
    if message.user_id in allowed_operator_ids:
        return True
    return message.sender_role in {"owner", "admin"}
