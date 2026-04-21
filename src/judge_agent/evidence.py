from __future__ import annotations

import re
from datetime import timedelta

from .cache import MessageCache
from .models import EvidenceBundle, JudgeCommand, JudgmentResult, NormalizedMessage


SUBSTANTIAL_TEXT_PATTERN = re.compile(r"[\w\u4e00-\u9fff]+", re.UNICODE)


def is_substantial_text(text: str) -> bool:
    return bool(SUBSTANTIAL_TEXT_PATTERN.search(text))


def select_evidence(cache: MessageCache, command: JudgeCommand) -> EvidenceBundle | None:
    messages = cache.get_group_messages(command.group_id, command.command_timestamp)
    window_start = command.command_timestamp - timedelta(minutes=command.window_minutes)
    target_user_ids = set(command.target_user_ids)

    in_window = [
        message
        for message in messages
        if window_start <= message.timestamp <= command.command_timestamp
        and message.message_id != command.command_message_id
    ]

    main_messages = [
        message
        for message in in_window
        if message.user_id in target_user_ids and is_substantial_text(message.plain_text)
    ]

    counts_by_user = {user_id: 0 for user_id in target_user_ids}
    for message in main_messages:
        counts_by_user[message.user_id] += 1

    if any(count < 2 for count in counts_by_user.values()) or len(main_messages) < 6:
        return None

    mentioned_third_parties: list[int] = []
    for message in main_messages:
        for mentioned_user_id in message.mentions:
            if mentioned_user_id not in target_user_ids and mentioned_user_id not in mentioned_third_parties:
                mentioned_third_parties.append(mentioned_user_id)
        if message.reply_to_message_id is None:
            continue
        replied_message = cache.get_by_message_id(message.reply_to_message_id, command.command_timestamp)
        if replied_message and replied_message.user_id not in target_user_ids:
            if replied_message.user_id not in mentioned_third_parties:
                mentioned_third_parties.append(replied_message.user_id)

    auxiliary_messages: list[NormalizedMessage] = []
    if mentioned_third_parties:
        for message in in_window:
            if len(auxiliary_messages) >= 5:
                break
            if message.user_id not in mentioned_third_parties:
                continue
            if not is_substantial_text(message.plain_text):
                continue
            if any(target_id in message.mentions for target_id in target_user_ids):
                auxiliary_messages.append(message)
                continue
            if message.reply_to_message_id is None:
                continue
            replied_message = cache.get_by_message_id(message.reply_to_message_id, command.command_timestamp)
            if replied_message and replied_message.user_id in target_user_ids:
                auxiliary_messages.append(message)

    return EvidenceBundle(
        side_a_user_id=command.target_user_ids[0],
        side_b_user_id=command.target_user_ids[1],
        time_window_minutes=command.window_minutes,
        main_messages=main_messages,
        auxiliary_messages=auxiliary_messages[:5],
    )


def insufficient_evidence_result(command: JudgeCommand) -> JudgmentResult:
    return JudgmentResult(
        status="insufficient_evidence",
        winner="unclear",
        fault_ratio_a=50,
        fault_ratio_b=50,
        confidence=0.0,
        summary=(
            f"时间窗 {command.window_minutes} 分钟内证据不足，无法完成有效判定。"
        ),
        reasons=[
            "两位参与者都需要有足够的有效文本发言",
            "当前证据未达到双方至少 2 条、总计至少 6 条的门槛",
        ],
        evidence_message_ids=[],
        safety_note="基于当前证据的自动分析，不构成正式仲裁",
    )
