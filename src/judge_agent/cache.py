from __future__ import annotations

from collections import defaultdict, deque
from datetime import datetime, timedelta

from .models import NormalizedMessage


class MessageCache:
    def __init__(self, max_messages_per_group: int, ttl_seconds: int) -> None:
        self._max_messages_per_group = max_messages_per_group
        self._ttl = timedelta(seconds=ttl_seconds)
        self._messages: dict[int, deque[NormalizedMessage]] = defaultdict(
            lambda: deque(maxlen=max_messages_per_group)
        )
        self._message_lookup: dict[int, NormalizedMessage] = {}
        self._seen_message_ids: dict[int, datetime] = {}

    def add(self, message: NormalizedMessage) -> bool:
        self._purge_expired(reference_time=message.timestamp)
        if message.message_id in self._seen_message_ids:
            return False
        bucket = self._messages[message.group_id]
        if len(bucket) == bucket.maxlen and bucket:
            dropped = bucket[0]
            self._message_lookup.pop(dropped.message_id, None)
        bucket.append(message)
        self._message_lookup[message.message_id] = message
        self._seen_message_ids[message.message_id] = message.timestamp
        return True

    def get_group_messages(self, group_id: int, now: datetime) -> list[NormalizedMessage]:
        self._purge_expired(reference_time=now)
        return list(self._messages.get(group_id, ()))

    def get_by_message_id(self, message_id: int, now: datetime) -> NormalizedMessage | None:
        self._purge_expired(reference_time=now)
        return self._message_lookup.get(message_id)

    def _purge_expired(self, reference_time: datetime) -> None:
        expires_before = reference_time - self._ttl
        expired_ids = [
            message_id
            for message_id, seen_at in self._seen_message_ids.items()
            if seen_at < expires_before
        ]
        for message_id in expired_ids:
            self._seen_message_ids.pop(message_id, None)
            self._message_lookup.pop(message_id, None)

        for group_id, bucket in list(self._messages.items()):
            while bucket and bucket[0].timestamp < expires_before:
                expired = bucket.popleft()
                self._message_lookup.pop(expired.message_id, None)
            if not bucket:
                self._messages.pop(group_id, None)
