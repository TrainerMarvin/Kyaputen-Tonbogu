from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


JudgmentStatus = Literal["ok", "insufficient_evidence", "not_applicable", "model_error"]
Winner = Literal["side_a", "side_b", "tie", "unclear"]


@dataclass(slots=True)
class NormalizedMessage:
    group_id: int
    message_id: int
    user_id: int
    display_name: str
    timestamp: datetime
    plain_text: str
    mentions: list[int]
    reply_to_message_id: int | None
    sender_role: str
    raw_event: dict[str, Any] = field(repr=False)


@dataclass(slots=True)
class JudgeCommand:
    operator_user_id: int
    group_id: int
    target_user_ids: tuple[int, int]
    window_minutes: int
    command_message_id: int
    command_timestamp: datetime


@dataclass(slots=True)
class EvidenceBundle:
    side_a_user_id: int
    side_b_user_id: int
    time_window_minutes: int
    main_messages: list[NormalizedMessage]
    auxiliary_messages: list[NormalizedMessage]

    @property
    def evidence_message_ids(self) -> list[int]:
        return [message.message_id for message in [*self.main_messages, *self.auxiliary_messages]]


class ModelReview(BaseModel):
    model: str = Field(min_length=1, max_length=100)
    winner: Winner
    score_a: int = Field(ge=0, le=100)
    score_b: int = Field(ge=0, le=100)
    comment: str = Field(min_length=1, max_length=80)

    @model_validator(mode="after")
    def validate_score_sum(self) -> "ModelReview":
        if self.score_a + self.score_b != 100:
            raise ValueError("model review scores must sum to 100")
        return self


class JudgmentResult(BaseModel):
    status: JudgmentStatus
    winner: Winner
    fault_ratio_a: int = Field(ge=0, le=100)
    fault_ratio_b: int = Field(ge=0, le=100)
    confidence: float = Field(ge=0.0, le=1.0)
    summary: str = Field(min_length=1, max_length=200)
    reasons: list[str] = Field(min_length=0, max_length=3)
    evidence_message_ids: list[int]
    safety_note: str = Field(min_length=1, max_length=60)
    model_reviews: list[ModelReview] = Field(default_factory=list, max_length=8)

    @model_validator(mode="after")
    def validate_fault_ratio_sum(self) -> "JudgmentResult":
        if self.fault_ratio_a + self.fault_ratio_b != 100:
            raise ValueError("fault ratios must sum to 100")
        return self


class JudgmentResponseEnvelope(BaseModel):
    request_id: str
    result: JudgmentResult
