from datetime import datetime
from typing import Literal
from uuid import UUID
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class Model(BaseModel):
    model_config = ConfigDict(extra="forbid")


class MessageRequest(Model):
    external_message_id: str = Field(min_length=1, max_length=200)
    conversation_id: str = Field(min_length=1, max_length=200)
    role: Literal["user", "assistant", "tool"]
    text: str
    sent_at: datetime
    project_id: str | None = Field(default=None, max_length=200)

    @field_validator("sent_at")
    @classmethod
    def timezone(cls, v):
        return v if v.tzinfo else v.replace(tzinfo=ZoneInfo("Asia/Shanghai"))


class RecallRequest(Model):
    query: str = Field(min_length=1, max_length=2000)
    limit: int = Field(default=20, ge=1, le=100)
    project_id: str | None = None
    source_app: str | None = None
    conversation_id: str | None = None
    as_of: datetime | None = None
    mode: Literal[
        "hybrid", "lexical_only", "dense_only", "hybrid_no_context", "associative", "associative_hopfield"
    ] = "hybrid"
    cue_mode: Literal["local", "llm"] = "local"
    explain: bool = False

    @field_validator("as_of")
    @classmethod
    def timezone(cls, v):
        return MessageRequest.timezone(v) if v else v


class CorrectionRequest(Model):
    target_id: UUID
    text: str = Field(min_length=1, max_length=12000)
    kind: Literal["STATE_CHANGE", "RETRACTION"]
    effective_at: datetime
    expected_version: int = Field(ge=1)
    idempotency_key: str = Field(min_length=1, max_length=200)

    @field_validator("effective_at")
    @classmethod
    def timezone(cls, v):
        return MessageRequest.timezone(v)


class Mention(Model):
    name: str = Field(min_length=1, max_length=200)
    kind: Literal["PERSON", "ORG", "TASK", "PROJECT", "PLACE", "CONCEPT"] = "CONCEPT"
    external_id: str | None = None
    antecedent: str | None = None


class Span(Model):
    source_id: UUID
    start: int = Field(ge=0)
    end: int = Field(ge=0)
    quote: str = Field(min_length=1)
    role: Literal["SUPPORT", "CONTEXT"] = "SUPPORT"


class EntityMention(Model):
    entity: Mention
    source_id: UUID
    start: int = Field(ge=0)
    end: int = Field(ge=1)
    quote: str = Field(min_length=1)
    role: Literal["SUBJECT", "OBJECT", "SPEAKER", "PLACE", "RELATED"] = "RELATED"


class FactCandidate(Model):
    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "oneOf": [
                {
                    "required": ["object_entity"],
                    "properties": {"object_entity": {"type": "object"}, "object_literal": {"type": "null"}},
                },
                {
                    "required": ["object_literal"],
                    "properties": {"object_literal": {"type": "string"}, "object_entity": {"type": "null"}},
                },
            ]
        },
    )
    subject: Mention
    predicate: str = Field(min_length=1, max_length=100)
    object_literal: str | None = None
    object_entity: Mention | None = None
    polarity: Literal["POSITIVE", "NEGATIVE"] = "POSITIVE"
    modality: Literal["ASSERTED", "PLANNED", "REPORTED", "HYPOTHETICAL"] = "ASSERTED"
    speaker: Mention = Field(default_factory=lambda: Mention(name="我", kind="PERSON"))
    fact_kind: Literal["EVENT", "STATE"] = "EVENT"
    event_key: str = "main"
    time_expression: str | None = None
    source_spans: list[Span] = Field(min_length=1)
    correction_hint: Literal["STATE_CHANGE", "RETRACTION"] | None = None
    entity_mentions: list[EntityMention] = Field(default_factory=list, max_length=32)

    @model_validator(mode="before")
    @classmethod
    def reported_speaker_required(cls, data):
        if isinstance(data, dict) and data.get("modality") == "REPORTED" and not data.get("speaker"):
            raise ValueError("reported speaker required")
        return data

    @model_validator(mode="after")
    def exactly_one_object(self):
        if (self.object_literal is None) == (self.object_entity is None):
            raise ValueError("exactly one object required")
        return self


class ExtractionResult(Model):
    decision: Literal["KEEP", "SKIP"]
    reason_code: str
    facts: list[FactCandidate] = Field(default_factory=list, max_length=64)

    @model_validator(mode="after")
    def consistent(self):
        if (self.decision == "KEEP") != bool(self.facts):
            raise ValueError("KEEP requires facts; SKIP must have no facts")
        return self


class ServiceError(Exception):
    def __init__(self, code: str, status: int = 400):
        self.code, self.status = code, status
        super().__init__(code)


class ProviderError(Exception):
    def __init__(self, code: str, transient=False, retry_after=None, diagnostics=None):
        self.code, self.transient, self.retry_after = code, transient, retry_after
        self.diagnostics = diagnostics or []
        super().__init__(code)
