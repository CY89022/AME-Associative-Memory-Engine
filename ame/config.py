from functools import cached_property
from typing import Literal
from uuid import UUID

from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Identity(BaseModel):
    tenant_id: UUID
    subject_id: UUID
    source_app: str


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="AME_", env_file=".env", extra="ignore")
    database_url: str = "postgresql+psycopg://ame_app:ame-local-app@127.0.0.1:55432/ame"
    migration_url: str = "postgresql+psycopg://postgres:ame-local-admin@127.0.0.1:55432/ame"
    api_keys: dict[str, Identity] = Field(default_factory=dict)
    provider: str = "unconfigured"
    embedding_dimensions: int = Field(default=64, ge=1, le=2000)
    embedding_batch_size: int = Field(default=32, ge=1, le=32)
    llm_base_url: str = ""
    llm_api_key: str = ""
    llm_model: str = ""
    embed_base_url: str = ""
    embed_api_key: str = ""
    embed_model: str = ""
    embed_protocol: str = "openai"
    model_version: str = "v1"
    json_mode: bool = True
    send_temperature: bool = True
    request_timeout: float = 60
    llm_thinking: Literal["enabled", "disabled"] | None = None
    extraction_prompt: str = "extract-v5.txt"
    answer_prompt: str = "answer-v5.txt"
    verification_prompt: str = "verify-v4.txt"
    multi_cue_enabled: bool = True
    graph_enabled: bool = True
    hopfield_enabled: bool = True

    @cached_property
    def embedding_id(self) -> str:
        import hashlib

        protocol_tag = "" if self.embed_protocol == "openai" else self.embed_protocol + "|"
        value = f"{self.provider}|{protocol_tag}{self.embed_base_url}|{self.embed_model}|{self.model_version}|{self.embedding_dimensions}|canonical-v1"
        return hashlib.sha256(value.encode()).hexdigest()
