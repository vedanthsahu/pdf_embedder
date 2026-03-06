from __future__ import annotations

from datetime import datetime
from typing import Literal
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field


class SectionBlock(BaseModel):
    model_config = ConfigDict(extra="forbid")

    document: str
    section: str
    subsection: str
    page_start: int
    page_end: int
    text: str


class TextChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str = Field(default_factory=lambda: str(uuid4()))
    document: str
    section: str
    subsection: str
    page_start: int
    page_end: int
    text: str
    token_count: int


class EmbeddedChunk(TextChunk):
    embedding: list[float]


class RetrievedChunk(TextChunk):
    vector_score: float | None = None
    keyword_score: float | None = None
    fused_score: float = 0.0
    rerank_score: float | None = None


IngestionStage = Literal[
    "queued",
    "parsing",
    "chunking",
    "embedding",
    "indexing",
    "completed",
    "failed",
]


class IngestionStatus(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    document: str
    stage: IngestionStage
    message: str
    started_at: datetime
    updated_at: datetime
    finished_at: datetime | None = None
    total_sections: int = 0
    total_chunks: int = 0
    processed_chunks: int = 0
    is_done: bool = False
    error: str | None = None


class IngestResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    job_id: str
    document: str
    message: str


class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(min_length=3)


class SourceChunk(BaseModel):
    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    document: str
    section: str
    subsection: str
    page_start: int
    page_end: int
    text: str
    score: float | None = None


class QueryResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    answer: str
    sources: list[SourceChunk]
    latency_ms: float
