from __future__ import annotations

import logging
import os
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "rag-system"
    log_level: str = "INFO"
    host: str = "0.0.0.0"
    port: int = 8000
    max_upload_size_mb: int = 10240

    storage_dir: Path = Path("./storage")
    parser_workers: int = Field(default_factory=lambda: max(2, (os.cpu_count() or 4) // 2))
    ingestion_workers: int = Field(default_factory=lambda: max(2, (os.cpu_count() or 4) // 2))
    embedding_batch_size: int = 16
    upsert_batch_size: int = 16

    semantic_similarity_threshold: float = 0.35
    chunk_min_tokens: int = 800
    chunk_max_tokens: int = 1200
    late_window_tokens: int = 6000

    embedding_model_name: str = "jinaai/jina-embeddings-v2-base-en"
    reranker_model_name: str = "BAAI/bge-reranker-large"
    embedding_device: str | None = None

    milvus_host: str = "milvus"
    milvus_port: int = 19530
    milvus_uri: str | None = None
    milvus_user: str = ""
    milvus_password: str = ""
    milvus_db_name: str = "default"
    milvus_collection: str = "rag_chunks"
    vector_store_backend: str = "milvus"  # milvus | memory
    vector_dim: int = 768
    milvus_index_type: str = "HNSW"
    milvus_metric_type: str = "COSINE"
    milvus_hnsw_m: int = 32
    milvus_hnsw_ef_construction: int = 200
    milvus_search_ef: int = 128

    vector_top_k: int = 50
    bm25_top_k: int = 50
    rerank_top_k: int = 5

    llm_provider: str = "ollama"
    openai_api_key: str | None = None
    openai_model: str = "gpt-4.1-mini"
    gemini_api_key: str | None = None
    gemini_model: str = "gemini-2.0-flash"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "llama3:8b"

    mongo_uri: str | None = None
    mongo_db_name: str = "rag_system"
    mongo_connect_timeout_ms: int = 10000

    frontend_backend_url: str = "http://backend:8000"

    @property
    def uploads_dir(self) -> Path:
        return self.storage_dir / "uploads"

    def create_runtime_dirs(self) -> None:
        self.storage_dir.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)


def configure_logging(level: str) -> None:
    logging.basicConfig(
        level=getattr(logging, level.upper(), logging.INFO),
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
