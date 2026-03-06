from __future__ import annotations

import asyncio
import logging
from typing import Any, Sequence

import numpy as np

from backend.config import Settings
from backend.models.schemas import EmbeddedChunk, RetrievedChunk, TextChunk

try:  # pragma: no cover - import path depends on environment
    from pymilvus import Collection, CollectionSchema, DataType, FieldSchema, connections, utility

    _MILVUS_AVAILABLE = True
except Exception:  # pragma: no cover
    Collection = Any  # type: ignore[assignment]
    CollectionSchema = Any  # type: ignore[assignment]
    DataType = Any  # type: ignore[assignment]
    FieldSchema = Any  # type: ignore[assignment]
    connections = None  # type: ignore[assignment]
    utility = None  # type: ignore[assignment]
    _MILVUS_AVAILABLE = False


class MilvusVectorStore:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)
        self._connection_alias = f"rag-{id(self)}"
        self._collection: Collection | None = None
        self._memory_mode = settings.vector_store_backend.lower().strip() == "memory"
        self._memory_rows: dict[str, EmbeddedChunk] = {}

    def connect(self) -> None:
        if self._memory_mode:
            self._logger.info("Vector store backend: memory")
            return

        if not _MILVUS_AVAILABLE:
            raise RuntimeError("pymilvus is not available. Install dependencies or use VECTOR_STORE_BACKEND=memory.")

        if self._settings.milvus_uri:
            connections.connect(
                alias=self._connection_alias,
                uri=self._settings.milvus_uri,
                db_name=self._settings.milvus_db_name,
            )
            self._logger.info("Connected to Milvus via URI: %s", self._settings.milvus_uri)
            return

        kwargs: dict[str, object] = {
            "alias": self._connection_alias,
            "host": self._settings.milvus_host,
            "port": self._settings.milvus_port,
            "db_name": self._settings.milvus_db_name,
        }
        if self._settings.milvus_user:
            kwargs["user"] = self._settings.milvus_user
        if self._settings.milvus_password:
            kwargs["password"] = self._settings.milvus_password

        connections.connect(**kwargs)
        self._logger.info(
            "Connected to Milvus at %s:%s",
            self._settings.milvus_host,
            self._settings.milvus_port,
        )

    def close(self) -> None:
        if self._memory_mode:
            return
        connections.disconnect(self._connection_alias)

    def ensure_collection(self) -> None:
        if self._memory_mode:
            return

        if not utility.has_collection(self._settings.milvus_collection, using=self._connection_alias):
            fields = [
                FieldSchema(
                    name="chunk_id",
                    dtype=DataType.VARCHAR,
                    max_length=128,
                    is_primary=True,
                    auto_id=False,
                ),
                FieldSchema(
                    name="embedding",
                    dtype=DataType.FLOAT_VECTOR,
                    dim=self._settings.vector_dim,
                ),
                FieldSchema(name="document", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="section", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="subsection", dtype=DataType.VARCHAR, max_length=512),
                FieldSchema(name="page_start", dtype=DataType.INT64),
                FieldSchema(name="page_end", dtype=DataType.INT64),
                FieldSchema(name="token_count", dtype=DataType.INT64),
                FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            ]
            schema = CollectionSchema(
                fields=fields,
                description="RAG chunks with late chunk embeddings",
                enable_dynamic_field=False,
            )
            collection = Collection(
                name=self._settings.milvus_collection,
                schema=schema,
                using=self._connection_alias,
                consistency_level="Bounded",
            )
            collection.create_index(
                field_name="embedding",
                index_params={
                    "index_type": self._settings.milvus_index_type,
                    "metric_type": self._settings.milvus_metric_type,
                    "params": {
                        "M": self._settings.milvus_hnsw_m,
                        "efConstruction": self._settings.milvus_hnsw_ef_construction,
                    },
                },
            )
            self._logger.info("Created Milvus collection %s", self._settings.milvus_collection)

        self._collection = Collection(
            name=self._settings.milvus_collection,
            using=self._connection_alias,
        )
        self._collection.load()

    def upsert_chunks(self, chunks: Sequence[EmbeddedChunk]) -> None:
        if not chunks:
            return

        if self._memory_mode:
            for chunk in chunks:
                self._memory_rows[chunk.chunk_id] = chunk
            return

        if self._collection is None:
            raise RuntimeError("Milvus collection is not initialized.")

        entities = [
            {
                "chunk_id": chunk.chunk_id,
                "embedding": chunk.embedding,
                "document": chunk.document,
                "section": chunk.section,
                "subsection": chunk.subsection,
                "page_start": chunk.page_start,
                "page_end": chunk.page_end,
                "token_count": chunk.token_count,
                "text": chunk.text,
            }
            for chunk in chunks
        ]
        self._collection.upsert(entities)
        self._collection.flush()

    async def upsert_chunks_async(self, chunks: Sequence[EmbeddedChunk]) -> None:
        await asyncio.to_thread(self.upsert_chunks, chunks)

    def search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        if self._memory_mode:
            return self._search_memory(query_vector, top_k)

        if self._collection is None:
            raise RuntimeError("Milvus collection is not initialized.")

        search_result = self._collection.search(
            data=[query_vector],
            anns_field="embedding",
            param={
                "metric_type": self._settings.milvus_metric_type,
                "params": {"ef": self._settings.milvus_search_ef},
            },
            limit=top_k,
            output_fields=[
                "chunk_id",
                "document",
                "section",
                "subsection",
                "page_start",
                "page_end",
                "token_count",
                "text",
            ],
        )
        hits = search_result[0] if search_result else []
        results: list[RetrievedChunk] = []
        for hit in hits:
            entity = hit.entity
            if entity is None:
                continue
            results.append(
                RetrievedChunk(
                    chunk_id=entity.get("chunk_id"),
                    document=entity.get("document"),
                    section=entity.get("section"),
                    subsection=entity.get("subsection"),
                    page_start=entity.get("page_start"),
                    page_end=entity.get("page_end"),
                    token_count=entity.get("token_count"),
                    text=entity.get("text"),
                    vector_score=float(hit.score),
                    fused_score=0.0,
                )
            )
        return results

    def _search_memory(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        if not self._memory_rows:
            return []
        query = np.asarray(query_vector, dtype=np.float32)
        query_norm = np.linalg.norm(query) + 1e-12

        scored: list[tuple[float, EmbeddedChunk]] = []
        for chunk in self._memory_rows.values():
            vector = np.asarray(chunk.embedding, dtype=np.float32)
            score = float(np.dot(query, vector) / (query_norm * (np.linalg.norm(vector) + 1e-12)))
            scored.append((score, chunk))

        scored.sort(key=lambda item: item[0], reverse=True)
        top = scored[:top_k]
        return [
            RetrievedChunk(
                chunk_id=chunk.chunk_id,
                document=chunk.document,
                section=chunk.section,
                subsection=chunk.subsection,
                page_start=chunk.page_start,
                page_end=chunk.page_end,
                token_count=chunk.token_count,
                text=chunk.text,
                vector_score=score,
                fused_score=0.0,
            )
            for score, chunk in top
        ]

    def fetch_all_chunks(self, batch_size: int = 2000) -> list[TextChunk]:
        if self._memory_mode:
            return [
                TextChunk(
                    chunk_id=chunk.chunk_id,
                    document=chunk.document,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    token_count=chunk.token_count,
                    text=chunk.text,
                )
                for chunk in self._memory_rows.values()
            ]

        if self._collection is None:
            raise RuntimeError("Milvus collection is not initialized.")

        all_rows: list[TextChunk] = []
        offset = 0
        while True:
            rows = self._collection.query(
                expr='chunk_id != ""',
                output_fields=[
                    "chunk_id",
                    "document",
                    "section",
                    "subsection",
                    "page_start",
                    "page_end",
                    "token_count",
                    "text",
                ],
                limit=batch_size,
                offset=offset,
            )
            if not rows:
                break
            for row in rows:
                all_rows.append(
                    TextChunk(
                        chunk_id=row["chunk_id"],
                        document=row["document"],
                        section=row["section"],
                        subsection=row["subsection"],
                        page_start=row["page_start"],
                        page_end=row["page_end"],
                        token_count=row["token_count"],
                        text=row["text"],
                    )
                )
            offset += len(rows)
        return all_rows
