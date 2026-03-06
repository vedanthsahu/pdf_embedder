from __future__ import annotations

import logging
from datetime import UTC, datetime

from motor.motor_asyncio import AsyncIOMotorClient, AsyncIOMotorCollection, AsyncIOMotorDatabase

from backend.config import Settings
from backend.models.schemas import IngestionStatus, SourceChunk


class MongoRepository:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)
        self._client: AsyncIOMotorClient | None = None
        self._db: AsyncIOMotorDatabase | None = None

    @property
    def enabled(self) -> bool:
        return bool((self._settings.mongo_uri or "").strip())

    async def connect(self) -> bool:
        if not self.enabled:
            self._logger.info("Mongo integration disabled (MONGO_URI not set).")
            return False

        self._client = AsyncIOMotorClient(
            self._settings.mongo_uri,
            serverSelectionTimeoutMS=self._settings.mongo_connect_timeout_ms,
        )
        await self._client.admin.command("ping")
        self._db = self._client[self._settings.mongo_db_name]
        await self._ensure_indexes()
        self._logger.info("Connected to MongoDB database: %s", self._settings.mongo_db_name)
        return True

    async def close(self) -> None:
        if self._client is not None:
            self._client.close()
            self._client = None
            self._db = None

    async def save_ingestion_status(self, status: IngestionStatus) -> None:
        collection = self._ingestion_collection()
        payload = status.model_dump(mode="python")
        await collection.update_one(
            {"job_id": status.job_id},
            {"$set": payload},
            upsert=True,
        )

    async def get_ingestion_status(self, job_id: str) -> IngestionStatus | None:
        collection = self._ingestion_collection()
        row = await collection.find_one({"job_id": job_id}, {"_id": 0})
        if row is None:
            return None
        return IngestionStatus.model_validate(row)

    async def list_ingestion_statuses(self, limit: int = 200) -> list[IngestionStatus]:
        collection = self._ingestion_collection()
        cursor = collection.find({}, {"_id": 0}).sort("started_at", -1).limit(limit)
        rows = await cursor.to_list(length=limit)
        return [IngestionStatus.model_validate(row) for row in rows]

    async def record_query(
        self,
        *,
        query: str,
        answer: str,
        sources: list[SourceChunk],
        latency_ms: float,
        llm_provider: str,
    ) -> None:
        collection = self._query_collection()
        payload = {
            "query": query,
            "answer": answer,
            "sources": [source.model_dump(mode="python") for source in sources],
            "latency_ms": latency_ms,
            "llm_provider": llm_provider,
            "created_at": datetime.now(UTC),
        }
        await collection.insert_one(payload)

    async def _ensure_indexes(self) -> None:
        ingestion = self._ingestion_collection()
        queries = self._query_collection()
        await ingestion.create_index("job_id", unique=True)
        await ingestion.create_index("updated_at")
        await queries.create_index("created_at")

    def _ingestion_collection(self) -> AsyncIOMotorCollection:
        if self._db is None:
            raise RuntimeError("MongoDB is not connected.")
        return self._db["ingestion_jobs"]

    def _query_collection(self) -> AsyncIOMotorCollection:
        if self._db is None:
            raise RuntimeError("MongoDB is not connected.")
        return self._db["query_history"]
