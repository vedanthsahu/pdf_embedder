from __future__ import annotations

import asyncio
import logging
from collections.abc import Awaitable, Callable, Sequence
from datetime import UTC, datetime
from pathlib import Path
from typing import TypeAlias, TypeVar
from uuid import uuid4

from backend.config import Settings
from backend.db.milvus_client import MilvusVectorStore
from backend.db.mongo_client import MongoRepository
from backend.ingestion.late_chunk_embedder import LateChunkEmbedder
from backend.ingestion.parser import PDFParser
from backend.ingestion.semantic_chunker import SemanticChunker
from backend.models.schemas import IngestionStage, IngestionStatus, TextChunk

ProgressCallback: TypeAlias = Callable[
    [IngestionStage, str, int, int, int],
    Awaitable[None],
]
T = TypeVar("T")


def _batched(items: Sequence[T], size: int) -> list[list[T]]:
    if size <= 0:
        raise ValueError("Batch size must be greater than 0.")
    return [list(items[idx : idx + size]) for idx in range(0, len(items), size)]


class IngestionPipeline:
    def __init__(
        self,
        settings: Settings,
        parser: PDFParser,
        chunker: SemanticChunker,
        embedder: LateChunkEmbedder,
        vector_store: MilvusVectorStore,
    ) -> None:
        self._settings = settings
        self._parser = parser
        self._chunker = chunker
        self._embedder = embedder
        self._vector_store = vector_store
        self._logger = logging.getLogger(self.__class__.__name__)

    async def run(
        self,
        pdf_path: Path,
        document: str,
        on_progress: ProgressCallback,
    ) -> None:
        await on_progress("parsing", "Parsing PDF with Docling.", 0, 0, 0)
        sections = await asyncio.to_thread(self._parser.parse_pdf, pdf_path, document)
        if not sections:
            raise ValueError("No text extracted from PDF.")

        await on_progress("chunking", "Running semantic chunking.", len(sections), 0, 0)
        chunks = await asyncio.to_thread(self._chunker.chunk_sections, sections)
        if not chunks:
            raise ValueError("No semantic chunks produced.")

        total_chunks = len(chunks)
        await on_progress(
            "embedding",
            f"Embedding chunks (0/{total_chunks}).",
            len(sections),
            total_chunks,
            0,
        )
        await self._embed_and_store(chunks, len(sections), on_progress)

    async def _embed_and_store(
        self,
        chunks: Sequence[TextChunk],
        total_sections: int,
        on_progress: ProgressCallback,
    ) -> None:
        total_chunks = len(chunks)
        worker_count = max(1, self._settings.ingestion_workers)
        queue: asyncio.Queue[list[TextChunk] | None] = asyncio.Queue(maxsize=worker_count * 2)
        progress_lock = asyncio.Lock()
        processed = 0

        async def producer() -> None:
            for batch in _batched(chunks, self._settings.embedding_batch_size):
                await queue.put(batch)
            for _ in range(worker_count):
                await queue.put(None)

        async def consumer() -> None:
            nonlocal processed
            while True:
                batch = await queue.get()
                try:
                    if batch is None:
                        return

                    embedded = await asyncio.to_thread(self._embedder.embed_chunks, batch)
                    for upsert_batch in _batched(embedded, self._settings.upsert_batch_size):
                        await self._vector_store.upsert_chunks_async(upsert_batch)

                    async with progress_lock:
                        processed += len(batch)
                        await on_progress(
                            "embedding",
                            f"Embedding chunks ({processed}/{total_chunks}).",
                            total_sections,
                            total_chunks,
                            processed,
                        )
                finally:
                    queue.task_done()

        producer_task = asyncio.create_task(producer())
        consumers = [asyncio.create_task(consumer()) for _ in range(worker_count)]

        await producer_task
        await queue.join()
        await asyncio.gather(*consumers)


class IngestionService:
    def __init__(
        self,
        pipeline: IngestionPipeline,
        post_ingest_hook: Callable[[], Awaitable[None]] | None = None,
        status_store: MongoRepository | None = None,
    ) -> None:
        self._pipeline = pipeline
        self._post_ingest_hook = post_ingest_hook
        self._status_store = status_store
        self._logger = logging.getLogger(self.__class__.__name__)
        self._jobs: dict[str, IngestionStatus] = {}
        self._tasks: set[asyncio.Task[None]] = set()
        self._lock = asyncio.Lock()

    async def start_job(self, pdf_path: Path, document: str) -> IngestionStatus:
        now = datetime.now(UTC)
        job = IngestionStatus(
            job_id=str(uuid4()),
            document=document,
            stage="queued",
            message="Ingestion queued.",
            started_at=now,
            updated_at=now,
            total_sections=0,
            total_chunks=0,
            processed_chunks=0,
            is_done=False,
        )
        async with self._lock:
            self._jobs[job.job_id] = job
        await self._persist_job(job)

        task = asyncio.create_task(self._run_job(job.job_id, pdf_path, document))
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return job

    async def _run_job(self, job_id: str, pdf_path: Path, document: str) -> None:
        async def update(
            stage: IngestionStage,
            message: str,
            total_sections: int,
            total_chunks: int,
            processed_chunks: int,
        ) -> None:
            await self._update_job(
                job_id=job_id,
                stage=stage,
                message=message,
                total_sections=total_sections,
                total_chunks=total_chunks,
                processed_chunks=processed_chunks,
            )

        try:
            await self._pipeline.run(pdf_path=pdf_path, document=document, on_progress=update)
            await self._update_job(
                job_id=job_id,
                stage="indexing",
                message="Refreshing retrieval index.",
            )
            if self._post_ingest_hook is not None:
                await self._post_ingest_hook()
            await self._update_job(
                job_id=job_id,
                stage="completed",
                message="Ingestion completed.",
                is_done=True,
                finished_at=datetime.now(UTC),
            )
        except Exception as exc:
            self._logger.exception("Ingestion failed for job %s: %s", job_id, exc)
            await self._update_job(
                job_id=job_id,
                stage="failed",
                message="Ingestion failed.",
                error=str(exc),
                is_done=True,
                finished_at=datetime.now(UTC),
            )

    async def _update_job(
        self,
        job_id: str,
        *,
        stage: IngestionStage,
        message: str,
        total_sections: int | None = None,
        total_chunks: int | None = None,
        processed_chunks: int | None = None,
        is_done: bool | None = None,
        error: str | None = None,
        finished_at: datetime | None = None,
    ) -> None:
        async with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return
            job.stage = stage
            job.message = message
            job.updated_at = datetime.now(UTC)
            if total_sections is not None:
                job.total_sections = total_sections
            if total_chunks is not None:
                job.total_chunks = total_chunks
            if processed_chunks is not None:
                job.processed_chunks = processed_chunks
            if is_done is not None:
                job.is_done = is_done
            if error is not None:
                job.error = error
            if finished_at is not None:
                job.finished_at = finished_at
            status_snapshot = job.model_copy(deep=True)
        await self._persist_job(status_snapshot)

    async def get_status(self, job_id: str) -> IngestionStatus | None:
        async with self._lock:
            status = self._jobs.get(job_id)
            if status is not None:
                return status.model_copy(deep=True)
        if self._status_store is not None:
            try:
                stored = await self._status_store.get_ingestion_status(job_id)
                if stored is not None:
                    async with self._lock:
                        self._jobs[job_id] = stored.model_copy(deep=True)
                return stored
            except Exception as exc:
                self._logger.warning("Failed to load status from Mongo for job %s: %s", job_id, exc)
        return None

    async def list_statuses(self) -> list[IngestionStatus]:
        async with self._lock:
            statuses = [status.model_copy(deep=True) for status in self._jobs.values()]
        merged: dict[str, IngestionStatus] = {status.job_id: status for status in statuses}
        if self._status_store is not None:
            try:
                persisted = await self._status_store.list_ingestion_statuses()
                for status in persisted:
                    current = merged.get(status.job_id)
                    if current is None or status.updated_at > current.updated_at:
                        merged[status.job_id] = status
            except Exception as exc:
                self._logger.warning("Failed to list statuses from Mongo: %s", exc)
        output = list(merged.values())
        output.sort(key=lambda item: item.started_at, reverse=True)
        return output

    async def _persist_job(self, status: IngestionStatus) -> None:
        if self._status_store is None:
            return
        try:
            await self._status_store.save_ingestion_status(status)
        except Exception as exc:
            self._logger.warning("Failed to persist job %s to Mongo: %s", status.job_id, exc)
