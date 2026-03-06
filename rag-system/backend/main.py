from __future__ import annotations

import asyncio
import logging
import re
from contextlib import asynccontextmanager
from pathlib import Path
from time import perf_counter

from fastapi import Depends, FastAPI, File, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware

from backend.config import Settings, configure_logging
from backend.db.milvus_client import MilvusVectorStore
from backend.db.mongo_client import MongoRepository
from backend.dependencies import ServiceContainer, get_services
from backend.ingestion.late_chunk_embedder import LateChunkEmbedder
from backend.ingestion.parser import PDFParser
from backend.ingestion.pipeline import IngestionPipeline, IngestionService
from backend.ingestion.semantic_chunker import SemanticChunker
from backend.llm.generator import LLMGenerator, RAGQueryGraph
from backend.models.schemas import IngestResponse, IngestionStatus, QueryRequest, QueryResponse
from backend.retrieval.hybrid_search import HybridSearcher
from backend.retrieval.reranker import CrossEncoderReranker
from backend.retrieval.retriever import Retriever


LOGGER = logging.getLogger("backend.main")


def _sanitize_document_name(filename: str) -> str:
    stem = Path(filename).stem or "document"
    cleaned = re.sub(r"[^A-Za-z0-9._-]+", "_", stem)
    return cleaned.strip("_") or "document"


def _save_uploaded_pdf(upload_file: UploadFile, destination: Path, max_size_bytes: int) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    total_bytes = 0
    upload_file.file.seek(0)
    with destination.open("wb") as target:
        while True:
            chunk = upload_file.file.read(1024 * 1024)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_size_bytes:
                raise ValueError(f"File exceeds max size of {max_size_bytes} bytes.")
            target.write(chunk)


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = Settings()
    configure_logging(settings.log_level)
    settings.create_runtime_dirs()

    mongo_repository: MongoRepository | None = None
    if settings.mongo_uri:
        candidate_repo = MongoRepository(settings)
        try:
            await candidate_repo.connect()
            mongo_repository = candidate_repo
        except Exception as exc:
            LOGGER.exception("MongoDB connection failed, continuing without persistence: %s", exc)

    vector_store = MilvusVectorStore(settings)
    vector_store.connect()
    vector_store.ensure_collection()

    parser = PDFParser(settings)
    chunker = SemanticChunker(settings)
    embedder = LateChunkEmbedder(settings)

    hybrid_search = HybridSearcher(vector_store)
    reranker = CrossEncoderReranker(
        model_name=settings.reranker_model_name,
        device=settings.embedding_device,
    )
    retriever = Retriever(
        settings=settings,
        embedder=embedder,
        hybrid_searcher=hybrid_search,
        reranker=reranker,
    )
    await retriever.refresh_keyword_index()

    generator = LLMGenerator(settings)
    query_graph = RAGQueryGraph(retriever=retriever, generator=generator)

    ingestion_pipeline = IngestionPipeline(
        settings=settings,
        parser=parser,
        chunker=chunker,
        embedder=embedder,
        vector_store=vector_store,
    )
    ingestion_service = IngestionService(
        pipeline=ingestion_pipeline,
        post_ingest_hook=retriever.refresh_keyword_index,
        status_store=mongo_repository,
    )

    app.state.services = ServiceContainer(
        settings=settings,
        ingestion_service=ingestion_service,
        retriever=retriever,
        query_graph=query_graph,
        mongo_repository=mongo_repository,
    )
    try:
        yield
    finally:
        if mongo_repository is not None:
            await mongo_repository.close()
        vector_store.close()


app = FastAPI(title="Production RAG System", lifespan=lifespan)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/ingest", response_model=IngestResponse)
async def ingest_pdf(
    file: UploadFile = File(...),
    services: ServiceContainer = Depends(get_services),
) -> IngestResponse:
    if not file.filename:
        raise HTTPException(status_code=400, detail="Missing filename.")
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    settings = services.settings
    document_name = _sanitize_document_name(file.filename)
    destination = settings.uploads_dir / f"{document_name}.pdf"

    try:
        await asyncio.to_thread(
            _save_uploaded_pdf,
            file,
            destination,
            settings.max_upload_size_mb * 1024 * 1024,
        )
    except ValueError as exc:
        raise HTTPException(status_code=413, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("Failed to save uploaded file: %s", exc)
        raise HTTPException(status_code=500, detail="Failed to save upload.") from exc

    status = await services.ingestion_service.start_job(
        pdf_path=destination,
        document=document_name,
    )
    return IngestResponse(
        job_id=status.job_id,
        document=status.document,
        message="Ingestion started.",
    )


@app.get("/status", response_model=IngestionStatus | list[IngestionStatus])
async def get_status(
    job_id: str | None = Query(default=None),
    services: ServiceContainer = Depends(get_services),
) -> IngestionStatus | list[IngestionStatus]:
    if job_id:
        status = await services.ingestion_service.get_status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail=f"Job not found: {job_id}")
        return status
    return await services.ingestion_service.list_statuses()


@app.post("/query", response_model=QueryResponse)
async def query(
    request: QueryRequest,
    services: ServiceContainer = Depends(get_services),
) -> QueryResponse:
    started = perf_counter()
    answer, sources = await services.query_graph.run(request.query)
    latency_ms = (perf_counter() - started) * 1000.0
    if services.mongo_repository is not None:
        await services.mongo_repository.record_query(
            query=request.query,
            answer=answer,
            sources=sources,
            latency_ms=latency_ms,
            llm_provider=services.settings.llm_provider,
        )
    return QueryResponse(answer=answer, sources=sources, latency_ms=latency_ms)
