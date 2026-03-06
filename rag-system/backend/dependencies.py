from __future__ import annotations

from dataclasses import dataclass

from fastapi import Depends, Request

from backend.config import Settings
from backend.db.mongo_client import MongoRepository
from backend.ingestion.pipeline import IngestionService
from backend.llm.generator import RAGQueryGraph
from backend.retrieval.retriever import Retriever


@dataclass(slots=True)
class ServiceContainer:
    settings: Settings
    ingestion_service: IngestionService
    retriever: Retriever
    query_graph: RAGQueryGraph
    mongo_repository: MongoRepository | None


def get_services(request: Request) -> ServiceContainer:
    services: ServiceContainer | None = getattr(request.app.state, "services", None)
    if services is None:
        raise RuntimeError("Service container is not initialized.")
    return services


def get_settings(services: ServiceContainer = Depends(get_services)) -> Settings:
    return services.settings
