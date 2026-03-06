from __future__ import annotations

import asyncio

from backend.config import Settings
from backend.ingestion.late_chunk_embedder import LateChunkEmbedder
from backend.models.schemas import RetrievedChunk
from backend.retrieval.hybrid_search import HybridSearcher
from backend.retrieval.reranker import CrossEncoderReranker


class Retriever:
    def __init__(
        self,
        settings: Settings,
        embedder: LateChunkEmbedder,
        hybrid_searcher: HybridSearcher,
        reranker: CrossEncoderReranker,
    ) -> None:
        self._settings = settings
        self._embedder = embedder
        self._hybrid_searcher = hybrid_searcher
        self._reranker = reranker

    async def refresh_keyword_index(self) -> None:
        await self._hybrid_searcher.refresh_keyword_index()

    async def retrieve(self, query: str) -> list[RetrievedChunk]:
        query_vector = await asyncio.to_thread(self._embedder.embed_query, query)
        hybrid_results = await self._hybrid_searcher.hybrid_search(
            query=query,
            query_vector=query_vector,
            vector_top_k=self._settings.vector_top_k,
            keyword_top_k=self._settings.bm25_top_k,
        )
        reranked = await asyncio.to_thread(
            self._reranker.rerank,
            query,
            hybrid_results,
            self._settings.rerank_top_k,
        )
        return reranked
