from __future__ import annotations

import asyncio
import logging
import re

import numpy as np
from rank_bm25 import BM25Okapi

from backend.db.milvus_client import MilvusVectorStore
from backend.models.schemas import RetrievedChunk, TextChunk


class HybridSearcher:
    def __init__(self, vector_store: MilvusVectorStore) -> None:
        self._vector_store = vector_store
        self._logger = logging.getLogger(self.__class__.__name__)
        self._index_lock = asyncio.Lock()
        self._bm25: BM25Okapi | None = None
        self._corpus: list[TextChunk] = []

    async def refresh_keyword_index(self) -> None:
        async with self._index_lock:
            corpus = await asyncio.to_thread(self._vector_store.fetch_all_chunks)
            self._corpus = corpus
            if not corpus:
                self._bm25 = None
                self._logger.warning("Keyword index cleared because corpus is empty.")
                return

            tokenized_corpus = [self._tokenize(item.text) or ["_"] for item in corpus]
            self._bm25 = BM25Okapi(tokenized_corpus)
            self._logger.info("Keyword index built with %s chunks.", len(corpus))

    async def vector_search(self, query_vector: list[float], top_k: int) -> list[RetrievedChunk]:
        return await asyncio.to_thread(self._vector_store.search, query_vector, top_k)

    async def bm25_search(self, query: str, top_k: int) -> list[RetrievedChunk]:
        if self._bm25 is None:
            await self.refresh_keyword_index()
        if self._bm25 is None:
            return []

        query_tokens = self._tokenize(query)
        if not query_tokens:
            return []

        scores = self._bm25.get_scores(query_tokens)
        if len(scores) == 0:
            return []

        top_indices = np.argsort(scores)[::-1][:top_k]
        results: list[RetrievedChunk] = []
        for idx in top_indices:
            score = float(scores[idx])
            if score <= 0:
                continue
            chunk = self._corpus[int(idx)]
            results.append(
                RetrievedChunk(
                    chunk_id=chunk.chunk_id,
                    document=chunk.document,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    token_count=chunk.token_count,
                    text=chunk.text,
                    keyword_score=score,
                    fused_score=0.0,
                )
            )
        return results

    async def hybrid_search(
        self,
        query: str,
        query_vector: list[float],
        vector_top_k: int,
        keyword_top_k: int,
    ) -> list[RetrievedChunk]:
        vector_results, keyword_results = await asyncio.gather(
            self.vector_search(query_vector, vector_top_k),
            self.bm25_search(query, keyword_top_k),
        )
        return self._merge_results(vector_results, keyword_results)

    @staticmethod
    def _tokenize(text: str) -> list[str]:
        return re.findall(r"[A-Za-z0-9]+", text.lower())

    def _merge_results(
        self,
        vector_results: list[RetrievedChunk],
        keyword_results: list[RetrievedChunk],
    ) -> list[RetrievedChunk]:
        k = 60.0
        merged: dict[str, RetrievedChunk] = {}

        for rank, item in enumerate(vector_results):
            score = 1.0 / (k + rank + 1.0)
            if item.chunk_id not in merged:
                merged[item.chunk_id] = item.model_copy(deep=True)
            merged[item.chunk_id].fused_score += score
            merged[item.chunk_id].vector_score = item.vector_score

        for rank, item in enumerate(keyword_results):
            score = 1.0 / (k + rank + 1.0)
            if item.chunk_id not in merged:
                merged[item.chunk_id] = item.model_copy(deep=True)
            merged[item.chunk_id].fused_score += score
            merged[item.chunk_id].keyword_score = item.keyword_score

        final_results = list(merged.values())
        final_results.sort(
            key=lambda item: (
                item.fused_score,
                item.vector_score or -1e9,
                item.keyword_score or -1e9,
            ),
            reverse=True,
        )
        return final_results
