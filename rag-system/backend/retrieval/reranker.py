from __future__ import annotations

import logging
from typing import Sequence

from sentence_transformers import CrossEncoder

from backend.models.schemas import RetrievedChunk


class CrossEncoderReranker:
    def __init__(self, model_name: str, device: str | None = None) -> None:
        self._logger = logging.getLogger(self.__class__.__name__)
        self._model = CrossEncoder(
            model_name,
            device=device,
            trust_remote_code=True,
        )

    def rerank(
        self,
        query: str,
        candidates: Sequence[RetrievedChunk],
        top_k: int,
    ) -> list[RetrievedChunk]:
        if not candidates:
            return []

        pairs = [[query, candidate.text] for candidate in candidates]
        scores = self._model.predict(pairs, show_progress_bar=False)
        ranked: list[RetrievedChunk] = []
        for candidate, score in zip(candidates, scores):
            scored = candidate.model_copy(deep=True)
            scored.rerank_score = float(score)
            ranked.append(scored)

        ranked.sort(key=lambda item: item.rerank_score or -1e9, reverse=True)
        return ranked[:top_k]
