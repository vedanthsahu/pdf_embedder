from __future__ import annotations

import logging
from typing import Sequence

import torch
from transformers import AutoModel, AutoTokenizer

from backend.config import Settings
from backend.models.schemas import EmbeddedChunk, TextChunk


class LateChunkEmbedder:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)
        self._tokenizer = AutoTokenizer.from_pretrained(
            settings.embedding_model_name,
            trust_remote_code=True,
        )
        self._model = AutoModel.from_pretrained(
            settings.embedding_model_name,
            trust_remote_code=True,
        )

        if settings.embedding_device:
            self._device = torch.device(settings.embedding_device)
        else:
            self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._model.to(self._device)
        self._model.eval()

        self._cls_token_id = self._tokenizer.cls_token_id or self._tokenizer.bos_token_id
        self._sep_token_id = self._tokenizer.sep_token_id or self._tokenizer.eos_token_id
        if self._cls_token_id is None or self._sep_token_id is None:
            raise ValueError("Tokenizer must provide cls/bos and sep/eos token ids.")

    @property
    def embedding_dim(self) -> int:
        hidden_size = getattr(self._model.config, "hidden_size", None)
        if hidden_size is None:
            raise RuntimeError("Unable to infer embedding dimension from model config.")
        return int(hidden_size)

    def embed_chunks(self, chunks: Sequence[TextChunk]) -> list[EmbeddedChunk]:
        if not chunks:
            return []

        windows = self._build_windows(chunks)
        embedded: list[EmbeddedChunk] = []
        for window in windows:
            embedded.extend(self._embed_window(window))
        return embedded

    def embed_query(self, query: str) -> list[float]:
        encoded = self._tokenizer(
            query,
            return_tensors="pt",
            truncation=True,
            max_length=self._settings.late_window_tokens,
        )
        input_ids = encoded["input_ids"].to(self._device)
        attention_mask = encoded["attention_mask"].to(self._device)

        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            pooled = self._masked_mean_pool(outputs.last_hidden_state, attention_mask)
            normalized = torch.nn.functional.normalize(pooled, p=2, dim=1)
        return normalized[0].detach().cpu().tolist()

    def _build_windows(self, chunks: Sequence[TextChunk]) -> list[list[tuple[TextChunk, list[int]]]]:
        windows: list[list[tuple[TextChunk, list[int]]]] = []
        current_window: list[tuple[TextChunk, list[int]]] = []
        current_tokens = 2  # cls + trailing sep

        for chunk in chunks:
            token_ids = self._tokenizer.encode(
                chunk.text,
                add_special_tokens=False,
                truncation=True,
                max_length=max(16, self._settings.late_window_tokens - 2),
            )
            needed_tokens = len(token_ids) + 1
            if current_window and current_tokens + needed_tokens > self._settings.late_window_tokens:
                windows.append(current_window)
                current_window = []
                current_tokens = 2
            current_window.append((chunk, token_ids))
            current_tokens += needed_tokens

        if current_window:
            windows.append(current_window)
        return windows

    def _embed_window(self, window: list[tuple[TextChunk, list[int]]]) -> list[EmbeddedChunk]:
        token_sequence: list[int] = [self._cls_token_id]
        spans: list[tuple[TextChunk, int, int]] = []

        for chunk, chunk_tokens in window:
            start = len(token_sequence)
            token_sequence.extend(chunk_tokens)
            end = len(token_sequence)
            spans.append((chunk, start, end))
            token_sequence.append(self._sep_token_id)

        input_ids = torch.tensor([token_sequence], dtype=torch.long, device=self._device)
        attention_mask = torch.ones_like(input_ids, device=self._device)

        with torch.no_grad():
            outputs = self._model(input_ids=input_ids, attention_mask=attention_mask)
            hidden_states = outputs.last_hidden_state[0]

        embedded_chunks: list[EmbeddedChunk] = []
        for chunk, start, end in spans:
            if end <= start:
                continue
            token_states = hidden_states[start:end]
            chunk_vector = token_states.mean(dim=0)
            chunk_vector = torch.nn.functional.normalize(chunk_vector, p=2, dim=0)
            embedded_chunks.append(
                EmbeddedChunk(
                    chunk_id=chunk.chunk_id,
                    document=chunk.document,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=chunk.text,
                    token_count=chunk.token_count,
                    embedding=chunk_vector.detach().cpu().tolist(),
                )
            )
        return embedded_chunks

    @staticmethod
    def _masked_mean_pool(last_hidden_state: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        mask = attention_mask.unsqueeze(-1).expand(last_hidden_state.size()).float()
        masked_sum = (last_hidden_state * mask).sum(dim=1)
        token_count = mask.sum(dim=1).clamp(min=1e-9)
        return masked_sum / token_count
