from __future__ import annotations

import logging
import re
from typing import Sequence

import numpy as np
from semantic_text_splitter import TextSplitter
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer

from backend.config import Settings
from backend.models.schemas import SectionBlock, TextChunk


class SemanticChunker:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)
        self._encoder = SentenceTransformer(
            settings.embedding_model_name,
            trust_remote_code=True,
            device=settings.embedding_device,
        )
        self._tokenizer = AutoTokenizer.from_pretrained(
            settings.embedding_model_name,
            trust_remote_code=True,
        )
        self._seed_splitter = self._build_seed_splitter()

    def chunk_sections(self, sections: Sequence[SectionBlock]) -> list[TextChunk]:
        chunks: list[TextChunk] = []
        chunk_index = 0
        for section in sections:
            section_chunks = self._chunk_single_section(section, chunk_index)
            chunk_index += len(section_chunks)
            chunks.extend(section_chunks)
        return self._merge_underfilled_chunks(chunks)

    def _chunk_single_section(self, section: SectionBlock, start_index: int) -> list[TextChunk]:
        sentences = self._split_sentences(section.text)
        if not sentences:
            return []

        embeddings = self._encoder.encode(
            sentences,
            batch_size=self._settings.embedding_batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        if embeddings.ndim == 1:
            embeddings = embeddings.reshape(1, -1)

        output_chunks: list[TextChunk] = []
        current_sentences: list[str] = []
        current_tokens = 0
        counter = start_index

        for idx, sentence in enumerate(sentences):
            sentence_tokens = self._token_count(sentence)
            should_split = False

            if current_sentences:
                similarity = self._cosine_similarity(embeddings[idx - 1], embeddings[idx])
                if similarity < self._settings.semantic_similarity_threshold and current_tokens >= self._settings.chunk_min_tokens:
                    should_split = True
                if current_tokens + sentence_tokens > self._settings.chunk_max_tokens:
                    should_split = True

            if should_split:
                chunk_text = " ".join(current_sentences).strip()
                if chunk_text:
                    output_chunks.append(
                        TextChunk(
                            chunk_id=f"{section.document}-{counter:09d}",
                            document=section.document,
                            section=section.section,
                            subsection=section.subsection,
                            page_start=section.page_start,
                            page_end=section.page_end,
                            text=chunk_text,
                            token_count=current_tokens,
                        )
                    )
                    counter += 1
                current_sentences = [sentence]
                current_tokens = sentence_tokens
            else:
                current_sentences.append(sentence)
                current_tokens += sentence_tokens

        if current_sentences:
            chunk_text = " ".join(current_sentences).strip()
            if chunk_text:
                output_chunks.append(
                    TextChunk(
                        chunk_id=f"{section.document}-{counter:09d}",
                        document=section.document,
                        section=section.section,
                        subsection=section.subsection,
                        page_start=section.page_start,
                        page_end=section.page_end,
                        text=chunk_text,
                        token_count=current_tokens,
                    )
                )
        return output_chunks

    def _merge_underfilled_chunks(self, chunks: Sequence[TextChunk]) -> list[TextChunk]:
        merged: list[TextChunk] = []
        for chunk in chunks:
            if (
                merged
                and merged[-1].document == chunk.document
                and merged[-1].section == chunk.section
                and merged[-1].subsection == chunk.subsection
                and chunk.token_count < self._settings.chunk_min_tokens
                and merged[-1].token_count + chunk.token_count <= int(self._settings.chunk_max_tokens * 1.25)
            ):
                previous = merged[-1]
                merged[-1] = TextChunk(
                    chunk_id=previous.chunk_id,
                    document=previous.document,
                    section=previous.section,
                    subsection=previous.subsection,
                    page_start=min(previous.page_start, chunk.page_start),
                    page_end=max(previous.page_end, chunk.page_end),
                    text=f"{previous.text}\n{chunk.text}",
                    token_count=previous.token_count + chunk.token_count,
                )
            else:
                merged.append(chunk)
        return merged

    @staticmethod
    def _split_sentences_regex(text: str) -> list[str]:
        clean_text = re.sub(r"\s+", " ", text).strip()
        if not clean_text:
            return []
        raw = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9])", clean_text)
        return [sentence.strip() for sentence in raw if sentence.strip()]

    def _split_sentences(self, text: str) -> list[str]:
        clean_text = re.sub(r"\s+", " ", text).strip()
        if not clean_text:
            return []

        if self._seed_splitter is None:
            return self._split_sentences_regex(clean_text)

        try:
            seeds = list(self._seed_splitter.chunks(clean_text))
        except Exception:
            return self._split_sentences_regex(clean_text)

        sentences: list[str] = []
        for seed in seeds:
            sentences.extend(self._split_sentences_regex(seed))
        return [sentence for sentence in sentences if sentence]

    def _build_seed_splitter(self) -> TextSplitter | None:
        try:
            splitter = TextSplitter.from_huggingface_tokenizer(
                tokenizer=self._tokenizer,
                capacity=128,
            )
            return splitter
        except Exception:
            try:
                return TextSplitter(128)
            except Exception:
                self._logger.warning("semantic-text-splitter initialization failed, regex fallback enabled.")
                return None

    def _token_count(self, text: str) -> int:
        token_ids = self._tokenizer.encode(text, add_special_tokens=False)
        return max(1, len(token_ids))

    @staticmethod
    def _cosine_similarity(vec_a: np.ndarray, vec_b: np.ndarray) -> float:
        denom = (np.linalg.norm(vec_a) * np.linalg.norm(vec_b)) + 1e-12
        return float(np.dot(vec_a, vec_b) / denom)
