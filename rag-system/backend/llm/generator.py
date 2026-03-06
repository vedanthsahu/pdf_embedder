from __future__ import annotations

import asyncio
import logging
from typing import TypedDict

import google.generativeai as genai
from langgraph.graph import END, StateGraph
from ollama import AsyncClient as AsyncOllamaClient
from openai import AsyncOpenAI

from backend.config import Settings
from backend.models.schemas import RetrievedChunk, SourceChunk
from backend.retrieval.retriever import Retriever


class QueryState(TypedDict, total=False):
    query: str
    retrieved: list[RetrievedChunk]
    answer: str
    sources: list[SourceChunk]


class LLMGenerator:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)
        self._openai_client: AsyncOpenAI | None = None
        self._ollama_client: AsyncOllamaClient | None = None
        self._gemini_model: genai.GenerativeModel | None = None

        provider = settings.llm_provider.lower().strip()
        if provider == "openai":
            if not settings.openai_api_key:
                raise ValueError("OPENAI_API_KEY must be set when llm_provider=openai.")
            self._openai_client = AsyncOpenAI(api_key=settings.openai_api_key)
        elif provider == "gemini":
            if not settings.gemini_api_key:
                raise ValueError("GEMINI_API_KEY must be set when llm_provider=gemini.")
            genai.configure(api_key=settings.gemini_api_key)
            self._gemini_model = genai.GenerativeModel(settings.gemini_model)
        elif provider == "ollama":
            self._ollama_client = AsyncOllamaClient(host=settings.ollama_base_url)
        elif provider == "mock":
            pass
        else:
            raise ValueError(f"Unsupported llm_provider: {settings.llm_provider}")

    async def generate(
        self,
        query: str,
        chunks: list[RetrievedChunk],
    ) -> tuple[str, list[SourceChunk]]:
        if not chunks:
            return (
                "I do not have enough document context to answer that question.",
                [],
            )

        prompt = self._build_prompt(query=query, chunks=chunks)
        provider = self._settings.llm_provider.lower().strip()
        try:
            if provider == "openai":
                answer = await self._generate_openai(prompt)
            elif provider == "gemini":
                answer = await self._generate_gemini(prompt)
            elif provider == "ollama":
                answer = await self._generate_ollama(prompt)
            else:
                answer = self._generate_mock(chunks)
        except Exception as exc:
            self._logger.warning("LLM provider '%s' failed: %s", provider, exc)
            answer = (
                f"LLM provider '{provider}' is temporarily unavailable. "
                f"{self._generate_mock(chunks)}"
            )
        sources = self._to_sources(chunks)
        return answer, sources

    async def _generate_openai(self, prompt: str) -> str:
        if self._openai_client is None:
            raise RuntimeError("OpenAI client is not initialized.")
        response = await self._openai_client.chat.completions.create(
            model=self._settings.openai_model,
            temperature=0.1,
            messages=[
                {
                    "role": "system",
                    "content": "You answer strictly from provided context and cite uncertainty when context is insufficient.",
                },
                {"role": "user", "content": prompt},
            ],
        )
        content = response.choices[0].message.content or ""
        return content.strip()

    async def _generate_ollama(self, prompt: str) -> str:
        if self._ollama_client is None:
            raise RuntimeError("Ollama client is not initialized.")
        response = await self._ollama_client.chat(
            model=self._settings.ollama_model,
            messages=[
                {
                    "role": "system",
                    "content": "You answer strictly from provided context and cite uncertainty when context is insufficient.",
                },
                {"role": "user", "content": prompt},
            ],
            options={"temperature": 0.1},
        )
        message = response.get("message", {})
        content = message.get("content", "")
        return str(content).strip()

    async def _generate_gemini(self, prompt: str) -> str:
        if self._gemini_model is None:
            raise RuntimeError("Gemini model is not initialized.")

        def _invoke() -> str:
            response = self._gemini_model.generate_content(
                prompt,
                generation_config={
                    "temperature": 0.1,
                },
            )
            text = getattr(response, "text", None)
            if text:
                return str(text).strip()

            candidates = getattr(response, "candidates", None) or []
            for candidate in candidates:
                content = getattr(candidate, "content", None)
                parts = getattr(content, "parts", None) or []
                for part in parts:
                    part_text = getattr(part, "text", None)
                    if part_text:
                        return str(part_text).strip()
            return ""

        generated = await asyncio.to_thread(_invoke)
        if generated:
            return generated
        return "I could not produce an answer from the available context."

    @staticmethod
    def _build_prompt(query: str, chunks: list[RetrievedChunk]) -> str:
        context_parts: list[str] = []
        for idx, chunk in enumerate(chunks, start=1):
            context_parts.append(
                (
                    f"[{idx}] document={chunk.document} "
                    f"section={chunk.section} subsection={chunk.subsection} "
                    f"pages={chunk.page_start}-{chunk.page_end}\n{chunk.text}"
                )
            )
        context = "\n\n".join(context_parts)
        return (
            "Question:\n"
            f"{query}\n\n"
            "Retrieved Context:\n"
            f"{context}\n\n"
            "Instruction:\n"
            "Answer only from the retrieved context. "
            "If context does not contain the answer, say that explicitly."
        )

    @staticmethod
    def _to_sources(chunks: list[RetrievedChunk]) -> list[SourceChunk]:
        sources: list[SourceChunk] = []
        for chunk in chunks:
            score = chunk.rerank_score or chunk.fused_score or chunk.vector_score
            sources.append(
                SourceChunk(
                    chunk_id=chunk.chunk_id,
                    document=chunk.document,
                    section=chunk.section,
                    subsection=chunk.subsection,
                    page_start=chunk.page_start,
                    page_end=chunk.page_end,
                    text=chunk.text,
                    score=score,
                )
            )
        return sources

    @staticmethod
    def _generate_mock(chunks: list[RetrievedChunk]) -> str:
        top = chunks[0]
        preview = top.text.strip().replace("\n", " ")
        if len(preview) > 480:
            preview = f"{preview[:480].rstrip()}..."
        return (
            "Mock response (no external LLM configured). "
            f"Top retrieved context from {top.document} pages {top.page_start}-{top.page_end}: {preview}"
        )


class RAGQueryGraph:
    def __init__(self, retriever: Retriever, generator: LLMGenerator) -> None:
        self._retriever = retriever
        self._generator = generator
        self._graph = self._build_graph()

    def _build_graph(self):
        graph = StateGraph(QueryState)
        graph.add_node("retrieve", self._retrieve_node)
        graph.add_node("generate", self._generate_node)
        graph.set_entry_point("retrieve")
        graph.add_edge("retrieve", "generate")
        graph.add_edge("generate", END)
        return graph.compile()

    async def _retrieve_node(self, state: QueryState) -> dict[str, list[RetrievedChunk]]:
        query = state["query"]
        retrieved = await self._retriever.retrieve(query)
        return {"retrieved": retrieved}

    async def _generate_node(self, state: QueryState) -> dict[str, object]:
        query = state["query"]
        chunks = state.get("retrieved", [])
        answer, sources = await self._generator.generate(query=query, chunks=chunks)
        return {"answer": answer, "sources": sources}

    async def run(self, query: str) -> tuple[str, list[SourceChunk]]:
        result = await self._graph.ainvoke({"query": query})
        answer = str(result.get("answer", "")).strip()
        sources = result.get("sources", [])
        if not isinstance(sources, list):
            sources = []
        return answer, sources
