from __future__ import annotations

import bisect
import logging
import re
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Iterable

from pypdf import PdfReader

from backend.config import Settings
from backend.models.schemas import SectionBlock


def _extract_page_batch(args: tuple[str, int, int]) -> list[tuple[int, str]]:
    pdf_path, start, end = args
    reader = PdfReader(pdf_path)
    extracted: list[tuple[int, str]] = []
    for index in range(start, end):
        page_text = reader.pages[index].extract_text() or ""
        extracted.append((index + 1, page_text))
    return extracted


class PDFParser:
    def __init__(self, settings: Settings) -> None:
        self._settings = settings
        self._logger = logging.getLogger(self.__class__.__name__)

    def parse_pdf(self, pdf_path: Path, document: str) -> list[SectionBlock]:
        page_texts = self._extract_pages_parallel(pdf_path)
        markdown = self._convert_with_docling(pdf_path)
        if not markdown.strip():
            markdown = "\n".join(text for _, text in page_texts if text.strip())
        sections = self._markdown_to_sections(document, markdown, page_texts)

        if sections:
            return sections

        fallback_text = "\n".join(text for _, text in page_texts if text.strip()).strip()
        if fallback_text:
            return [
                SectionBlock(
                    document=document,
                    section="Document",
                    subsection="Full Text",
                    page_start=1,
                    page_end=max(1, len(page_texts)),
                    text=fallback_text,
                )
            ]
        return []

    def _convert_with_docling(self, pdf_path: Path) -> str:
        try:
            from docling.document_converter import DocumentConverter
        except Exception as exc:  # pragma: no cover - import fallback branch
            self._logger.warning("Docling import failed, falling back to PyPDF text only: %s", exc)
            return ""

        try:
            converter = DocumentConverter()
            result = converter.convert(str(pdf_path))
            markdown = result.document.export_to_markdown()
            return markdown or ""
        except Exception as exc:  # pragma: no cover - runtime branch
            self._logger.exception("Docling failed for %s: %s", pdf_path, exc)
            return ""

    def _extract_pages_parallel(self, pdf_path: Path) -> list[tuple[int, str]]:
        reader = PdfReader(str(pdf_path))
        total_pages = len(reader.pages)
        if total_pages == 0:
            return []

        workers = min(max(1, self._settings.parser_workers), total_pages)
        pages_per_worker = (total_pages + workers - 1) // workers
        batches: list[tuple[str, int, int]] = []
        for start in range(0, total_pages, pages_per_worker):
            end = min(start + pages_per_worker, total_pages)
            batches.append((str(pdf_path), start, end))

        extracted_pages: list[tuple[int, str]] = []
        try:
            with ProcessPoolExecutor(max_workers=workers) as executor:
                for part in executor.map(_extract_page_batch, batches):
                    extracted_pages.extend(part)
        except Exception as exc:
            self._logger.warning(
                "Parallel page extraction failed, using sequential fallback: %s",
                exc,
            )
            return self._extract_pages_sequential(pdf_path, total_pages)
        extracted_pages.sort(key=lambda item: item[0])
        return extracted_pages

    @staticmethod
    def _extract_pages_sequential(pdf_path: Path, total_pages: int) -> list[tuple[int, str]]:
        reader = PdfReader(str(pdf_path))
        pages: list[tuple[int, str]] = []
        for index in range(total_pages):
            page_text = reader.pages[index].extract_text() or ""
            pages.append((index + 1, page_text))
        return pages

    def _markdown_to_sections(
        self,
        document: str,
        markdown: str,
        page_texts: list[tuple[int, str]],
    ) -> list[SectionBlock]:
        if not markdown.strip():
            return []

        heading_pattern = re.compile(r"^(#{1,6})\s+(.*)$")
        full_text = "\n".join(text for _, text in page_texts)
        page_offsets = self._build_page_offsets(page_texts)

        sections: list[SectionBlock] = []
        current_section = "Document"
        current_subsection = "General"
        buffer: list[str] = []
        search_cursor = 0

        def flush_buffer() -> None:
            nonlocal buffer, search_cursor
            text = "\n".join(buffer).strip()
            buffer = []
            if len(text) < 20:
                return
            page_start, page_end, search_cursor = self._estimate_page_range(
                text=text,
                full_text=full_text,
                page_offsets=page_offsets,
                search_cursor=search_cursor,
            )
            sections.append(
                SectionBlock(
                    document=document,
                    section=current_section,
                    subsection=current_subsection,
                    page_start=page_start,
                    page_end=page_end,
                    text=text,
                )
            )

        for raw_line in markdown.splitlines():
            line = raw_line.rstrip()
            if not line:
                if buffer:
                    buffer.append("")
                continue

            heading_match = heading_pattern.match(line)
            if heading_match:
                flush_buffer()
                level = len(heading_match.group(1))
                title = heading_match.group(2).strip()
                if level <= 2:
                    current_section = title or current_section
                    current_subsection = "General"
                else:
                    current_subsection = title or current_subsection
                continue

            cleaned = re.sub(r"\s+", " ", line).strip()
            if cleaned:
                buffer.append(cleaned)

        flush_buffer()
        return sections

    @staticmethod
    def _build_page_offsets(page_texts: Iterable[tuple[int, str]]) -> list[int]:
        offsets: list[int] = []
        running = 0
        for _, text in page_texts:
            running += len(text) + 1
            offsets.append(running)
        return offsets

    @staticmethod
    def _normalize(text: str) -> str:
        lowered = text.lower()
        lowered = re.sub(r"\s+", " ", lowered)
        return lowered.strip()

    def _estimate_page_range(
        self,
        text: str,
        full_text: str,
        page_offsets: list[int],
        search_cursor: int,
    ) -> tuple[int, int, int]:
        if not page_offsets:
            return 1, 1, search_cursor

        normalized_text = self._normalize(text)
        normalized_doc = self._normalize(full_text)
        snippet = normalized_text[: min(200, len(normalized_text))]
        if not snippet:
            page = self._char_to_page(search_cursor, page_offsets)
            return page, page, search_cursor

        found_index = normalized_doc.find(snippet, search_cursor)
        if found_index < 0:
            found_index = normalized_doc.find(snippet)

        if found_index < 0:
            start_char = min(search_cursor, len(normalized_doc))
            end_char = min(start_char + len(snippet), len(normalized_doc))
        else:
            start_char = found_index
            end_char = min(found_index + len(normalized_text), len(normalized_doc))

        next_cursor = max(end_char, search_cursor)
        start_page = self._char_to_page(start_char, page_offsets)
        end_page = self._char_to_page(max(end_char - 1, 0), page_offsets)
        if end_page < start_page:
            end_page = start_page
        return start_page, end_page, next_cursor

    @staticmethod
    def _char_to_page(char_index: int, page_offsets: list[int]) -> int:
        page_idx = bisect.bisect_left(page_offsets, char_index)
        return max(1, page_idx + 1)
