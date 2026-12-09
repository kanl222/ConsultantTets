import re
from dataclasses import dataclass, field
from typing import Any

from src.config import settings
from src.ingestion.loader import DocumentPage

# Matches typical Russian legal/regulatory structural headings
_SECTION_PATTERN = re.compile(
    r"(?m)^(?=(?:Раздел|Глава|Статья|Приложение|Пункт)\s+[IVXLCDM\d]+|"
    r"\d+(?:\.\d+)*\.\s+[А-ЯЁA-Z])"
)


@dataclass
class DocumentChunk:
    """Represents a chunk of text ready for indexing."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text exceeding chunk_size into overlapping windows on word/newline boundaries."""
    if len(text) <= chunk_size:
        return [text]

    chunks: list[str] = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking at newline or space
            split_pos = text.rfind("\n", start, end)
            if split_pos <= start + chunk_size // 2:
                split_pos = text.rfind(" ", start, end)
            if split_pos > start:
                end = split_pos

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split document pages into chunks respecting regulatory structure where possible."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    result: list[DocumentChunk] = []
    chunk_index = 0

    for page in pages:
        sections = [s.strip() for s in _SECTION_PATTERN.split(page.text) if s.strip()]
        if not sections:
            sections = [page.text.strip()]

        buffer = ""
        for section in sections:
            if not buffer:
                buffer = section
            elif len(buffer) + 2 + len(section) <= size:
                buffer = f"{buffer}\n\n{section}"
            else:
                for piece in _split_long_text(buffer, size, overlap):
                    meta = {**page.metadata, "chunk_index": chunk_index}
                    result.append(DocumentChunk(text=piece, metadata=meta))
                    chunk_index += 1
                buffer = section

        if buffer:
            for piece in _split_long_text(buffer, size, overlap):
                meta = {**page.metadata, "chunk_index": chunk_index}
                result.append(DocumentChunk(text=piece, metadata=meta))
                chunk_index += 1

    return result
