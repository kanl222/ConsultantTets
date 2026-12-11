import re
from dataclasses import dataclass, field
from typing import Any

from src.config import settings
from src.ingestion.loader import DocumentPage

# Matches Russian legal/regulatory structural headings, Markdown headings, and numbered list items
_SECTION_PATTERN = re.compile(
    r"(?m)^(?="
    r"#{1,6}\s+\S|"
    r"(?:Раздел|Глава|Статья|Приложение|Пункт)\s+(?:№\s*)?[IVXLCDM\d]+|"
    r"[ \t]*\d{1,3}(?:\.\d{1,3})*\\?[.)]\s+\S"
    r")"
)

_MD_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_CHAPTER_TITLE_RE = re.compile(r"^(?:Раздел|Глава|Приложение)\s+(?:№\s*)?[IVXLCDM\d]+")
_CHAPTER_WORD_RE = re.compile(r"^(?:Раздел|Глава|Приложение)\b")
_CLAUSE_TITLE_RE = re.compile(r"^(?:Статья|Пункт)\s+(?:№\s*)?[IVXLCDM\d]+")
_CLAUSE_WORD_RE = re.compile(r"^(?:\d+(?:\.\d+)*\\?[.)]\s+)?(?:Статья|Пункт)\b")
_NUMBERED_ITEM_RE = re.compile(r"^[ \t]*(\d{1,3}(?:\.\d{1,3})*)\\?([.)])\s+(.+)$")
_FRAGMENT_MARKER_RE = re.compile(r"^Фрагмент\b")


@dataclass
class DocumentChunk:
    """Represents a chunk of text ready for indexing."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class _Section:
    """Internal representation of a structural section with source text offsets and hierarchy."""

    text: str
    start: int
    end: int
    chapter: str | None
    clause: str | None


def _split_long_text_with_offsets(
    text: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[str, int, int]]:
    """Split text exceeding chunk_size into overlapping windows, preserving relative offsets."""
    if len(text) <= chunk_size:
        return [(text, 0, len(text))]

    chunks: list[tuple[str, int, int]] = []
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

        raw_piece = text[start:end]
        piece = raw_piece.strip()
        if piece:
            leading_ws = len(raw_piece) - len(raw_piece.lstrip())
            piece_start = start + leading_ws
            chunks.append((piece, piece_start, piece_start + len(piece)))

        if end >= text_len:
            break
        start = max(end - chunk_overlap, start + 1)

    return chunks


def _split_long_text(text: str, chunk_size: int, chunk_overlap: int) -> list[str]:
    """Split text exceeding chunk_size into overlapping windows on word/newline boundaries."""
    return [piece for piece, _, _ in _split_long_text_with_offsets(text, chunk_size, chunk_overlap)]


def _doc_group_key(page: DocumentPage, index: int) -> tuple[Any, ...]:
    """Build a grouping key so consecutive pages of the same document are merged across page breaks."""
    file_path = page.metadata.get("file_path")
    if file_path is not None:
        return ("file_path", str(file_path))
    source = page.metadata.get("source")
    if source is not None:
        return ("source", str(source))
    return ("anon", index)


def _group_pages_by_document(pages: list[DocumentPage]) -> list[list[DocumentPage]]:
    """Group consecutive DocumentPage objects belonging to the same document."""
    groups: list[list[DocumentPage]] = []
    current_key: tuple[Any, ...] | None = None
    current_group: list[DocumentPage] = []

    for idx, page in enumerate(pages):
        key = _doc_group_key(page, idx)
        if current_group and key == current_key:
            current_group.append(page)
        else:
            if current_group:
                groups.append(current_group)
            current_key = key
            current_group = [page]

    if current_group:
        groups.append(current_group)
    return groups


def _extract_heading_info(
    section_text: str,
    current_chapter: str | None,
    current_clause: str | None,
) -> tuple[str | None, str | None]:
    """Update active chapter and clause metadata from the leading line of a section."""
    lines = section_text.splitlines()
    if not lines:
        return current_chapter, current_clause

    first_line = lines[0].strip()

    md_match = _MD_HEADING_RE.match(first_line)
    if md_match:
        level = len(md_match.group(1))
        body = re.sub(r"\\([.)])", r"\1", md_match.group(2).strip())
        if _FRAGMENT_MARKER_RE.match(body):
            return current_chapter, current_clause
        if _CHAPTER_WORD_RE.match(body):
            return body[:200], None
        if _CLAUSE_WORD_RE.match(body):
            return current_chapter, body[:200]
        if level <= 2:
            return body[:200], None
        if current_chapter is None:
            return body[:200], None
        return current_chapter, body[:200]

    if _CHAPTER_TITLE_RE.match(first_line):
        return first_line[:200], None

    if _CLAUSE_TITLE_RE.match(first_line):
        return current_chapter, first_line[:200]

    num_match = _NUMBERED_ITEM_RE.match(first_line)
    if num_match:
        marker = f"{num_match.group(1)}{num_match.group(2)}"
        rest = num_match.group(3).strip()
        if len(lines) > 1 and len(first_line) <= 120 and rest and rest[0].isupper():
            return current_chapter, f"{marker} {rest}"[:200]
        return current_chapter, marker

    return current_chapter, current_clause


def _resolve_page_value(
    start: int,
    end: int,
    page_spans: list[tuple[int, int, Any]],
) -> int | str | None:
    """Return single page number or 'first-last' range for a text span overlapping page_spans."""
    covered: list[Any] = []
    for p_start, p_end, p_num in page_spans:
        if p_num is None:
            continue
        if p_start < end and p_end > start and (not covered or covered[-1] != p_num):
            covered.append(p_num)

    if not covered:
        return None
    if len(covered) == 1:
        return covered[0]
    return f"{covered[0]}-{covered[-1]}"


def _build_chunk_metadata(
    base_meta: dict[str, Any],
    chunk_index: int,
    sections: list[_Section],
    span_start: int,
    span_end: int,
    page_spans: list[tuple[int, int, Any]],
) -> dict[str, Any]:
    """Assemble chunk metadata including page span, chapter, clause, and chunk_index."""
    meta = dict(base_meta)
    meta["chunk_index"] = chunk_index

    page_val = _resolve_page_value(span_start, span_end, page_spans)
    if page_val is not None:
        meta["page"] = page_val

    chapters = list(dict.fromkeys(s.chapter for s in sections if s.chapter))
    clauses = list(dict.fromkeys(s.clause for s in sections if s.clause))
    if chapters:
        meta["chapter"] = "; ".join(chapters)
    if clauses:
        meta["clause"] = "; ".join(clauses)

    return meta


def _flush_sections(
    buffer_sections: list[_Section],
    base_meta: dict[str, Any],
    page_spans: list[tuple[int, int, Any]],
    chunk_size: int,
    chunk_overlap: int,
    start_chunk_index: int,
) -> tuple[list[DocumentChunk], int]:
    """Convert buffered sections into DocumentChunks and return them with the next chunk_index."""
    if not buffer_sections:
        return [], start_chunk_index

    chunks: list[DocumentChunk] = []
    chunk_index = start_chunk_index

    if len(buffer_sections) == 1:
        sec = buffer_sections[0]
        for piece, rel_start, rel_end in _split_long_text_with_offsets(sec.text, chunk_size, chunk_overlap):
            meta = _build_chunk_metadata(
                base_meta=base_meta,
                chunk_index=chunk_index,
                sections=buffer_sections,
                span_start=sec.start + rel_start,
                span_end=sec.start + rel_end,
                page_spans=page_spans,
            )
            chunks.append(DocumentChunk(text=piece, metadata=meta))
            chunk_index += 1
    else:
        merged_text = "\n\n".join(s.text for s in buffer_sections)
        meta = _build_chunk_metadata(
            base_meta=base_meta,
            chunk_index=chunk_index,
            sections=buffer_sections,
            span_start=buffer_sections[0].start,
            span_end=buffer_sections[-1].end,
            page_spans=page_spans,
        )
        chunks.append(DocumentChunk(text=merged_text, metadata=meta))
        chunk_index += 1

    return chunks, chunk_index


def chunk_pages(
    pages: list[DocumentPage],
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[DocumentChunk]:
    """Split document pages into chunks respecting regulatory structure across page boundaries."""
    size = chunk_size or settings.chunk_size
    overlap = chunk_overlap or settings.chunk_overlap

    result: list[DocumentChunk] = []
    chunk_index = 0

    for doc_pages in _group_pages_by_document(pages):
        cursor = 0
        parts: list[str] = []
        page_spans: list[tuple[int, int, Any]] = []
        base_meta: dict[str, Any] = dict(doc_pages[0].metadata)

        for page in doc_pages:
            text = page.text.strip()
            if not text:
                continue
            if parts:
                parts.append("\n")
                cursor += 1
            p_start = cursor
            parts.append(text)
            cursor += len(text)
            page_spans.append((p_start, cursor, page.metadata.get("page")))

        if not parts:
            continue

        full_text = "".join(parts)
        boundaries = [m.start() for m in _SECTION_PATTERN.finditer(full_text) if m.start() > 0]
        starts = [0, *boundaries]
        ends = [*boundaries, len(full_text)]

        sections: list[_Section] = []
        current_chapter: str | None = None
        current_clause: str | None = None

        for raw_start, raw_end in zip(starts, ends, strict=True):
            raw_slice = full_text[raw_start:raw_end]
            stripped = raw_slice.strip()
            if not stripped:
                continue
            leading_ws = len(raw_slice) - len(raw_slice.lstrip())
            sec_start = raw_start + leading_ws
            sec_end = sec_start + len(stripped)
            current_chapter, current_clause = _extract_heading_info(
                stripped,
                current_chapter,
                current_clause,
            )
            sections.append(
                _Section(
                    text=stripped,
                    start=sec_start,
                    end=sec_end,
                    chapter=current_chapter,
                    clause=current_clause,
                )
            )

        if not sections:
            continue

        buffer_sections: list[_Section] = []
        buffer_len = 0

        for section in sections:
            if not buffer_sections:
                buffer_sections = [section]
                buffer_len = len(section.text)
            elif buffer_len + 2 + len(section.text) <= size:
                buffer_sections.append(section)
                buffer_len += 2 + len(section.text)
            else:
                flushed, chunk_index = _flush_sections(
                    buffer_sections, base_meta, page_spans, size, overlap, chunk_index
                )
                result.extend(flushed)
                buffer_sections = [section]
                buffer_len = len(section.text)

        flushed, chunk_index = _flush_sections(
            buffer_sections, base_meta, page_spans, size, overlap, chunk_index
        )
        result.extend(flushed)

    return result
