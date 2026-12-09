from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import docx
import pymupdf


@dataclass
class DocumentPage:
    """Represents extracted text from a single page or logical unit of a document."""

    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


SUPPORTED_EXTENSIONS = {".pdf", ".docx", ".txt", ".md"}


def load_pdf(file_path: Path) -> list[DocumentPage]:
    """Extract text page by page from a PDF file."""
    pages: list[DocumentPage] = []
    with pymupdf.open(file_path) as doc:
        for page_num, page in enumerate(doc, start=1):
            text = page.get_text("text").strip()
            if text:
                pages.append(
                    DocumentPage(
                        text=text,
                        metadata={
                            "source": file_path.name,
                            "file_path": str(file_path),
                            "page": page_num,
                            "total_pages": len(doc),
                        },
                    )
                )
    return pages


def load_docx(file_path: Path) -> list[DocumentPage]:
    """Extract paragraphs and tables from a DOCX file."""
    doc = docx.Document(file_path)
    parts: list[str] = []

    for paragraph in doc.paragraphs:
        text = paragraph.text.strip()
        if text:
            parts.append(text)

    for table in doc.tables:
        for row in table.rows:
            cells = [cell.text.strip().replace("\n", " ") for cell in row.cells]
            row_text = " | ".join(c for c in cells if c)
            if row_text:
                parts.append(row_text)

    full_text = "\n".join(parts).strip()
    if not full_text:
        return []

    return [
        DocumentPage(
            text=full_text,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "page": 1,
                "total_pages": 1,
            },
        )
    ]


def load_text(file_path: Path) -> list[DocumentPage]:
    """Load plain text or Markdown file."""
    text = file_path.read_text(encoding="utf-8", errors="replace").strip()
    if not text:
        return []
    return [
        DocumentPage(
            text=text,
            metadata={
                "source": file_path.name,
                "file_path": str(file_path),
                "page": 1,
                "total_pages": 1,
            },
        )
    ]


def load_document(file_path: Path) -> list[DocumentPage]:
    """Load a single document based on its file extension."""
    ext = file_path.suffix.lower()
    if ext == ".pdf":
        return load_pdf(file_path)
    if ext == ".docx":
        return load_docx(file_path)
    if ext in {".txt", ".md"}:
        return load_text(file_path)
    raise ValueError(f"Unsupported file extension: {ext}")


def load_directory(directory: Path) -> list[DocumentPage]:
    """Recursively load all supported documents from a directory."""
    if not directory.exists():
        return []

    pages: list[DocumentPage] = []
    for path in sorted(directory.rglob("*")):
        if path.is_file() and path.suffix.lower() in SUPPORTED_EXTENSIONS:
            pages.extend(load_document(path))
    return pages
