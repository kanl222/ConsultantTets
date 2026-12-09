import json
from pathlib import Path

from src.ingestion.chunker import chunk_pages
from src.ingestion.loader import DocumentPage, load_directory, load_document


def test_load_text_document(tmp_path: Path) -> None:
    sample = tmp_path / "prikaz_10.txt"
    sample.write_text("Приказ № 10\n\nСтатья 1. Общие положения.", encoding="utf-8")

    pages = load_document(sample)
    assert len(pages) == 1
    assert pages[0].metadata["source"] == "prikaz_10.txt"
    assert pages[0].metadata["page"] == 1
    assert "Статья 1" in pages[0].text


def test_chunk_pages_respects_structure_and_size() -> None:
    text = (
        "Статья 1. Основные понятия.\n"
        "Настоящий порядок определяет правила работы.\n\n"
        "Статья 2. Требования безопасности.\n"
        + ("Работник обязан соблюдать инструкцию. " * 20)
    )
    pages = [DocumentPage(text=text, metadata={"source": "doc.pdf", "page": 3})]

    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=40)
    assert len(chunks) >= 2
    assert all(c.metadata["source"] == "doc.pdf" for c in chunks)
    assert all(c.metadata["page"] == 3 for c in chunks)
    assert [c.metadata["chunk_index"] for c in chunks] == list(range(len(chunks)))


def test_load_directory_enriches_from_manifest(tmp_path: Path) -> None:
    doc = tmp_path / "01_test.md"
    doc.write_text("Текст приказа.", encoding="utf-8")

    manifest = {
        "documents": [
            {
                "prepared_filename": "01_test.md",
                "title": "Приказ № 1",
                "date_and_number": "№ 1 от 01.01.2025",
                "scope": "Тест",
                "requires_consultant_review": True,
                "consultant_review_reason": "Требует проверки редакции",
            }
        ]
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")

    pages = load_directory(tmp_path)
    assert len(pages) == 1
    assert pages[0].metadata["title"] == "Приказ № 1"
    assert pages[0].metadata["date_and_number"] == "№ 1 от 01.01.2025"
    assert pages[0].metadata["requires_consultant_review"] is True
    assert pages[0].metadata["consultant_review_reason"] == "Требует проверки редакции"
