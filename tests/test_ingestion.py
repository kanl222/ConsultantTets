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


def test_chunk_pages_splits_markdown_headings_and_lowercase_list_items() -> None:
    text = (
        "# Глава 1. Общие положения\n"
        "Вводный абзац с достаточно длинным описанием сферы применения.\n"
        "## 1. Пункт первый\n"
        "1. первый пункт со строчной буквы и достаточно длинным описанием правил.\n"
        "2) второй пункт со скобкой и строчной буквой, описывающий порядок действий.\n"
        "3\\. третий пункт с экранированной точкой и подробным содержанием."
    )
    pages = [DocumentPage(text=text, metadata={"source": "guide.md", "page": 1})]

    chunks = chunk_pages(pages, chunk_size=90, chunk_overlap=10)

    assert len(chunks) >= 4
    assert chunks[0].metadata["chapter"] == "Глава 1. Общие положения"
    assert "clause" not in chunks[0].metadata
    assert any(c.metadata.get("clause") == "1. Пункт первый" for c in chunks)
    assert any("1." in (c.metadata.get("clause") or "") for c in chunks)
    assert any("2)" in (c.metadata.get("clause") or "") for c in chunks)
    assert any("3." in (c.metadata.get("clause") or "") for c in chunks)
    assert all(c.metadata.get("chapter") == "Глава 1. Общие положения" for c in chunks)


def test_chunk_pages_merges_across_page_boundaries_for_same_document() -> None:
    pages = [
        DocumentPage(
            text="Глава 1. Порядок работы\nНачало текста первой главы на первой странице",
            metadata={"source": "order.pdf", "file_path": "/docs/order.pdf", "page": 1, "total_pages": 2},
        ),
        DocumentPage(
            text="и продолжение первой главы на второй странице.\n\nГлава 2. Заключение\nИтоговый текст.",
            metadata={"source": "order.pdf", "file_path": "/docs/order.pdf", "page": 2, "total_pages": 2},
        ),
        DocumentPage(
            text="Другой документ с первой страницы.",
            metadata={"source": "other.pdf", "file_path": "/docs/other.pdf", "page": 1, "total_pages": 1},
        ),
    ]

    chunks = chunk_pages(pages, chunk_size=140, chunk_overlap=20)

    assert len(chunks) == 3
    assert "Начало текста первой главы" in chunks[0].text
    assert "продолжение первой главы на второй странице." in chunks[0].text
    assert chunks[0].metadata["page"] == "1-2"
    assert chunks[0].metadata["chapter"] == "Глава 1. Порядок работы"

    assert chunks[1].text.startswith("Глава 2. Заключение")
    assert chunks[1].metadata["page"] == 2
    assert chunks[1].metadata["chapter"] == "Глава 2. Заключение"

    assert chunks[2].metadata["source"] == "other.pdf"
    assert chunks[2].metadata["page"] == 1


def test_chunk_pages_extracts_chapter_and_clause_metadata_and_ignores_fragment_markers() -> None:
    text = (
        "# Сводный справочник\n\n"
        "## 1. Программа БСК\n\n"
        "#### Фрагмент 3\n\n"
        "Статья 5. Льготное обеспечение.\n"
        + ("Пациент имеет право на получение препаратов. " * 10)
    )
    pages = [DocumentPage(text=text, metadata={"source": "bsk.md", "page": 1})]

    chunks = chunk_pages(pages, chunk_size=200, chunk_overlap=30)

    assert len(chunks) >= 2
    article_chunks = [c for c in chunks if c.metadata.get("clause") == "Статья 5. Льготное обеспечение."]
    assert len(article_chunks) >= 2
    assert all(c.metadata.get("chapter") == "1. Программа БСК" for c in article_chunks)
    assert all("Фрагмент" not in (c.metadata.get("chapter") or "") for c in chunks)
