# Локальный RAG-консультант по нормативным документам (`consultant-rag`)

Локальная RAG-система для поиска и ответов на вопросы по нормативным документам, приказам, распоряжениям и пользовательским инструкциям на базе **LM Studio** и локального хранилища **Qdrant**.

## Основные возможности

- **Поддержка форматов документов:** `.pdf` (`pymupdf`), `.docx` (`python-docx`, включая таблицы), `.txt` и `.md`.
- **Обогащение метаданными из манифеста:** при наличии `data/raw/manifest.json` документы автоматически получают дополнительные поля (`title`, `date_and_number`, `scope`, `requires_consultant_review`, `consultant_review_reason`).
- **Структурный чанкинг ([chunker.py](src/ingestion/chunker.py)):**
  - разбиение по нормативным и Markdown-границам (`Раздел`, `Глава`, `Статья`, `Приложение`, `Пункт`, заголовки `#`–`######`, нумерованные пункты и списки `1.`, `1)`, `1\.`);
  - склейка текста одного документа через границы страниц PDF (глава не обрывается на разрыве страницы);
  - сохранение метаданных `chapter`, `clause`, `chunk_index` и номера/диапазона страниц `page` (например, `3` или `"1-2"`).
- **Гибридный поиск ([search.py](src/retrieval/search.py)):**
  - векторный поиск в локальном Qdrant (косинусное сходство);
  - лемматизированный полнотекстовый поиск BM25 для русского языка (`pymorphy3` + `rank_bm25`) с кэшированием индекса в памяти;
  - объединение рангов через Reciprocal Rank Fusion (RRF), фильтрация по источнику (`source_filter`).
- **Генерация ответов ([client.py](src/llm/client.py), [prompts.py](src/llm/prompts.py)):**
  - обращение к локальному OpenAI-совместимому API LM Studio;
  - строгий системный промпт для ответов на русском языке строго по найденным фрагментам;
  - поддержка истории диалога и автоматическое удаление блоков `<think>...</think>` (в том числе при стриминге).
- **Два интерфейса:** веб-интерфейс на **Streamlit** ([ui/app.py](ui/app.py)) и REST API на **FastAPI** ([src/api/main.py](src/api/main.py)).

## Требования

- Python `>=3.11` (рекомендуется `3.12`, указан в [.python-version](.python-version))
- [uv](https://docs.astral.sh/uv/) (или `pip` / виртуальное окружение)
- Установленный и запущенный **LM Studio** с включённым локальным сервером (`http://localhost:1234/v1`) и загруженными моделями:
  - LLM-модель (по умолчанию `qwen2.5-7b-instruct`)
  - модель эмбеддингов (по умолчанию `text-embedding-bge-m3`)

## Установка и настройка

1. Установите зависимости:

   ```powershell
   uv sync
   ```

2. Создайте файл `.env` на основе [.env.example](.env.example):

   ```powershell
   Copy-Item .env.example .env
   ```

3. При необходимости скорректируйте переменные окружения в `.env` (читаются через [`Settings`](src/config.py)):

   | Переменная | По умолчанию | Назначение |
   |---|---|---|
   | `LM_STUDIO_BASE_URL` | `http://localhost:1234/v1` | URL OpenAI-совместимого API LM Studio |
   | `LM_STUDIO_API_KEY` | `lm-studio` | API-ключ для клиента OpenAI |
   | `LLM_MODEL` | `qwen2.5-7b-instruct` | Идентификатор чат-модели в LM Studio |
   | `EMBEDDING_MODEL` | `text-embedding-bge-m3` | Модель для генерации эмбеддингов |
   | `QDRANT_PATH` | `./storage/qdrant_db` | Путь к локальной БД Qdrant |
   | `QDRANT_COLLECTION` | `documents` | Имя коллекции в Qdrant |
   | `CHUNK_SIZE` | `1000` | Целевой размер чанка в символах |
   | `CHUNK_OVERLAP` | `150` | Перекрытие при разбиении длинных секций |
   | `TOP_K` | `5` | Количество фрагментов в контексте ответа |

4. Поместите документы (`.pdf`, `.docx`, `.txt`, `.md`) в каталог `data/raw/` или загрузите их через интерфейс Streamlit.

## Запуск

### Веб-интерфейс (Streamlit)

```powershell
uv run streamlit run ui/app.py
```

В боковой панели доступны загрузка документов в `data/raw/`, запуск индексации (включая опцию пересоздания индекса с нуля), фильтр поиска по конкретному документу и удаление документа из индекса.

### REST API (FastAPI)

```powershell
uv run uvicorn src.api.main:app --reload
```

Основные эндпоинты ([src/api/main.py](src/api/main.py)):

- `GET /health` — проверка состояния сервиса (`{"status": "ok"}`).
- `GET /documents` — список проиндексированных источников.
- `POST /ingest?recreate=false` — индексация всех документов из `data/raw/` (при `recreate=true` коллекция пересоздаётся).
- `POST /ask` — запрос к консультанту (`question`, опционально `history`, `top_k`, `source_filter`).
- `DELETE /documents/{source_name}` — удаление всех чанков указанного документа из индекса.

## Структура проекта

```text
.
├── data/
│   └── raw/                  # Исходные документы (.md, .pdf, .docx, .txt) и manifest.json
├── src/
│   ├── api/
│   │   └── main.py           # FastAPI-приложение и эндпоинты
│   ├── ingestion/
│   │   ├── loader.py         # Загрузка PDF/DOCX/TXT/MD и manifest.json
│   │   ├── chunker.py        # Структурный чанкинг с метаданными chapter/clause/page
│   │   └── indexer.py        # Генерация эмбеддингов и запись в Qdrant
│   ├── llm/
│   │   ├── client.py         # Подготовка контекста, запрос и стриминг ответа LM Studio
│   │   └── prompts.py        # Системный и пользовательский промпты
│   ├── retrieval/
│   │   └── search.py         # Гибридный поиск (Qdrant + BM25 + RRF)
│   └── config.py             # Конфигурация через pydantic-settings
├── storage/
│   └── qdrant_db/            # Локальное хранилище Qdrant
├── tests/                    # Юнит-тесты (pytest)
├── ui/
│   └── app.py                # Интерфейс Streamlit
├── .env.example              # Пример переменных окружения
└── pyproject.toml            # Зависимости и настройки pytest
```

## Тесты и проверка кода

```powershell
uv run pytest
uv run ruff check src tests ui
```
