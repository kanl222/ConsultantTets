import sys
from pathlib import Path

import streamlit as st
from openai import OpenAIError

# Ensure project root is on sys.path when launched via `streamlit run ui/app.py`
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from src.config import settings
from src.ingestion.indexer import ingest_directory
from src.llm.client import stream_consultant
from src.retrieval.search import delete_source, list_indexed_sources

st.set_page_config(page_title="Консультант по базе знаний", page_icon="📚", layout="wide")
st.title("📚 Локальный консультант по нормативным документам")

if "messages" not in st.session_state:
    st.session_state.messages = []

with st.sidebar:
    st.header("База знаний")
    uploaded_files = st.file_uploader(
        "Загрузить документы (PDF, DOCX, TXT, MD)",
        type=["pdf", "docx", "txt", "md"],
        accept_multiple_files=True,
    )

    if uploaded_files:
        settings.raw_data_dir.mkdir(parents=True, exist_ok=True)
        for uploaded in uploaded_files:
            dest = settings.raw_data_dir / uploaded.name
            dest.write_bytes(uploaded.getvalue())
        st.success(f"Сохранено файлов: {len(uploaded_files)}")

    recreate = st.checkbox("Пересоздать индекс с нуля", value=False)
    if st.button("🔄 Индексировать документы", use_container_width=True):
        with st.spinner("Индексация документов..."):
            try:
                count = ingest_directory(recreate=recreate)
                st.success(f"Проиндексировано фрагментов: {count}")
            except (OSError, ValueError, RuntimeError) as exc:
                st.error(f"Ошибка индексации: {exc}")

    st.divider()
    st.subheader("Фильтр и управление")
    indexed_sources = list_indexed_sources()
    selected_source = st.selectbox(
        "Искать по документу",
        options=["Все документы", *indexed_sources],
        index=0,
    )
    source_filter = None if selected_source == "Все документы" else selected_source

    if indexed_sources:
        st.caption(f"Документов в базе: {len(indexed_sources)}")
        if source_filter and st.button("🗑️ Удалить выбранный из индекса", use_container_width=True) and delete_source(source_filter):
            st.success(f"Удалён из индекса: {source_filter}")
            st.rerun()

    st.divider()
    if st.button("🧹 Очистить чат", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander("Источники"):
                for src in msg["sources"]:
                    st.markdown(f"**{src['source']}** (стр. {src['page']}, релевантность: {src['score']})")
                    st.caption(src["text"])

if question := st.chat_input("Задайте вопрос по документам..."):
    history_snapshot = [{"role": m["role"], "content": m["content"]} for m in st.session_state.messages]
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            with st.spinner("Поиск по базе знаний..."):
                token_stream, sources = stream_consultant(
                    question=question,
                    history=history_snapshot,
                    source_filter=source_filter,
                )
            answer_text = st.write_stream(token_stream)
            sources_data = [
                {
                    "source": s.metadata.get("source", "Неизвестный документ"),
                    "page": s.metadata.get("page", "?"),
                    "score": round(s.score, 4),
                    "text": s.text,
                }
                for s in sources
            ]
            if sources_data:
                with st.expander("Источники"):
                    for src in sources_data:
                        st.markdown(f"**{src['source']}** (стр. {src['page']}, релевантность: {src['score']})")
                        st.caption(src["text"])
            st.session_state.messages.append(
                {"role": "assistant", "content": str(answer_text), "sources": sources_data}
            )
        except (OpenAIError, ConnectionError, TimeoutError, ValueError, RuntimeError) as exc:
            st.error(f"Ошибка при обращении к LM Studio: {exc}")
