import re
from collections.abc import Iterator
from dataclasses import dataclass

from src.config import settings
from src.ingestion.indexer import get_openai_client
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from src.retrieval.search import SearchResult, hybrid_search

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)


@dataclass
class ConsultationAnswer:
    """Structured answer returned by the consultant."""

    answer: str
    sources: list[SearchResult]


def strip_thinking(text: str) -> str:
    """Remove <think>...</think> reasoning blocks emitted by reasoning models."""
    return _THINK_BLOCK_RE.sub("", text).strip()


def build_search_query(question: str, history: list[dict[str, str]] | None = None) -> str:
    """Combine the current question with the previous user question for follow-up retrieval."""
    if not history:
        return question

    prev_user_msgs = [m["content"] for m in history if m.get("role") == "user" and m.get("content")]
    if not prev_user_msgs:
        return question

    return f"{prev_user_msgs[-1]} {question}"


def _prepare_messages(
    question: str,
    history: list[dict[str, str]] | None = None,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> tuple[list[dict[str, str]], list[SearchResult]]:
    """Retrieve context and build chat messages including recent conversation history."""
    search_query = build_search_query(question, history)
    results = hybrid_search(query=search_query, top_k=top_k, source_filter=source_filter)

    if not results:
        return [], []

    context_blocks = []
    for idx, res in enumerate(results, start=1):
        source = res.metadata.get("source", "Неизвестный документ")
        page = res.metadata.get("page", "?")
        context_blocks.append(f"[{idx}] Источник: {source}, стр. {page}\n{res.text}")

    user_prompt = build_user_prompt(question=question, context_blocks=context_blocks)
    messages: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]

    if history:
        for msg in history[-4:]:
            role = msg.get("role")
            content = msg.get("content", "")
            if role in {"user", "assistant"} and content:
                messages.append({"role": role, "content": content})

    messages.append({"role": "user", "content": user_prompt})
    return messages, results


def ask_consultant(
    question: str,
    history: list[dict[str, str]] | None = None,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> ConsultationAnswer:
    """Retrieve relevant chunks and generate a grounded answer via LM Studio."""
    messages, results = _prepare_messages(
        question=question,
        history=history,
        top_k=top_k,
        source_filter=source_filter,
    )

    if not results:
        return ConsultationAnswer(
            answer="В базе знаний пока нет документов или не найдено подходящих фрагментов.",
            sources=[],
        )

    client = get_openai_client()
    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.1,
    )

    answer_text = strip_thinking(response.choices[0].message.content or "")
    return ConsultationAnswer(answer=answer_text, sources=results)


def stream_consultant(
    question: str,
    history: list[dict[str, str]] | None = None,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> tuple[Iterator[str], list[SearchResult]]:
    """Retrieve relevant chunks and stream the answer tokens while stripping <think> blocks."""
    messages, results = _prepare_messages(
        question=question,
        history=history,
        top_k=top_k,
        source_filter=source_filter,
    )

    if not results:
        def _empty_stream() -> Iterator[str]:
            yield "В базе знаний пока нет документов или не найдено подходящих фрагментов."

        return _empty_stream(), []

    client = get_openai_client()
    stream = client.chat.completions.create(
        model=settings.llm_model,
        messages=messages,  # type: ignore[arg-type]
        temperature=0.1,
        stream=True,
    )

    def _token_generator() -> Iterator[str]:
        in_think = False
        buffer = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            if not delta:
                continue
            buffer += delta

            while buffer:
                if in_think:
                    end_idx = buffer.find("</think>")
                    if end_idx == -1:
                        if len(buffer) > 8:
                            buffer = buffer[-8:]
                        break
                    buffer = buffer[end_idx + len("</think>") :].lstrip()
                    in_think = False
                else:
                    start_idx = buffer.find("<think>")
                    if start_idx == -1:
                        safe_len = len(buffer)
                        for tag_prefix_len in range(min(6, len(buffer)), 0, -1):
                            if "<think>".startswith(buffer[-tag_prefix_len:]):
                                safe_len = len(buffer) - tag_prefix_len
                                break
                        if safe_len > 0:
                            yield buffer[:safe_len]
                            buffer = buffer[safe_len:]
                        break
                    if start_idx > 0:
                        yield buffer[:start_idx]
                    buffer = buffer[start_idx + len("<think>") :]
                    in_think = True

        if buffer and not in_think:
            yield buffer

    return _token_generator(), results
