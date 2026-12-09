from dataclasses import dataclass

from src.config import settings
from src.ingestion.indexer import get_openai_client
from src.llm.prompts import SYSTEM_PROMPT, build_user_prompt
from src.retrieval.search import SearchResult, hybrid_search


@dataclass
class ConsultationAnswer:
    """Structured answer returned by the consultant."""

    answer: str
    sources: list[SearchResult]


def ask_consultant(
    question: str,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> ConsultationAnswer:
    """Retrieve relevant chunks and generate a grounded answer via LM Studio."""
    results = hybrid_search(query=question, top_k=top_k, source_filter=source_filter)

    if not results:
        return ConsultationAnswer(
            answer="В базе знаний пока нет документов или не найдено подходящих фрагментов.",
            sources=[],
        )

    context_blocks = []
    for idx, res in enumerate(results, start=1):
        source = res.metadata.get("source", "Неизвестный документ")
        page = res.metadata.get("page", "?")
        context_blocks.append(f"[{idx}] Источник: {source}, стр. {page}\n{res.text}")

    user_prompt = build_user_prompt(question=question, context_blocks=context_blocks)
    client = get_openai_client()

    response = client.chat.completions.create(
        model=settings.llm_model,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.1,
    )

    answer_text = response.choices[0].message.content or ""
    return ConsultationAnswer(answer=answer_text.strip(), sources=results)
