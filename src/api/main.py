from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.ingestion.indexer import ingest_directory
from src.llm.client import ask_consultant
from src.retrieval.search import delete_source, list_indexed_sources

app = FastAPI(title="Локальный RAG-консультант", version="0.1.0")


class ChatMessage(BaseModel):
    role: str
    content: str


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
    history: list[ChatMessage] | None = None
    top_k: int | None = Field(default=None, ge=1, le=20)
    source_filter: str | None = None


class SourceItem(BaseModel):
    source: str
    page: int | str
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[SourceItem]


class IngestResponse(BaseModel):
    indexed_chunks: int


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.get("/documents")
def list_documents() -> dict[str, list[str]]:
    return {"documents": list_indexed_sources()}


@app.delete("/documents/{source_name}")
def remove_document(source_name: str) -> dict[str, str]:
    if not delete_source(source_name):
        raise HTTPException(status_code=404, detail="Коллекция не найдена")
    return {"deleted": source_name}


@app.post("/ingest", response_model=IngestResponse)
def ingest(recreate: bool = False) -> IngestResponse:
    count = ingest_directory(recreate=recreate)
    return IngestResponse(indexed_chunks=count)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    history = [m.model_dump() for m in payload.history] if payload.history else None
    result = ask_consultant(
        question=payload.question,
        history=history,
        top_k=payload.top_k,
        source_filter=payload.source_filter,
    )
    sources = [
        SourceItem(
            source=str(s.metadata.get("source", "Неизвестный документ")),
            page=s.metadata.get("page", "?"),
            score=round(s.score, 4),
            text=s.text,
        )
        for s in result.sources
    ]
    return AskResponse(answer=result.answer, sources=sources)
