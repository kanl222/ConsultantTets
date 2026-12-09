from fastapi import FastAPI
from pydantic import BaseModel, Field

from src.ingestion.indexer import ingest_directory
from src.llm.client import ask_consultant

app = FastAPI(title="Локальный RAG-консультант", version="0.1.0")


class AskRequest(BaseModel):
    question: str = Field(..., min_length=1)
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


@app.post("/ingest", response_model=IngestResponse)
def ingest(recreate: bool = False) -> IngestResponse:
    count = ingest_directory(recreate=recreate)
    return IngestResponse(indexed_chunks=count)


@app.post("/ask", response_model=AskResponse)
def ask(payload: AskRequest) -> AskResponse:
    result = ask_consultant(
        question=payload.question,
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
