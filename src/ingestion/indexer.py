import uuid
from functools import lru_cache
from pathlib import Path

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from src.config import settings
from src.ingestion.chunker import DocumentChunk, chunk_pages
from src.ingestion.loader import load_directory


@lru_cache(maxsize=1)
def get_openai_client() -> OpenAI:
    """Create a cached OpenAI-compatible client pointing to LM Studio."""
    return OpenAI(
        base_url=settings.lm_studio_base_url,
        api_key=settings.lm_studio_api_key,
    )


@lru_cache(maxsize=1)
def get_qdrant_client() -> QdrantClient:
    """Create a cached local Qdrant client to avoid file lock conflicts."""
    settings.qdrant_path.mkdir(parents=True, exist_ok=True)
    return QdrantClient(path=str(settings.qdrant_path))


def embed_texts(texts: list[str], client: OpenAI | None = None, batch_size: int = 32) -> list[list[float]]:
    """Generate embeddings for a list of texts using LM Studio."""
    if not texts:
        return []
    ai_client = client or get_openai_client()
    embeddings: list[list[float]] = []

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        response = ai_client.embeddings.create(
            model=settings.embedding_model,
            input=batch,
        )
        embeddings.extend(item.embedding for item in response.data)

    return embeddings


def index_chunks(
    chunks: list[DocumentChunk],
    recreate: bool = False,
    qdrant: QdrantClient | None = None,
    ai_client: OpenAI | None = None,
) -> int:
    """Embed chunks and store them in Qdrant. Returns number of indexed chunks."""
    if not chunks:
        return 0

    client = qdrant or get_qdrant_client()
    texts = [c.text for c in chunks]
    vectors = embed_texts(texts, client=ai_client)
    vector_size = len(vectors[0])

    collection_name = settings.qdrant_collection
    exists = client.collection_exists(collection_name)

    if recreate and exists:
        client.delete_collection(collection_name)
        exists = False

    if not exists:
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=vector_size, distance=Distance.COSINE),
        )

    points = [
        PointStruct(
            id=str(uuid.uuid4()),
            vector=vector,
            payload={"text": chunk.text, **chunk.metadata},
        )
        for chunk, vector in zip(chunks, vectors, strict=True)
    ]

    client.upsert(collection_name=collection_name, points=points)

    from src.retrieval.search import invalidate_bm25_cache

    invalidate_bm25_cache()
    return len(points)


def ingest_directory(directory: Path | None = None, recreate: bool = False) -> int:
    """Load, chunk, and index all supported documents from a directory."""
    target_dir = directory or settings.raw_data_dir
    pages = load_directory(target_dir)
    if not pages:
        return 0
    chunks = chunk_pages(pages)
    return index_chunks(chunks, recreate=recreate)
