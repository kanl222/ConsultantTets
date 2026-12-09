import re
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

import pymorphy3
from qdrant_client.models import FieldCondition, Filter, FilterSelector, MatchValue
from rank_bm25 import BM25Okapi

from src.config import settings
from src.ingestion.indexer import embed_texts, get_openai_client, get_qdrant_client

_TOKEN_RE = re.compile(r"[а-яА-ЯёЁa-zA-Z0-9]+")

# In-memory cache for BM25 index to avoid re-lemmatizing on every query
_BM25_CACHE: tuple[list[Any], BM25Okapi] | None = None


def invalidate_bm25_cache() -> None:
    """Clear the cached BM25 index (call after re-indexing documents)."""
    global _BM25_CACHE
    _BM25_CACHE = None


def _get_bm25_index(qdrant: Any, collection_name: str) -> tuple[list[Any], BM25Okapi]:
    """Return cached (all_points, BM25Okapi) or build it once from Qdrant."""
    global _BM25_CACHE
    if _BM25_CACHE is None:
        all_points, _ = qdrant.scroll(
            collection_name=collection_name,
            limit=10_000,
            with_payload=True,
            with_vectors=False,
        )
        corpus_tokens = [tokenize_ru((p.payload or {}).get("text", "")) for p in all_points]
        bm25 = BM25Okapi(corpus_tokens) if all_points else BM25Okapi([[""]])
        _BM25_CACHE = (all_points, bm25)
    return _BM25_CACHE


@lru_cache(maxsize=1)
def _get_morph() -> pymorphy3.MorphAnalyzer:
    return pymorphy3.MorphAnalyzer()


def tokenize_ru(text: str) -> list[str]:
    """Tokenize and lemmatize Russian/alphanumeric text for BM25."""
    morph = _get_morph()
    tokens = _TOKEN_RE.findall(text.lower())
    return [morph.parse(tok)[0].normal_form for tok in tokens]


@dataclass
class SearchResult:
    """A single retrieved document chunk with its score and metadata."""

    text: str
    score: float
    metadata: dict[str, Any]


def list_indexed_sources() -> list[str]:
    """Return sorted unique source filenames stored in Qdrant."""
    qdrant = get_qdrant_client()
    collection_name = settings.qdrant_collection
    if not qdrant.collection_exists(collection_name):
        return []

    all_points, _ = _get_bm25_index(qdrant, collection_name)
    sources = {str(p.payload["source"]) for p in all_points if p.payload and p.payload.get("source")}
    return sorted(sources)


def delete_source(source_name: str) -> bool:
    """Delete all chunks belonging to a given source document and clear BM25 cache."""
    qdrant = get_qdrant_client()
    collection_name = settings.qdrant_collection
    if not qdrant.collection_exists(collection_name):
        return False

    qdrant.delete(
        collection_name=collection_name,
        points_selector=FilterSelector(
            filter=Filter(must=[FieldCondition(key="source", match=MatchValue(value=source_name))])
        ),
    )
    invalidate_bm25_cache()
    return True


def hybrid_search(
    query: str,
    top_k: int | None = None,
    source_filter: str | None = None,
) -> list[SearchResult]:
    """Perform hybrid search combining Qdrant vector similarity and lemmatized BM25 via RRF."""
    k = top_k or settings.top_k
    qdrant = get_qdrant_client()
    collection_name = settings.qdrant_collection

    if not qdrant.collection_exists(collection_name):
        return []

    # 1. Vector search
    ai_client = get_openai_client()
    query_vector = embed_texts([query], client=ai_client)[0]
    qdrant_filter = (
        Filter(must=[FieldCondition(key="source", match=MatchValue(value=source_filter))])
        if source_filter
        else None
    )
    vector_hits = qdrant.query_points(
        collection_name=collection_name,
        query=query_vector,
        query_filter=qdrant_filter,
        limit=k * 3,
        with_payload=True,
    ).points

    # 2. Cached BM25 index
    all_points, bm25 = _get_bm25_index(qdrant, collection_name)
    if not all_points:
        return []

    query_tokens = tokenize_ru(query)
    bm25_scores = bm25.get_scores(query_tokens)

    if source_filter:
        valid_indices = [i for i, p in enumerate(all_points) if p.payload and p.payload.get("source") == source_filter]
        bm25_ranked = sorted(valid_indices, key=lambda i: bm25_scores[i], reverse=True)[: k * 3]
    else:
        bm25_ranked = sorted(range(len(all_points)), key=lambda i: bm25_scores[i], reverse=True)[: k * 3]

    # 3. Reciprocal Rank Fusion (RRF)
    rrf_k = 60
    fused_scores: dict[str, float] = {}
    payload_by_id: dict[str, dict[str, Any]] = {}

    for rank, hit in enumerate(vector_hits, start=1):
        pid = str(hit.id)
        fused_scores[pid] = fused_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        payload_by_id[pid] = dict(hit.payload or {})

    for rank, idx in enumerate(bm25_ranked, start=1):
        if bm25_scores[idx] <= 0:
            continue
        point = all_points[idx]
        pid = str(point.id)
        fused_scores[pid] = fused_scores.get(pid, 0.0) + 1.0 / (rrf_k + rank)
        payload_by_id[pid] = dict(point.payload or {})

    sorted_ids = sorted(fused_scores, key=lambda pid: fused_scores[pid], reverse=True)[:k]

    results: list[SearchResult] = []
    for pid in sorted_ids:
        payload = payload_by_id[pid]
        text = payload.pop("text", "")
        results.append(SearchResult(text=text, score=fused_scores[pid], metadata=payload))

    return results
