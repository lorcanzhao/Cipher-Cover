"""OpenRouter embeddings for rule text and cross-encoder reranking."""

import os
from functools import lru_cache
from math import hypot
from typing import Any

import httpx
from pydantic import BaseModel, FiniteFloat, TypeAdapter

BASE_URL = "https://openrouter.ai/api/v1"
EMBEDDING_MODEL = "openai/text-embedding-3-small"
RERANK_MODEL = "cohere/rerank-v3.5"
Vector = tuple[float, ...]


class Embedding(BaseModel):
    index: int
    embedding: tuple[FiniteFloat, ...]


class RerankResult(BaseModel):
    index: int
    relevance_score: FiniteFloat


def configured() -> tuple[str, str]:
    """Return the enabled retrieval models, empty for local-only operation."""
    if os.getenv("AGENT_STUB") == "1" or not os.getenv("OPENROUTER_API_KEY"):
        return "", ""
    return (
        os.getenv("RAG_EMBEDDING_MODEL", EMBEDDING_MODEL),
        os.getenv("RAG_RERANK_MODEL", RERANK_MODEL),
    )


def post(path: str, body: dict[str, Any]) -> dict[str, Any]:
    """Send rule text and controlled search terms to OpenRouter."""
    response = httpx.post(
        f"{BASE_URL}/{path}",
        headers={"Authorization": f"Bearer {os.environ['OPENROUTER_API_KEY']}"},
        json=body,
        timeout=5.0,
    )
    response.raise_for_status()
    return TypeAdapter(dict[str, Any]).validate_json(response.content)


@lru_cache(maxsize=64)
def embeddings(model: str, texts: tuple[str, ...]) -> tuple[Vector, ...]:
    """Return unit vectors in input order, cached by model and input text."""
    payload = post("embeddings", {"model": model, "input": texts})
    rows = TypeAdapter(list[Embedding]).validate_python(payload.get("data"))
    ordered = sorted(rows, key=lambda row: row.index)
    if [r.index for r in ordered] != list(range(len(texts))):
        raise ValueError("Embedding response does not match the inputs.")
    return tuple(normalized(row.embedding) for row in ordered)


def normalized(vector: Vector) -> Vector:
    length = hypot(*vector)
    if not length:
        raise ValueError("Embedding response contained a zero vector.")
    return tuple(value / length for value in vector)


@lru_cache(maxsize=64)
def rerank(
    model: str, query: str, documents: tuple[str, ...], limit: int
) -> tuple[int, ...]:
    """Return candidate positions in descending cross-encoder score order."""
    payload = post(
        "rerank",
        {"model": model, "query": query, "documents": documents, "top_n": limit},
    )
    rows = TypeAdapter(list[RerankResult]).validate_python(payload.get("results"))
    indices = tuple(r.index for r in sorted(rows, key=lambda r: -r.relevance_score))
    if (
        len(set(indices)) != limit
        or len(indices) != limit
        or any(index not in range(len(documents)) for index in indices)
    ):
        raise ValueError("Rerank response does not match the candidates.")
    return indices
