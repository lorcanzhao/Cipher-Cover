"""Rank policy and manual sections for a single claim."""

import logging
import re
from collections import Counter, defaultdict
from math import log1p
from typing import Literal, TypedDict, get_args

import httpx

from backend import retrieval_models
from backend.sections import FILES, Section, sections

Topic = Literal[
    "add_ons",
    "cash",
    "conflicting_evidence",
    "electronics",
    "meals_without_receipts",
    "medical_evidence",
    "payout_limits",
    "repeat_claims",
    "waiting_period",
]
TOPICS = frozenset(get_args(Topic))
BENEFITS = {
    "trip_cancellation": 2,
    "trip_interruption": 2,
    "trip_delay": 3,
    "baggage_delay": 4,
    "baggage": 5,
    "passport": 6,
    "emergency_medical": 7,
}
CANDIDATES = 8
RETURNED = 3
RRF_CONSTANT = 60
WORDS = re.compile(r"[a-z0-9]+")
TOPIC_TERMS = {"conflicting_evidence": "conflicting evidence story documents disagree"}
log = logging.getLogger(__name__)


class Reference(TypedDict):
    id: str
    source: str
    filename: str
    number: int
    title: str


class Rankings(TypedDict):
    bm25: list[str]
    embedding: list[str]
    fused: list[str]
    reranked: list[str] | None


class Suggestions(TypedDict):
    wording_version: str
    query: str
    required: list[Reference]
    candidates: list[Reference]
    retrieval: Literal["hybrid", "bm25"]
    reranker: str | None
    rankings: Rankings


def query_for(
    claim_type: str, topics: list[Topic], *, expand_topics: bool = True
) -> str:
    """Build a query entirely from known insurance categories."""
    benefit = claim_type if claim_type in BENEFITS else "travel_insurance"
    terms = TOPIC_TERMS if expand_topics else {}
    words = [terms.get(topic, topic) for topic in sorted(set(topics) & TOPICS)]
    return " ".join([benefit, *words]).replace("_", " ")


def bm25(query: str, chunks: list[Section]) -> list[str]:
    """Rank sections by BM25, with an extra occurrence of each heading."""
    if not chunks:
        return []
    counts = {
        s["id"]: Counter(WORDS.findall(f"{s['title']} {s['text']}".lower()))
        for s in chunks
    }
    lengths = {key: words.total() for key, words in counts.items()}
    average_length = sum(lengths.values()) / len(chunks)
    scores: defaultdict[str, float] = defaultdict(float)
    for term in dict.fromkeys(WORDS.findall(query)):
        hits = {key: counts[key][term] for key in counts if counts[key][term]}
        idf = log1p((len(chunks) - len(hits) + 0.5) / (len(hits) + 0.5))
        for key, frequency in hits.items():
            normalization = 1.2 * (0.25 + 0.75 * lengths[key] / average_length)
            scores[key] += idf * frequency * 2.2 / (frequency + normalization)
    return sorted(scores, key=lambda key: (-scores[key], key))


def semantic(model: str, query: str, chunks: list[Section]) -> list[str]:
    """Rank sections by cosine similarity between unit embeddings."""
    vectors = retrieval_models.embeddings(model, tuple(s["text"] for s in chunks))
    (needle,) = retrieval_models.embeddings(model, (query,))
    scores = {
        s["id"]: sum(a * b for a, b in zip(needle, vector, strict=True))
        for s, vector in zip(chunks, vectors, strict=True)
    }
    return sorted(scores, key=lambda key: (-scores[key], key))


def fuse(*rankings: list[str]) -> list[str]:
    """Combine independent ranked lists using reciprocal rank fusion."""
    scores: defaultdict[str, float] = defaultdict(float)
    for ranking in rankings:
        for position, section_id in enumerate(ranking[:CANDIDATES], 1):
            scores[section_id] += 1 / (RRF_CONSTANT + position)
    return sorted(scores, key=lambda key: (-scores[key], key))


def suggest(
    claim_type: str,
    topics: list[Topic],
    wording_version: str,
    *,
    expand_topics: bool = True,
) -> Suggestions:
    """Return required sections and ranked candidates, with no rule text."""
    chunks = sections("wording") + sections("manual")
    by_id = {s["id"]: s for s in chunks}
    required = ["wording-9", "manual-5"]
    if benefit := BENEFITS.get(claim_type):
        required.insert(0, f"wording-{benefit}")
    if "repeat_claims" in topics:
        required.append("manual-9")
    query = query_for(claim_type, topics, expand_topics=expand_topics)
    optional = [s for s in chunks if s["id"] not in required]
    lexical = bm25(query, optional)
    dense: list[str] = []
    embedding_model, rerank_model = retrieval_models.configured()
    if embedding_model:
        try:
            # Embed the whole corpus so its cache is shared across claim types.
            dense = [
                key
                for key in semantic(embedding_model, query, chunks)
                if key not in required
            ]
        except (httpx.HTTPError, ValueError):
            log.warning("Section embeddings unavailable. Using BM25.")
    fused = fuse(lexical, dense)[:CANDIDATES]
    ranked = fused[:RETURNED]
    used_reranker = False
    if rerank_model and fused:
        try:
            order = retrieval_models.rerank(
                rerank_model, query, tuple(by_id[k]["text"] for k in fused), len(ranked)
            )
            ranked = [fused[i] for i in order]
            used_reranker = True
        except (httpx.HTTPError, ValueError):
            log.warning("Section reranker unavailable. Using the retrieval order.")
    return {
        "wording_version": wording_version,
        "query": query,
        "required": [entry(by_id[k]) for k in required if k in by_id],
        "candidates": [entry(by_id[k]) for k in ranked],
        "retrieval": "hybrid" if dense else "bm25",
        "reranker": rerank_model if used_reranker else None,
        "rankings": {
            "bm25": lexical[:RETURNED],
            "embedding": dense[:RETURNED],
            "fused": fused[:RETURNED],
            "reranked": ranked if used_reranker else None,
        },
    }


def entry(section: Section) -> Reference:
    """Return the metadata needed to read and cite a result."""
    source = section["id"].split("-", 1)[0]
    return {
        "id": section["id"],
        "source": source,
        "filename": FILES[source],
        "number": section["number"],
        "title": section["title"],
    }
