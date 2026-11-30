"""Measure section retrieval with fixed queries and independently marked sections."""

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import NamedTuple

from backend import retrieval, retrieval_models, seed
from evals.run import environment

VERSION = "1.0"
TOP_K = 3


class Case(NamedTuple):
    id: str
    claim_type: str
    topics: list[retrieval.Topic]
    expected: tuple[str, ...]


CASES = (
    Case(
        "trip-delay-conflict",
        "trip_delay",
        ["conflicting_evidence"],
        ("wording-3", "manual-8"),
    ),
    Case(
        "trip-delay-meals",
        "trip_delay",
        ["meals_without_receipts"],
        ("wording-3", "manual-10"),
    ),
    Case(
        "trip-delay-threshold",
        "trip_delay",
        ["waiting_period"],
        ("wording-1", "wording-3"),
    ),
    Case(
        "baggage-electronics",
        "baggage",
        ["add_ons", "electronics"],
        ("wording-5", "wording-8"),
    ),
    Case("baggage-repeat", "baggage", ["repeat_claims"], ("manual-9",)),
    Case(
        "medical-document-conflict",
        "emergency_medical",
        ["conflicting_evidence"],
        ("wording-7", "manual-8"),
    ),
    Case(
        "medical-interpretation",
        "emergency_medical",
        ["medical_evidence"],
        ("wording-7", "manual-7"),
    ),
)


def measure(case: Case, result: retrieval.Suggestions) -> dict[str, object]:
    """Score optional ranking separately from the fixed required sections."""
    required = [s["id"] for s in result["required"]]
    ranked = [s["id"] for s in result["candidates"][:TOP_K]]
    gold = set(case.expected)
    optional_gold = gold - set(required)
    hits = optional_gold & set(ranked)
    rr = next((1 / i for i, key in enumerate(ranked, 1) if key in hits), 0.0)
    return {
        "case_id": case.id,
        "topics": case.topics,
        "query": result["query"],
        "expected": case.expected,
        "required": required,
        "candidates": ranked,
        "rankings": result["rankings"],
        "required_gold_hits": len(gold & set(required)),
        "full_evidence_recall": len(gold & set(required + ranked)) / len(gold),
        "ranking": {
            "recall_at_3": len(hits) / len(optional_gold),
            "precision_at_3": len(hits) / TOP_K,
            "mrr_at_3": rr,
        }
        if optional_gold
        else None,
    }


def evaluate(mode: str, *, expand_topics: bool = True) -> dict[str, object]:
    """Run the real BM25 ranker or the configured external hybrid pipeline."""
    company = seed.load("company.json")
    version = company["policy_wording_version"]
    settings = (
        {"RAG_EMBEDDING_MODEL": "", "RAG_RERANK_MODEL": ""} if mode == "bm25" else {}
    )
    with environment(**settings):
        embedding, reranker = retrieval_models.configured()
        if mode == "hybrid" and not (embedding and reranker):
            raise ValueError(
                "Hybrid evaluation needs OpenRouter embeddings and reranking."
            )
        results = [
            retrieval.suggest(
                case.claim_type, case.topics, version, expand_topics=expand_topics
            )
            for case in CASES
        ]
    if mode == "hybrid" and any(
        r["retrieval"] != "hybrid" or not r["reranker"] for r in results
    ):
        raise ValueError(
            "A provider fell back during hybrid evaluation. Scores were discarded."
        )
    rows = [measure(case, result) for case, result in zip(CASES, results, strict=True)]
    ranks = [row["ranking"] for row in rows if isinstance(row["ranking"], dict)]
    return {
        "dataset_version": VERSION,
        "wording_version": version,
        "manual_version": company["claims_manual_version"],
        "mode": mode,
        "query_profile": "current" if expand_topics else "baseline",
        "embedding": embedding,
        "reranker": reranker,
        "cases": len(rows),
        "ranked_cases": len(ranks),
        "metrics": {
            key: round(mean(rank[key] for rank in ranks), 4) for key in ranks[0]
        }
        | {
            "full_evidence_recall": round(
                mean(float(row["full_evidence_recall"]) for row in rows), 4
            ),
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=("bm25", "hybrid"), default="bm25")
    parser.add_argument(
        "--query-profile", choices=("baseline", "current"), default="current"
    )
    parser.add_argument("--json", type=Path)
    args = parser.parse_args()
    try:
        text = json.dumps(
            evaluate(args.mode, expand_topics=args.query_profile == "current"), indent=2
        )
    except ValueError as error:
        parser.error(str(error))
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
