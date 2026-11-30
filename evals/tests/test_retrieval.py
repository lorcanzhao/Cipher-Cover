import pytest

from evals import retrieval


def test_conflict_rules_rank_first_for_report_disagreement():
    result = retrieval.evaluate("bm25")
    rows = {row["case_id"]: row for row in result["rows"]}
    baseline = retrieval.evaluate("bm25", expand_topics=False)
    before = {row["case_id"]: row for row in baseline["rows"]}
    for case in ("trip-delay-conflict", "medical-document-conflict"):
        assert "manual-8" not in before[case]["candidates"]
        assert rows[case]["candidates"][0] == "manual-8"
        assert rows[case]["ranking"]["recall_at_3"] == 1
    assert rows["baggage-repeat"]["ranking"] is None


def test_hybrid_requires_both_providers(monkeypatch):
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    with pytest.raises(ValueError, match="needs OpenRouter"):
        retrieval.evaluate("hybrid")


def test_hybrid_refuses_to_score_fallbacks(monkeypatch):
    def failed_pipeline(*args, **kwargs):
        return {"retrieval": "bm25", "reranker": None}

    monkeypatch.setattr(
        retrieval.retrieval_models, "configured", lambda: ("dense", "rerank")
    )
    monkeypatch.setattr(retrieval.retrieval, "suggest", failed_pipeline)
    with pytest.raises(ValueError, match="A provider fell back"):
        retrieval.evaluate("hybrid")
