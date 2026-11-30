from hashlib import sha256

import httpx

from backend import db, retrieval_models, runs, seed, store
from backend.tests import sessions

client = sessions.client()


def test_list_sections():
    wording = client.get("/api/documents/wording/sections").json()
    manual = client.get("/api/documents/manual/sections").json()
    assert len(wording) == 12
    assert len(manual) == 14
    assert wording[4]["id"] == "wording-5"
    assert wording[4]["title"] == "Baggage and Personal Effects"
    assert all(s["characters"] > 0 for s in wording + manual)
    assert client.get("/api/documents/evals/sections").status_code == 404


def test_read_one_section_records_the_read():
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    response = client.get(
        "/api/documents/manual/sections/9",
        params={"run_id": run_id},
        headers=sessions.claim_agent(run_id),
    ).json()
    assert response["id"] == "manual-9"
    assert response["text"].startswith("## 9. Repeat claims")
    assert response["filename"] == "claims_manual.md"
    assert response["sha256"] == sha256(response["text"].encode("utf-8")).hexdigest()
    assert "## 10." not in response["text"]
    with db.connect() as conn:
        reads = conn.execute("SELECT section_id FROM section_reads").fetchall()
    assert [r["section_id"] for r in reads] == ["manual-9"]


def test_read_needs_a_live_claim_run():
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    runs.finish(run_id, "CLM-1001", "Stopped.")
    agent = sessions.claim_agent(run_id)
    params = {"run_id": run_id}
    path = "/api/documents/manual/sections/9"
    assert client.get(path, params=params, headers=agent).status_code == 409
    missing = "/api/documents/manual/sections/15"
    assert client.get(missing, params=params, headers=agent).status_code == 404


def test_a_person_cannot_read_on_a_run():
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    path = "/api/documents/manual/sections/9"
    assert client.get(path, params={"run_id": run_id}).status_code == 403


def test_search_recommends_and_only_the_text_read_counts_as_evidence(
    tmp_path, monkeypatch
):
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    headers = sessions.claim_agent(run_id)
    found = client.post(
        f"/api/runs/{run_id}/sections/search",
        json={"topics": ["meals_without_receipts", "repeat_claims"]},
        headers=headers,
    )
    assert found.status_code == 200
    result = found.json()
    assert result["wording_version"]
    assert result["retrieval"] == "bm25"
    assert [s["id"] for s in result["required"]] == [
        "wording-3",
        "wording-9",
        "manual-5",
        "manual-9",
    ]
    assert result["candidates"][0] == {
        "id": "manual-10",
        "source": "manual",
        "filename": "claims_manual.md",
        "number": 10,
        "title": "Meals without receipts",
    }
    with db.connect() as conn:
        assert store.read_sections(conn, run_id) == []
    decision = {
        "run_id": run_id,
        "decision": "refer",
        "payout": 0,
        "reason": "Needs a missing document.",
        "sections": ["manual-10"],
        "model": "stub",
    }
    path = "/api/claims/CLM-1001/decision"
    assert client.post(path, json=decision, headers=headers).status_code == 409
    read = client.get(
        "/api/documents/manual/sections/10",
        params={"run_id": run_id},
        headers=headers,
    )
    assert read.status_code == 200
    original = seed.data_dir() / "claims_manual.md"
    changed = original.read_text(encoding="utf-8").replace(
        "## 10. Meals without receipts",
        "## 10. Meals without receipts\n\nRevised text.",
    )
    (tmp_path / original.name).write_text(changed, encoding="utf-8")
    monkeypatch.setenv("DATA_DIR", str(tmp_path))
    assert client.post(path, json=decision, headers=headers).status_code == 200
    claim = client.get("/api/claims/CLM-1001").json()
    assert claim["decisions"][0]["evidence"] == [read.json()]
    assert (
        client.get("/api/claims/CLM-1001", headers=headers).json()["decisions"][0][
            "evidence"
        ]
        == []
    )


def test_search_requires_own_live_run_and_known_topics():
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    other = runs.begin("CLM-1002", sessions.TENANT)
    path = f"/api/runs/{run_id}/sections/search"
    headers = sessions.claim_agent(run_id)
    assert client.post(path, json={"topics": []}).status_code == 403
    assert (
        client.post(
            f"/api/runs/{other}/sections/search", json={"topics": []}, headers=headers
        ).status_code
        == 403
    )
    assert (
        client.post(path, json={"topics": ["unknown"]}, headers=headers).status_code
        == 422
    )
    runs.finish(run_id, "CLM-1001", "Stopped.")
    assert client.post(path, json={"topics": []}, headers=headers).status_code == 401
    assert (
        client.post(
            path, json={"topics": []}, headers=sessions.claim_agent(run_id)
        ).status_code
        == 409
    )


def test_search_combines_embeddings_and_bm25_then_uses_reranker(monkeypatch):
    monkeypatch.setenv("OPENROUTER_API_KEY", "test-only")
    monkeypatch.setenv("AGENT_STUB", "0")
    monkeypatch.setenv("RAG_EMBEDDING_MODEL", "test-embedding")
    monkeypatch.setenv("RAG_RERANK_MODEL", "test-reranker")
    calls = []

    def post(url, *, headers, json, timeout):
        assert headers["Authorization"] == "Bearer test-only"
        assert timeout > 0
        calls.append(url.rsplit("/", 1)[-1])
        if "input" in json:
            rows = [
                {
                    "index": i,
                    "embedding": [1, 0] if "12. Definitions" in text else [0, 1],
                }
                for i, text in enumerate(json["input"])
            ]
            if len(rows) == 1:
                assert json["input"] == ("trip delay meals without receipts",)
                rows[0]["embedding"] = [1, 0]
            payload = {"data": list(reversed(rows))}
        else:
            documents = json["documents"]
            assert any("Meals without receipts" in text for text in documents)
            dense = next(
                i for i, text in enumerate(documents) if "12. Definitions" in text
            )
            others = [i for i in range(len(documents)) if i != dense]
            order = [dense, *others][: json["top_n"]]
            payload = {
                "results": [
                    {"index": i, "relevance_score": 1 / (rank + 1)}
                    for rank, i in enumerate(order)
                ]
            }
        return httpx.Response(200, json=payload, request=httpx.Request("POST", url))

    monkeypatch.setattr(retrieval_models.httpx, "post", post)
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    args = {
        "json": {"topics": ["meals_without_receipts"]},
        "headers": sessions.claim_agent(run_id),
    }
    path = f"/api/runs/{run_id}/sections/search"
    result = client.post(path, **args).json()
    assert result["retrieval"] == "hybrid"
    assert result["reranker"] == "test-reranker"
    assert result["query"] == "trip delay meals without receipts"
    assert result["rankings"]["bm25"][0] == "manual-10"
    assert result["rankings"]["embedding"][0] == "wording-12"
    assert result["rankings"]["fused"]
    assert result["rankings"]["reranked"][0] == "wording-12"
    assert result["candidates"][0]["id"] == "wording-12"
    assert result["required"][0]["id"] == "wording-3"
    assert client.post(path, **args).json() == result
    assert calls == ["embeddings", "embeddings", "rerank"]


def test_search_falls_back_when_retrieval_providers_are_unavailable(monkeypatch):
    monkeypatch.setattr(
        retrieval_models, "configured", lambda: ("unavailable", "unavailable")
    )

    def unavailable(*_):
        raise httpx.ConnectError("Offline.")

    monkeypatch.setattr(retrieval_models, "post", unavailable)
    run_id = runs.begin("CLM-1001", sessions.TENANT)
    response = client.post(
        f"/api/runs/{run_id}/sections/search",
        json={"topics": ["meals_without_receipts"]},
        headers=sessions.claim_agent(run_id),
    )
    assert response.status_code == 200
    assert response.json()["retrieval"] == "bm25"
    assert response.json()["reranker"] is None
    assert response.json()["rankings"]["embedding"] == []
    assert response.json()["rankings"]["reranked"] is None
    assert response.json()["candidates"][0]["id"] == "manual-10"
