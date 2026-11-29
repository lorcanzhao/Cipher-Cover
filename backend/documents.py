"""Looking up the policy wording and the claims manual one section at a time."""

import json
from typing import Any

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from backend import auth, clock, db, retrieval, store
from backend.sections import sections, snapshot

router = APIRouter(prefix="/api")


class SectionSearch(BaseModel):
    topics: list[retrieval.Topic] = Field(max_length=len(retrieval.TOPICS))


@router.post("/runs/{run_id}/sections/search", operation_id="search_sections")
def search_sections(
    run_id: str, body: SectionSearch, who: auth.Who
) -> retrieval.Suggestions:
    """Find required and relevant sections for the caller's active claim run."""
    with db.connect() as conn:
        run = store.live_run(conn, run_id, who.tenant_id)
        claim = store.claim_row(conn, run["claim_id"], who.tenant_id)
        claim_type = json.loads(claim["data"])["claim_type"]
        company = db.reference(conn, "company", who.tenant_id)
    return retrieval.suggest(claim_type, body.topics, company["policy_wording_version"])


@router.get("/documents/{source}/sections", operation_id="list_sections")
def list_sections(source: str) -> list[dict[str, Any]]:
    """List the sections of the wording or the manual, with their sizes."""
    return [
        {
            "id": s["id"],
            "number": s["number"],
            "title": s["title"],
            "characters": len(s["text"]),
        }
        for s in sections(source)
    ]


@router.get("/documents/{source}/sections/{number}", operation_id="read_section")
def read_section(
    source: str, number: int, run_id: str, who: auth.Who
) -> dict[str, Any]:
    """Read one section, recorded on the claim run that read it."""
    found = [s for s in sections(source) if s["number"] == number]
    if not found:
        raise HTTPException(404, f"There is no section {number} in the {source}.")
    evidence = snapshot(source, found[0])
    with db.connect() as conn:
        store.live_run(conn, run_id, who.tenant_id)
        conn.execute(
            "INSERT INTO section_reads (run_id, section_id, created_at, tenant_id,"
            " evidence) VALUES (?, ?, ?, ?, ?)",
            (
                run_id,
                evidence["id"],
                clock.stamp(),
                who.tenant_id,
                json.dumps(evidence),
            ),
        )
    return dict(evidence)
