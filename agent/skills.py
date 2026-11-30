"""Small, versioned operating guides for the claim agent."""

from pathlib import Path
from typing import NamedTuple

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import tool

GUIDES = Path(__file__).with_name("skill_guides")


class Skill(NamedTuple):
    version: str
    summary: str


REGISTRY = {
    "document_check": Skill("1.0", "Check required, present and missing documents."),
    "coverage_review": Skill("1.0", "Check the plan, dates, waiting period and cause."),
    "exclusion_check": Skill(
        "1.0", "Check the applicable general and benefit exclusions."
    ),
    "payout_calculation": Skill("1.0", "Prepare eligible items for calculate_payout."),
}

CLAIM_TYPES = frozenset(
    {
        "trip_cancellation",
        "trip_interruption",
        "trip_delay",
        "baggage_delay",
        "baggage",
        "passport",
        "emergency_medical",
    }
)
REVIEW_ORDER = ("document_check", "coverage_review", "exclusion_check")
EXCLUSIONS_FIRST = ("exclusion_check", "document_check", "coverage_review")


def select(claim_type: str, stage: str) -> tuple[str, ...]:
    """Find guides for the stage, ordering them by the claim's review priority."""
    if claim_type not in CLAIM_TYPES:
        return ()
    order = EXCLUSIONS_FIRST if claim_type == "baggage" else REVIEW_ORDER
    return {
        "documents": ("document_check",),
        "coverage": order,
        "decision": (*order, "payout_calculation"),
    }.get(stage, ())


@tool
def load_skill(skill_id: str, config: RunnableConfig) -> dict[str, str]:
    """Read a guide from the available skill summaries before executing its checks."""
    allowed = config.get("configurable", {}).get("available_skills", ())
    if skill_id not in REGISTRY or skill_id not in allowed:
        return {"error": "Choose a skill ID listed as available in the task context."}
    skill = REGISTRY[skill_id]
    return {
        "id": skill_id,
        "version": skill.version,
        "instructions": (GUIDES / f"{skill_id}.md").read_text(encoding="utf-8"),
    }
