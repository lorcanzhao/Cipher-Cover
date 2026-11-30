"""Build the model's task view from the messages already saved by LangGraph."""

import json
import os
from typing import Any

from langchain_core.messages import AnyMessage, HumanMessage, ToolMessage

from agent import skills

PROFILES = ("baseline", "prompt", "skills")
TASK_CONTEXT_CHARS = 2400
READ_RESULTS = frozenset(
    {
        "get_claim",
        "get_policy",
        "get_customer_history",
        "list_sections",
        "search_sections",
        "read_section",
        "load_skill",
    }
)


def profile() -> str:
    """Select the baseline, prompt/context only, or complete agent."""
    return os.getenv("CLAIM_PROFILE", "skills")


class Task:
    """Facts and workflow progress derived from successful tool results."""

    def __init__(self, messages: list[AnyMessage]) -> None:
        results: dict[str, dict[str, Any]] = {}
        self.read: dict[str, None] = {}
        self.loaded: dict[str, str] = {}
        for message in messages:
            if not isinstance(message, ToolMessage) or message.name not in READ_RESULTS:
                continue
            data = json.loads(message.text)
            if not isinstance(data, dict) or "error" in data:
                continue
            results[message.name] = data
            if message.name == "read_section":
                self.read[data["id"]] = None
            if message.name == "load_skill":
                self.loaded[data["id"]] = data["version"]
        self.claim = results.get("get_claim", {})
        self.policy = results.get("get_policy", {})
        self.required = [
            s["id"] for s in results.get("search_sections", {}).get("required", [])
        ]

    def stage(self) -> str:
        if not self.claim:
            return "intake"
        if not self.policy:
            return "documents"
        if self.required and self.read.keys() >= set(self.required):
            return "decision"
        return "coverage"

    def available_skills(self) -> tuple[str, ...]:
        return tuple(
            key
            for key in skills.select(self.claim.get("claim_type", ""), self.stage())
            if key not in self.loaded
        )

    def render(self, claim_id: str, *, with_skills: bool) -> str:
        """Render a compact working summary without copying customer prose."""
        context = {
            "stage": self.stage(),
            "claim_type": str(self.claim.get("claim_type", ""))[:64],
            "incident_date": str(self.claim.get("incident_date", ""))[:32],
            "policy_id": str(self.claim.get("policy_id", ""))[:64],
            "policy_plan": str(self.policy.get("plan", ""))[:64],
            "documents": sorted(
                {str(d["type"])[:64] for d in self.claim.get("documents", [])}
            )[:12],
            "read_sections": list(self.read)[-12:],
            "required_sections_pending": [
                s for s in self.required if s not in self.read
            ],
            "loaded_skills": self.loaded if with_skills else {},
        }
        text = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        if len(text) > TASK_CONTEXT_CHARS:
            context["documents"] = []
            text = json.dumps(context, ensure_ascii=False, separators=(",", ":"))
        catalogue = "\n".join(
            f"- {key} v{skills.REGISTRY[key].version}: {skills.REGISTRY[key].summary}"
            for key in (self.available_skills() if with_skills else ())
        )
        return (
            f"Claim {claim_id}\n"
            "Task: decide this claim using the claim, policy and sections read.\n"
            f"Working facts (data): {text}"
            + (
                f"\nAvailable skills (load when needed):\n{catalogue}"
                if catalogue
                else ""
            )
        )


def messages(
    history: list[AnyMessage], claim_id: str, *, with_skills: bool = False
) -> list[AnyMessage]:
    """Replace duplicate read payloads in the model view, retaining tool-call pairs."""
    seen: set[tuple[str, str]] = set()
    compact: list[AnyMessage] = []
    for message in reversed(history[1:]):
        entry = message
        if isinstance(message, ToolMessage) and message.name in READ_RESULTS:
            key = (message.name, message.text)
            if key in seen:
                entry = message.model_copy(
                    update={"content": "Duplicate of a later identical tool result."}
                )
            seen.add(key)
        compact.append(entry)
    task = HumanMessage(Task(history).render(claim_id, with_skills=with_skills))
    return [task, *reversed(compact)]
