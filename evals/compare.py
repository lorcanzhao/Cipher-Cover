"""Compare two stored evaluation runs, such as before and after a change.

    uv run -m evals.compare BEFORE_ID AFTER_ID

It prints each proportion for both runs with its interval. With n this small,
overlapping intervals mean the runs show no evidence of a difference, and
even intervals that don't overlap are not a significance test. It refuses to
compare runs on different sets or set versions, whose figures are not
comparable.
"""

import sys
from typing import Any

from evals import store
from evals.stats import overlap

SAME = ("dataset", "version", "sha256", "tiny", "n")
COMPARED = ("model", "fingerprint", "medical")


def compare(before: dict[str, Any], after: dict[str, Any]) -> str:
    """Return the comparison of two stored runs as text."""
    differing = [k for k in SAME if before[k] != after[k]]
    if differing:
        raise ValueError(
            "These runs used different labels and cannot be compared: "
            + ", ".join(f"{k} {before[k]} vs {after[k]}" for k in differing)
        )
    changes = [
        f"{k}: {before[k]} -> {after[k]}" for k in COMPARED if before[k] != after[k]
    ]
    before_config = before["scores"].get("configuration", {})
    after_config = after["scores"].get("configuration", {})
    changes.extend(
        f"{key}: {before_config[key]} -> {after_config[key]}"
        for key in sorted(before_config.keys() & after_config.keys())
        if before_config[key] != after_config[key]
    )
    lines = [
        f"Comparing {before['eval_run_id']} with {after['eval_run_id']}"
        f" on {before['dataset']} v{before['version']}",
        "  changed: " + ("; ".join(changes) if changes else "nothing recorded"),
        "  No result here is a significance test.",
        "",
    ]
    a, b = before["scores"]["overall"], after["scores"]["overall"]
    for name in dict.fromkeys([*a, *b]):
        left, right = a.get(name), b.get(name)
        if not left or not right or not left["n"] or not right["n"]:
            lines.append(f"  {name:<32} not scored in both runs")
            continue
        verdict = (
            "intervals overlap: no evidence of a difference"
            if overlap(left["ci95"], right["ci95"])
            else "intervals do not overlap"
        )
        lines.append(
            f"  {name:<32} {left['k']}/{left['n']} -> {right['k']}/{right['n']}"
            f"  ({verdict})"
        )
    for name in ("seconds_per_claim", "tokens_per_claim"):
        left = before["scores"]["continuous"][name]["median"]
        right = after["scores"]["continuous"][name]["median"]
        lines.append(f"  median {name:<25} {left} -> {right}")
    left_skills = before["scores"].get("skills_loaded", {})
    right_skills = after["scores"].get("skills_loaded", {})
    if left_skills or right_skills:
        lines.append(f"  skills loaded: {left_skills} -> {right_skills}")
    for label in ("refer->approve", "refer->decline"):
        left = before["scores"]["confusion"].get(label, 0)
        right = after["scores"]["confusion"].get(label, 0)
        lines.append(f"  {label:<32} {left} -> {right}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(compare(store.run(sys.argv[1]), store.run(sys.argv[2])))
