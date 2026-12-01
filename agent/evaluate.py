"""Compare the agent's suggestions with the decisions a person actually made.

    python -m agent.evaluate

Run the agent with --all first, so every issue has a suggestion.
Two questions:
1. Triage: how many issues does the agent send to a person, and how many can be approved quickly?
2. Agreement: where the agent made a suggestion, did the reviewer decide the same?
"""
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd

REVIEW = Path("data/review")


def main():
    s = pd.read_csv(REVIEW / "agent_suggestions.csv", dtype=str).fillna("")
    d = pd.read_csv(REVIEW / "decisions.csv", dtype=str).fillna("")
    m = s.merge(d[["issue_id", "decision"]], on="issue_id")
    m = m[m.decision != ""]
    m["group"] = m.needs_human.map({"False": "quick approval", "True": "sent to a person"})
    m["agreed"] = m.suggestion == m.decision

    table = (m.groupby(["group", "check"])
             .agg(issues=("issue_id", "size"),
                  agent_unsure=("suggestion", lambda x: (x == "needs_review").sum()),
                  agreed=("agreed", "sum"))
             .reset_index())
    table.to_csv(REVIEW / "agent_evaluation.csv", index=False)
    print(table.to_string(index=False))

    n, human = len(m), (m.needs_human == "True").sum()
    suggested = m[m.suggestion != "needs_review"]
    print(f"\n{n} issues: {n - human} explained by the facts, {human} sent to a person ({human / n:.1%}).")
    print(f"Agreement where the agent made a suggestion: {suggested.agreed.sum()} of {len(suggested)}")
    print(f"Agent said 'needs review' (no guess): {(m.suggestion == 'needs_review').sum()}")

    by = m.groupby(["basis", "group"]).size().reset_index(name="n").sort_values("n")
    fig, ax = plt.subplots(figsize=(8, 3))
    colors = by.group.map({"quick approval": "#9fb3c8", "sent to a person": "#1f4e79"})
    ax.barh(by.basis, by.n, color=colors)
    for y, v in enumerate(by.n):
        ax.text(v + 2, y, str(v), va="center", fontsize=9)
    ax.set_xlim(0, by.n.max() * 1.15); ax.set_xlabel("issues")
    ax.set_title(f"How the agent handled {n} data-quality issues\n"
                 f"light = explained by the facts (quick approval) · dark = sent to a person ({human})", loc="left", fontsize=9)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout(); plt.savefig(REVIEW / "agent_triage.png", dpi=160)
    return table


if __name__ == "__main__":
    main()
