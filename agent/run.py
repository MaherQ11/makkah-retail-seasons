"""Run the review agent over the open issues.

    python -m agent.run                 # rules only (no API key needed)
    python -m agent.run --mode llm      # rules first, then Claude explains the issues sent to a person
    python -m agent.run --all           # also re-suggest issues that already have a decision

Writes data/review/agent_suggestions.csv. It never writes decisions.csv.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from agent.context import build_context
from agent.rules import triage

REVIEW = Path("data/review")
OUT = REVIEW / "agent_suggestions.csv"


def main(argv=None, client=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["rules", "llm"], default="rules")
    ap.add_argument("--all", action="store_true", help="include issues that already have a decision")
    args = ap.parse_args(argv)

    issues = pd.read_csv(REVIEW / "issues.csv", dtype=str).fillna("")
    decisions = pd.read_csv(REVIEW / "decisions.csv", dtype=str).fillna("")
    if not args.all:
        done = set(decisions.loc[decisions.decision != "", "issue_id"])
        issues = issues[~issues.issue_id.isin(done)]

    rows = []
    for _, issue in issues.iterrows():
        ctx = build_context(issue)
        s = triage(ctx)
        s["model"] = "rules"
        if args.mode == "llm" and s["needs_human"]:
            from agent import llm
            s = llm.review(issue.to_dict(), ctx, s, client=client)
        rows.append({"issue_id": issue.issue_id, "check": issue.check, "key": issue.key, **s,
                     "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M")})

    new = pd.DataFrame(rows)
    if OUT.exists() and len(new):  # replace suggestions for the same issues, keep the rest
        old = pd.read_csv(OUT, dtype=str).fillna("")
        new = pd.concat([old[~old.issue_id.isin(new.issue_id)], new.astype(str)], ignore_index=True)
    if len(new):
        new.to_csv(OUT, index=False)

    n = len(rows)
    quick = sum(not r["needs_human"] for r in rows)
    print(f"{n} issues reviewed by the agent ({args.mode}).")
    print(f"  {quick} explained by the facts → quick approval")
    print(f"  {n - quick} sent to a person for a closer look")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
