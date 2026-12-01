"""Run the review agent over the open issues.

    python -m agent.run                                   # rules only, fully local
    python -m agent.run --mode llm                        # + a local model (Ollama) for issues sent to a person
    python -m agent.run --mode llm --backend claude --allow-cloud   # use Claude's API instead (data leaves the machine)
    python -m agent.run --mode agent                      # + local tool-using agent for issues sent to a person
    python -m agent.run --all                             # also re-suggest issues that already have a decision

Writes data/review/agent_suggestions.csv. It never writes decisions.csv.
By default nothing leaves this machine: the cloud backend needs --allow-cloud.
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
    ap.add_argument("--mode", choices=["rules", "llm", "agent"], default="rules")
    ap.add_argument("--backend", choices=["local", "claude"], default="local")
    ap.add_argument("--allow-cloud", action="store_true", help="allow sending issue facts to Anthropic's API")
    ap.add_argument("--all", action="store_true", help="include issues that already have a decision")
    args = ap.parse_args(argv)
    if args.mode == "llm" and args.backend == "claude" and not args.allow_cloud:
        ap.error("--backend claude sends issue facts to Anthropic. Add --allow-cloud to confirm, "
                 "or use the default --backend local.")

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
            s = llm.review(issue.to_dict(), ctx, s, backend=args.backend, client=client)
        elif args.mode == "agent" and s["needs_human"]:
            from agent import tool_agent  # local tool-using agent
            s = tool_agent.review(issue.to_dict(), s, client=client)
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
    where = "this machine only" if args.mode in ("rules", "agent") or args.backend == "local" else "Anthropic API"
    print(f"{n} issues reviewed by the agent ({args.mode}, data stayed on: {where}).")
    print(f"  {quick} explained by the facts → quick approval")
    print(f"  {n - quick} sent to a person for a closer look")
    return pd.DataFrame(rows)


if __name__ == "__main__":
    main()
