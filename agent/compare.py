"""Compare the local model with Claude on the same issues, against the reviewer's decisions.

    python -m agent.compare                      # local model, one call per issue (workflow)
    python -m agent.compare --agent              # + local tool-using agent that looks facts up itself
    python -m agent.compare --with-claude        # + Claude's API (sends issue facts to Anthropic)

Uses the 8 issues the rules send to a person plus 32 others picked at random (fixed seed),
so both models see easy and hard cases. Writes data/review/llm_comparison.csv
and prints a summary. Nothing is written to decisions.csv or agent_suggestions.csv.
"""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd

from agent import llm
from agent.context import build_context
from agent.rules import triage

REVIEW = Path("data/review")


def pick(issues: pd.DataFrame, n_extra: int, seed: int = 7) -> pd.DataFrame:
    flags = issues.apply(lambda r: triage(build_context(r))["needs_human"], axis=1)
    hard = issues[flags]
    easy = issues[~flags].sample(min(n_extra, (~flags).sum()), random_state=seed)
    return pd.concat([hard, easy]).assign(hard=lambda d: d.issue_id.isin(hard.issue_id))


def run_backend(sample: pd.DataFrame, backend: str) -> pd.DataFrame:
    rows = []
    for i, (_, issue) in enumerate(sample.iterrows(), 1):
        ctx = build_context(issue)
        t0 = time.time()
        try:
            if backend == "agent":
                from agent import tool_agent
                s = tool_agent.review(issue.to_dict(), triage(ctx))
            else:
                s = llm.review(issue.to_dict(), ctx, triage(ctx), backend=backend)
            err = ""
        except Exception as e:  # keep going; record the failure
            s, err = {"suggestion": "error", "confidence": "", "reason": "", "model_raw": "error", "vetoed": False}, str(e)[:200]
        rows.append({"issue_id": issue.issue_id, f"{backend}_raw": s.get("model_raw", s["suggestion"]),
                     f"{backend}_vetoed": s.get("vetoed", False), f"{backend}_suggestion": s["suggestion"],
                     f"{backend}_confidence": s["confidence"], f"{backend}_reason": s["reason"],
                     f"{backend}_seconds": round(time.time() - t0, 1), f"{backend}_error": err,
                     f"{backend}_steps": s.get("steps", ""), f"{backend}_tools": s.get("tools_used", "")})
        print(f"  {backend} {i}/{len(sample)}: {issue.key} → {s['suggestion']}", flush=True)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame, backend: str, col: str = "suggestion", label: str = "") -> dict:
    s, d = df[f"{backend}_{col}"], df["decision"]
    decided = ~s.isin(["needs_review", "error"])
    return {"model": label or backend,
            "agreed": int((s == d).sum()),
            "said_needs_review": int((s == "needs_review").sum()),
            "wrong_with_a_guess": int((decided & (s != d)).sum()),
            "errors": int((s == "error").sum()),
            "agreed_on_hard_8": int(((s == d) & df.hard).sum()),
            "vetoed_by_fact_check": int(df[f"{backend}_vetoed"].astype(str).eq("True").sum()) if col == "suggestion" else 0,
            "avg_seconds": round(df[f"{backend}_seconds"].mean(), 1),
            "of": len(df)}


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--agent", action="store_true", help="also run the local tool-using agent")
    ap.add_argument("--only-agent", action="store_true", help="run only the tool-using agent")
    ap.add_argument("--with-claude", action="store_true", help="also run Claude's API (data leaves the machine)")
    ap.add_argument("--extra", type=int, default=32, help="how many easy issues to add to the hard ones")
    args = ap.parse_args(argv)

    issues = pd.read_csv(REVIEW / "issues.csv", dtype=str).fillna("")
    decisions = pd.read_csv(REVIEW / "decisions.csv", dtype=str).fillna("")
    sample = pick(issues, args.extra).merge(decisions[["issue_id", "decision"]], on="issue_id")
    print(f"{len(sample)} issues ({int(sample.hard.sum())} hard). Local model: {llm.LOCAL_MODEL}")

    out = sample[["issue_id", "check", "key", "hard", "decision"]]
    backends = []
    if not args.only_agent:
        out = out.merge(run_backend(sample, "local"), on="issue_id")
        backends.append("local")
    if args.agent or args.only_agent:
        out = out.merge(run_backend(sample, "agent"), on="issue_id")
        backends.append("agent")
    if args.with_claude:
        out = out.merge(run_backend(sample, "claude"), on="issue_id")
        backends.append("claude")
    out.to_csv(REVIEW / "llm_comparison.csv", index=False)

    table = pd.DataFrame([row for b in backends for row in (
        summary(out, b, "raw", f"{b}: model alone"), summary(out, b, "suggestion", f"{b}: after fact check"))])
    if "agent_steps" in out:
        table["avg_tool_calls"] = [None] * len(table)
        table.loc[table.model.str.startswith("agent"), "avg_tool_calls"] = round(pd.to_numeric(out.agent_steps).mean(), 1)
    table.insert(1, "local_model", llm.LOCAL_MODEL)
    table.to_csv(REVIEW / "llm_comparison_summary.csv", index=False)
    print("\n" + table.to_string(index=False))
    print("\nSaved: data/review/llm_comparison.csv and llm_comparison_summary.csv")


if __name__ == "__main__":
    main()
