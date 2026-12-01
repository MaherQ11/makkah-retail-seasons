"""LLM reviewer: asks Claude to explain an issue and suggest a decision.

Used only for issues the rules send to a person (needs_human=True), so the model's
attention goes where judgement is needed. The model never writes decisions.csv:
its answer is stored as a suggestion, and the reviewer decides.

Needs the `anthropic` package and an ANTHROPIC_API_KEY of your own.
"""
from __future__ import annotations

import json
import os
import re

from agent.rules import ALLOWED

MODEL = os.environ.get("AGENT_MODEL", "claude-haiku-5-5")

SYSTEM = """You help a data analyst review data-quality issues in weekly card-payment data \
from SAMA (Saudi Central Bank) for Saudi cities and retail sectors.

Rules:
- You do not change data. You suggest; a person decides.
- Reason only from the facts given. If they do not settle it, answer "needs_review".
- Known patterns: Ramadan (especially its last 10 days), Eid, Hajj and salary week (the 27th) raise spending; \
COVID curfews (before 21 Jun 2020) lowered it; when most cities move together it is a market-wide week, not an error.
- Merging two names changes the data, so only suggest "map" when spelling AND sales level both match.

Answer with JSON only:
{"suggestion": one of ALLOWED or "needs_review",
 "confidence": "high" | "medium" | "low",
 "explanation_ar": "2-3 short sentences in simple Saudi Arabic, no jargon, for a reviewer who is not an economist",
 "what_to_check": "one thing the reviewer should look at, in Arabic, or empty"}"""


def _client():
    import anthropic  # imported here so rule-only runs don't need it
    if not os.environ.get("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set ANTHROPIC_API_KEY to use the LLM reviewer (or run with --mode rules).")
    return anthropic.Anthropic()


def review(issue: dict, ctx: dict, rule: dict, client=None) -> dict:
    client = client or _client()
    allowed = sorted(ALLOWED.get(ctx["check"], set()))
    prompt = (f"ALLOWED decisions for this check: {allowed}\n\n"
              f"Issue:\n{json.dumps({k: issue[k] for k in ('issue_id', 'check', 'key', 'detail', 'evidence', 'severity')}, ensure_ascii=False)}\n\n"
              f"Facts:\n{json.dumps(ctx, ensure_ascii=False, default=str)}\n\n"
              f"A rule-based first pass suggested: {rule['suggestion']} ({rule['confidence']}). "
              f"Agree or disagree based on the facts.")
    msg = client.messages.create(model=MODEL, max_tokens=500, system=SYSTEM.replace("ALLOWED", str(allowed)),
                                 messages=[{"role": "user", "content": prompt}])
    text = "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")
    m = re.search(r"\{.*\}", text, re.S)
    out = json.loads(m.group(0)) if m else {}
    sugg = out.get("suggestion", "needs_review")
    if sugg not in allowed and sugg != "needs_review":  # never accept a decision outside the allowed list
        sugg = "needs_review"
    reason = out.get("explanation_ar", "").strip()
    if out.get("what_to_check"):
        reason += f" | تحقق من: {out['what_to_check'].strip()}"
    return dict(suggestion=sugg, confidence=out.get("confidence", "low"), needs_human=True, basis=rule.get("basis", ""),
                reason=reason or rule["reason"], model=MODEL)
