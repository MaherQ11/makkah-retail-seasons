"""LLM reviewer: asks a language model to explain an issue and suggest a decision.

Used only for issues the rules send to a person (needs_human=True), so the model's
attention goes where judgement is needed. The model never writes decisions.csv:
its answer is stored as a suggestion, and the reviewer decides.

Two backends:
- local (default): a model running on your own machine through Ollama (https://ollama.com).
  Nothing leaves the machine. Set up once:  ollama pull qwen2.5:7b
- claude: Anthropic's API. The facts of each issue (names, dates, weekly totals) are sent
  to Anthropic, so it must be switched on explicitly with --allow-cloud.
"""
from __future__ import annotations

import json
import os
import re
import urllib.request
from urllib.parse import urlparse

from agent.rules import ALLOWED

LOCAL_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
LOCAL_MODEL = os.environ.get("AGENT_LOCAL_MODEL", "qwen2.5:7b")
CLOUD_MODEL = os.environ.get("AGENT_MODEL", "claude-haiku-5-5")

SYSTEM = """You help a data analyst review data-quality issues in weekly card-payment data \
from SAMA (Saudi Central Bank) for Saudi cities and retail sectors.

Rules:
- You do not change data. You suggest; a person decides.
- Reason only from the facts given. If they do not settle it, answer "needs_review".
- Known patterns: Ramadan (especially its last 10 days), Eid, Hajj and salary week (the 27th) raise spending; \
COVID curfews (before 21 Jun 2020) lowered it; when most cities move together it is a market-wide week, not an error.
- Merging two names changes the data, so only suggest "map" when spelling AND sales level both match.

Decide in this order:
1. If "explained_by_calendar" is true, the week is real: suggest "keep".
2. If "market_wide_move" is true, the whole market moved that week: suggest "keep".
3. For names: suggest "map" only if "sales_levels_match" is true; if it is false, suggest "separate".
4. Otherwise answer "needs_review". Never invent a fact that is not in the input.

Examples:
- facts {"calendar_events": "Eid al-Fitr", "explained_by_calendar": true} -> {"suggestion": "keep", "confidence": "high", ...}
- facts {"spelling_similarity": 0.9, "level_ratio_pdf_to_csv": 0.25, "sales_levels_match": false} -> {"suggestion": "separate", ...}
- facts {"calendar_events": "", "explained_by_calendar": false, "market_wide_move": false} -> {"suggestion": "needs_review", ...}

Answer with JSON only:
{"suggestion": one of ALLOWED or "needs_review",
 "confidence": "high" | "medium" | "low",
 "explanation_ar": "2-3 short sentences in simple Saudi Arabic, no jargon, for a reviewer who is not an economist",
 "what_to_check": "one thing the reviewer should look at, in Arabic, or empty"}"""


def _is_local(url: str) -> bool:
    return urlparse(url).hostname in {"localhost", "127.0.0.1", "::1"}


def _ask_local(system: str, prompt: str) -> str:
    if not _is_local(LOCAL_URL):  # the local backend must never send data off the machine
        raise RuntimeError(f"OLLAMA_URL must point to this machine (localhost), not {LOCAL_URL}.")
    body = json.dumps({"model": LOCAL_MODEL, "stream": False, "format": "json", "options": {"temperature": 0, "num_ctx": 2048}, "keep_alive": "2m",
                       "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}).encode()
    req = urllib.request.Request(f"{LOCAL_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            return json.loads(r.read())["message"]["content"]
    except OSError as e:
        raise RuntimeError(f"Can't reach the local model at {LOCAL_URL}. Is Ollama running? "
                           f"Install it from ollama.com, then: ollama pull {LOCAL_MODEL}") from e


def _ask_claude(system: str, prompt: str, client=None) -> str:
    if client is None:
        import anthropic  # imported here so local runs don't need it
        if not os.environ.get("ANTHROPIC_API_KEY"):
            raise RuntimeError("Set ANTHROPIC_API_KEY to use the Claude backend.")
        client = anthropic.Anthropic()
    msg = client.messages.create(model=CLOUD_MODEL, max_tokens=500, system=system,
                                 messages=[{"role": "user", "content": prompt}])
    return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text")


def derived_facts(ctx: dict) -> dict:
    """Spell out the yes/no facts the decision depends on, so a small model doesn't have to work them out."""
    out = dict(ctx)
    if ctx["check"] == "outlier":
        out["explained_by_calendar"] = bool(ctx.get("calendar_events"))
        out["market_wide_move"] = ctx.get("share_moving_same_way", 0) >= 0.3
    if ctx["check"] == "name_mismatch":
        r = ctx.get("level_ratio_pdf_to_csv")
        out["sales_levels_match"] = r is not None and 0.67 <= r <= 1.5
    return out


def contradicts_facts(suggestion: str, facts: dict) -> str:
    """Return why a model's suggestion contradicts the facts it was given, or "" if it doesn't."""
    if suggestion == "exclude" and facts.get("explained_by_calendar"):
        return f"الأسبوع فيه {facts.get('calendar_events')}"
    if suggestion == "exclude" and facts.get("market_wide_move"):
        return "باقي السوق تحرك نفس الأسبوع"
    if suggestion == "map" and facts.get("sales_levels_match") is False:
        return f"مبيعات الاسمين مختلفة (النسبة {facts.get('level_ratio_pdf_to_csv')})"
    if suggestion == "separate" and facts.get("sales_levels_match") and facts.get("spelling_similarity", 0) >= 0.8:
        return "الاسمين متشابهين ومبيعاتهم متقاربة"
    return ""


def review(issue: dict, ctx: dict, rule: dict, backend: str = "local", client=None) -> dict:
    allowed = sorted(ALLOWED.get(ctx["check"], set()))
    ctx = derived_facts(ctx)
    system = SYSTEM.replace("ALLOWED", str(allowed))
    prompt = (f"ALLOWED decisions for this check: {allowed}\n\n"
              f"Issue:\n{json.dumps({k: issue[k] for k in ('issue_id', 'check', 'key', 'detail', 'evidence', 'severity')}, ensure_ascii=False)}\n\n"
              f"Facts:\n{json.dumps(ctx, ensure_ascii=False, default=str)}\n\n"
              f"A rule-based first pass suggested: {rule['suggestion']} ({rule['confidence']}). "
              f"Agree or disagree based on the facts.")
    if backend == "local":
        text, model = (client(system, prompt) if client else _ask_local(system, prompt)), f"local:{LOCAL_MODEL}"
    else:
        text, model = _ask_claude(system, prompt, client), f"claude:{CLOUD_MODEL}"

    m = re.search(r"\{.*\}", text, re.S)
    try:
        out = json.loads(m.group(0)) if m else {}
    except json.JSONDecodeError:
        out = {}
    sugg = out.get("suggestion", "needs_review")
    if sugg not in allowed and sugg != "needs_review":  # never accept a decision outside the allowed list
        sugg = "needs_review"
    reason = str(out.get("explanation_ar", "")).strip()
    if out.get("what_to_check"):
        reason += f" | تحقق من: {str(out['what_to_check']).strip()}"
    raw, confidence = sugg, out.get("confidence", "low")

    # The code checks the model against the facts: a suggestion that contradicts them is not passed on.
    why = contradicts_facts(sugg, ctx)
    if why:
        sugg, confidence = rule["suggestion"], rule["confidence"]
        reason = f"⚠️ النموذج اقترح '{raw}' بس هذا يناقض الحقائق ({why})، فرجعنا لاقتراح القواعد. {rule['reason']}"
    return dict(suggestion=sugg, confidence=confidence, needs_human=True, basis=rule.get("basis", ""),
                reason=reason or rule["reason"], model=model, model_raw=raw, vetoed=bool(why))
