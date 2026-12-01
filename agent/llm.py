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
    body = json.dumps({"model": LOCAL_MODEL, "stream": False, "format": "json", "options": {"temperature": 0},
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


def review(issue: dict, ctx: dict, rule: dict, backend: str = "local", client=None) -> dict:
    allowed = sorted(ALLOWED.get(ctx["check"], set()))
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
    return dict(suggestion=sugg, confidence=out.get("confidence", "low"), needs_human=True, basis=rule.get("basis", ""),
                reason=reason or rule["reason"], model=model)
