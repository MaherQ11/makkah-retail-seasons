"""A tool-using agent: the model decides which facts to look up, then submits a suggestion.

Unlike llm.py, where the code gathers the same facts for every issue and calls the model once,
here the model works in a loop: it calls read-only tools (sales around a week, what other cities
did, the calendar, a comparison of two names) until it is ready, then calls submit_suggestion.

Safety stays the same:
- Every tool only reads data. No tool can write or change anything.
- The model's suggestion is checked against facts the code computes itself; one that
  contradicts them is not passed on (same check as llm.py).
- Runs on a local model through Ollama; nothing leaves the machine.
- At most MAX_STEPS tool calls per issue, then it stops with "needs_review".
"""
from __future__ import annotations

import difflib
import json
import os
import urllib.request

import pandas as pd

from agent import llm
from agent.context import _moves, build_context, load_tables
from agent.rules import ALLOWED
from dq.checks import _gregorian_events, _name_key, calendar_flags

MAX_STEPS = int(os.environ.get("AGENT_MAX_STEPS", "6"))

SYSTEM = """You review one data-quality issue in weekly card-payment data from SAMA (Saudi Central Bank) \
for Saudi cities and retail sectors. You have read-only tools to look up facts. Look up what you need, \
then call submit_suggestion exactly once.

How to decide:
- A week with Ramadan, Eid, Hajj, salary week (the 27th) or COVID curfew is usually real: keep it.
- If most other cities or sectors moved the same way that week, it is a market-wide week: keep it.
- Merge two names only if the spelling is close AND their weekly sales are at a similar level.
- If the facts don't explain it, suggest "needs_review". Never state a fact you did not get from a tool.
- Write the explanation in simple Saudi Arabic, 2-3 short sentences, no jargon."""

TOOLS = [
    {"type": "function", "function": {
        "name": "sales_around_week",
        "description": "Weekly sales (SAR millions) of a city or sector for the weeks around a date, and the median of those weeks.",
        "parameters": {"type": "object", "properties": {
            "entity": {"type": "string", "description": "city or sector name, as in the issue"},
            "week": {"type": "string", "description": "YYYY-MM-DD"}}, "required": ["entity", "week"]}}},
    {"type": "function", "function": {
        "name": "calendar_for_week",
        "description": "Hijri and Gregorian events in the week starting on this date (Ramadan, Eid, Hajj, salary week, National Day...).",
        "parameters": {"type": "object", "properties": {"week": {"type": "string"}}, "required": ["week"]}}},
    {"type": "function", "function": {
        "name": "other_entities_same_week",
        "description": "How the other cities (or sectors) moved in the same week, compared with their own neighbouring weeks.",
        "parameters": {"type": "object", "properties": {
            "entity": {"type": "string"}, "week": {"type": "string"}}, "required": ["entity", "week"]}}},
    {"type": "function", "function": {
        "name": "compare_names",
        "description": "Spelling similarity of two city names, and their weekly sales where the two sources meet.",
        "parameters": {"type": "object", "properties": {
            "name_a": {"type": "string"}, "name_b": {"type": "string"}}, "required": ["name_a", "name_b"]}}},
    {"type": "function", "function": {
        "name": "submit_suggestion",
        "description": "Submit your suggestion. Call once, at the end.",
        "parameters": {"type": "object", "properties": {
            "suggestion": {"type": "string", "description": "one of the allowed decisions, or needs_review"},
            "confidence": {"type": "string", "enum": ["high", "medium", "low"]},
            "explanation_ar": {"type": "string"},
            "facts_used": {"type": "array", "items": {"type": "string"},
                           "description": "the facts from tools that support the suggestion"}},
            "required": ["suggestion", "confidence", "explanation_ar"]}}},
]


# ------------------------------------------------------------------ tools ---
def _table_for(entity: str):
    city_moves, sector_moves = _moves()
    return (city_moves, "city") if entity in set(city_moves.city) else (sector_moves, "sectors")


def sales_around_week(entity: str, week: str) -> dict:
    t, col = _table_for(entity)
    s = t[t[col] == entity].drop_duplicates("starting_date").set_index("starting_date").sales_m_sar.sort_index()
    if s.empty:
        return {"error": f"no data for '{entity}'"}
    w = pd.Timestamp(week)
    win = s[w - pd.Timedelta(weeks=4): w + pd.Timedelta(weeks=4)]
    return {"entity": entity, "weeks": {f"{d:%Y-%m-%d}": round(float(v), 1) for d, v in win.items()},
            "median_of_these_weeks": round(float(win.median()), 1),
            "this_week": round(float(s.get(w, float("nan"))), 1) if w in s.index else None}


def calendar_for_week(week: str) -> dict:
    w = pd.Timestamp(week)
    cal = calendar_flags(pd.Series([w])).iloc[0]
    events = []
    if cal.get("ramadan_days", 0):
        events.append("last 10 days of Ramadan" if cal.get("last_10_ramadan") else "Ramadan")
    for flag, name in [("eid_fitr", "Eid al-Fitr"), ("hajj", "Hajj"), ("eid_adha", "Eid al-Adha")]:
        if cal.get(flag):
            events.append(name)
    events += _gregorian_events(w)
    if w < pd.Timestamp("2020-06-21"):
        events.append("COVID curfew")
    return {"week": f"{w:%Y-%m-%d}", "events": sorted(set(events)) or ["no known event"]}


def other_entities_same_week(entity: str, week: str) -> dict:
    t, col = _table_for(entity)
    w = pd.Timestamp(week)
    me = t[(t[col] == entity) & (t.starting_date == w)]
    others = t[(t.starting_date == w) & (t[col] != entity)].dropna(subset=["pct_vs_neighbours"])
    if me.empty or others.empty:
        return {"error": "no data for that week"}
    up = me.pct_vs_neighbours.iloc[0] > 0
    same = others[(others.pct_vs_neighbours > 10) if up else (others.pct_vs_neighbours < -10)]
    return {"this_one_pct_vs_neighbours": round(float(me.pct_vs_neighbours.iloc[0])),
            "others_moving_same_way": f"{len(same)} of {len(others)}",
            "median_move_of_others_pct": round(float(others.pct_vs_neighbours.median()))}


def compare_names(name_a: str, name_b: str) -> dict:
    cities, _ = load_tables()
    def level(name):
        s = cities[cities.city == name].sort_values("starting_date")
        csv, pdf = s[s.source == "kapsarc_csv"], s[s.source == "sama_pdf"]
        part = csv.tail(8) if len(csv) else pdf.head(8)
        return round(float(part.sales_m_sar.median()), 1) if len(part) else None
    a, b = level(name_a), level(name_b)
    return {"spelling_similarity": round(difflib.SequenceMatcher(None, _name_key(name_a), _name_key(name_b)).ratio(), 2),
            f"weekly_sales_{name_a}": a, f"weekly_sales_{name_b}": b,
            "ratio_b_to_a": round(b / a, 2) if a and b else None}


IMPL = {"sales_around_week": sales_around_week, "calendar_for_week": calendar_for_week,
        "other_entities_same_week": other_entities_same_week, "compare_names": compare_names}


# ------------------------------------------------------------------ loop ---
def _chat(messages: list, client=None) -> dict:
    if client:
        return client(messages, TOOLS)
    if not llm._is_local(llm.LOCAL_URL):
        raise RuntimeError(f"OLLAMA_URL must point to this machine (localhost), not {llm.LOCAL_URL}.")
    body = json.dumps({"model": llm.LOCAL_MODEL, "stream": False, "messages": messages, "tools": TOOLS,
                       "options": {"temperature": 0, "num_ctx": 4096}, "keep_alive": "2m"}).encode()
    req = urllib.request.Request(f"{llm.LOCAL_URL}/api/chat", data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            return json.loads(r.read())["message"]
    except OSError as e:
        raise RuntimeError(f"Can't reach the local model at {llm.LOCAL_URL}. Is Ollama running?") from e


def review(issue: dict, rule: dict, client=None) -> dict:
    allowed = sorted(ALLOWED.get(issue["check"], set()))
    messages = [{"role": "system", "content": SYSTEM},
                {"role": "user", "content": json.dumps({
                    "issue": {k: issue[k] for k in ("check", "key", "detail", "evidence")},
                    "allowed_decisions": allowed + ["needs_review"]}, ensure_ascii=False)}]
    trace, final = [], None
    for _ in range(MAX_STEPS + 1):
        msg = _chat(messages, client)
        messages.append({"role": "assistant", "content": msg.get("content", ""), "tool_calls": msg.get("tool_calls", [])})
        calls = msg.get("tool_calls") or []
        if not calls:
            messages.append({"role": "user", "content": "Call submit_suggestion now."})
            continue
        for c in calls:
            name, args = c["function"]["name"], c["function"].get("arguments") or {}
            if isinstance(args, str):
                args = json.loads(args or "{}")
            if name == "submit_suggestion":
                final = args
                break
            try:
                result = IMPL[name](**args) if name in IMPL else {"error": f"unknown tool {name}"}
            except Exception as e:  # a bad argument is the model's problem; tell it and go on
                result = {"error": str(e)[:200]}
            trace.append(f"{name}({', '.join(f'{k}={v}' for k, v in args.items())})")
            messages.append({"role": "tool", "content": json.dumps(result, ensure_ascii=False, default=str), "tool_name": name})
        if final or len(trace) >= MAX_STEPS:
            break

    final = final or {"suggestion": "needs_review", "confidence": "low",
                      "explanation_ar": "الإيجنت ما وصل لاقتراح خلال الخطوات المسموحة."}
    raw = final.get("suggestion", "needs_review")
    sugg = raw if raw in allowed or raw == "needs_review" else "needs_review"
    reason = str(final.get("explanation_ar", "")).strip()

    # Same safety as llm.py: check the suggestion against facts the code works out itself.
    facts = llm.derived_facts(build_context(pd.Series(issue)))
    why = llm.contradicts_facts(sugg, facts)
    confidence = final.get("confidence", "low")
    if why:
        sugg, confidence = rule["suggestion"], rule["confidence"]
        reason = f"⚠️ الإيجنت اقترح '{raw}' بس هذا يناقض الحقائق ({why})، فرجعنا لاقتراح القواعد. {rule['reason']}"
    return dict(suggestion=sugg, confidence=confidence, needs_human=True, basis=rule.get("basis", ""),
                reason=reason or rule["reason"], model=f"agent:{llm.LOCAL_MODEL}", model_raw=raw, vetoed=bool(why),
                steps=len(trace), tools_used=" → ".join(trace))
