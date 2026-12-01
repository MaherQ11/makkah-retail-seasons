"""Review screen: the agent suggests, the reviewer decides.

    streamlit run agent/review_app.py

Each decision is saved to decisions.csv with who made it, when, how long it took,
and whether it agreed with the agent. "Practice mode" works on a separate copy,
so the real decisions are never touched while trying the app.
"""
from __future__ import annotations

import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.context import build_context, load_tables  # noqa: E402
from agent.rules import ALLOWED  # noqa: E402

REVIEW = Path("data/review")
EXTRA = ["decided_at", "seconds_on_issue", "agent_suggestion", "agreed_with_agent"]
LABELS = {"keep": "إبقاء", "exclude": "استبعاد من التحليل", "map": "دمج الاسمين", "separate": "إبقاؤهم منفصلين",
          "document": "توثيق فقط", "needs_review": "يحتاج مراجعة"}
CONF = {"high": "🟢 ثقة عالية", "medium": "🟡 ثقة متوسطة", "low": "🔴 ثقة منخفضة"}

st.set_page_config(page_title="مراجعة جودة البيانات", layout="wide")
st.markdown("<style>body, .stApp {direction: rtl; text-align: right;}</style>", unsafe_allow_html=True)


def decisions_path(practice: bool) -> Path:
    real = REVIEW / "decisions.csv"
    if not practice:
        return real
    p = REVIEW / "practice_decisions.csv"
    if not p.exists():
        d = pd.read_csv(real, dtype=str).fillna("")
        d[["decision", "note", "reviewer"]] = ""
        d.drop(columns=[c for c in EXTRA if c in d], inplace=True)
        d.to_csv(p, index=False)
    return p


def load(path: Path):
    issues = pd.read_csv(REVIEW / "issues.csv", dtype=str).fillna("")
    dec = pd.read_csv(path, dtype=str).fillna("")
    for c in EXTRA:
        if c not in dec:
            dec[c] = ""
    sugg_path = REVIEW / "agent_suggestions.csv"
    sugg = pd.read_csv(sugg_path, dtype=str).fillna("") if sugg_path.exists() else pd.DataFrame(columns=["issue_id"])
    df = issues.merge(dec[["issue_id", "decision", "value", "note", "reviewer"]], on="issue_id", how="left")
    sugg = sugg.drop(columns=[c for c in ("check", "key", "created_at") if c in sugg]).rename(columns={"suggestion": "agent"})
    df = df.merge(sugg, on="issue_id", how="left").fillna("")
    for c in ("agent", "confidence", "reason", "model", "needs_human"):
        if c not in df:
            df[c] = ""
    return df, dec


def save(path: Path, dec: pd.DataFrame, issue_id: str, decision: str, value: str, note: str,
         reviewer: str, seconds: float, agent_suggestion: str):
    i = dec.index[dec.issue_id == issue_id][0]
    dec.loc[i, ["decision", "value", "note", "reviewer"]] = [decision, value, note, reviewer]
    dec.loc[i, EXTRA] = [datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), f"{seconds:.0f}",
                         agent_suggestion, str(agent_suggestion == decision) if agent_suggestion else ""]
    dec.to_csv(path, index=False)


def chart(issue):
    if issue["check"] != "outlier":
        return None
    entity, week = issue["key"].split(" | ")
    week = pd.Timestamp(week)
    cities, sectors = load_tables()
    t, col = (cities, "city") if entity in set(cities.city) else (sectors, "sectors")
    s = t[t[col] == entity].set_index("starting_date").sales_m_sar.sort_index()
    w = s[week - pd.Timedelta(weeks=12): week + pd.Timedelta(weeks=12)]
    med = s.rolling(9, center=True, min_periods=3).median().reindex(w.index)
    fig, ax = plt.subplots(figsize=(9, 3))
    ax.plot(w.index, w.values, marker="o", ms=3, label="weekly sales")
    ax.plot(med.index, med.values, ls="--", color="gray", label="neighbouring weeks (median)")
    ax.scatter([week], [s.get(week)], color="red", s=60, zorder=5, label="flagged week")
    ax.set_ylabel("SAR millions"); ax.grid(alpha=0.3); ax.legend(fontsize=8)
    ax.spines[["top", "right"]].set_visible(False)
    plt.tight_layout()
    return fig


# ------------------------------------------------------------------ sidebar ---
st.sidebar.title("مراجعة جودة البيانات")
practice = st.sidebar.toggle("وضع التجربة (نسخة منفصلة)", value=True,
                             help="يحفظ في practice_decisions.csv ولا يلمس قراراتك الحقيقية")
reviewer = st.sidebar.text_input("اسم المراجع", value=st.session_state.get("reviewer", ""))
st.session_state["reviewer"] = reviewer
path = decisions_path(practice)
df, dec = load(path)

show = st.sidebar.radio("اعرض", ["المعلقة", "اللي يحتاج نظرة بشرية", "الكل"])
view = df
if show == "المعلقة":
    view = df[df.decision == ""]
elif show == "اللي يحتاج نظرة بشرية":
    view = df[(df.decision == "") & (df.needs_human == "True")]

done = (df.decision != "").sum()
st.sidebar.progress(done / len(df), text=f"{done} من {len(df)} تم القرار فيها")
if (REVIEW / "agent_suggestions.csv").exists() is False:
    st.sidebar.warning("ما فيه اقتراحات. شغّل: python -m agent.run")

# ----------------------------------------------- quick approval (explained) ---
quick = df[(df.decision == "") & (df.needs_human == "False")]
if len(quick):
    with st.expander(f"⚡ {len(quick)} ملاحظة الإيجنت فسّرها بثقة عالية: راجعها واعتمدها مرة وحدة"):
        st.dataframe(quick[["key", "agent", "reason"]].rename(
            columns={"key": "الملاحظة", "agent": "الاقتراح", "reason": "السبب"}), width="stretch", hide_index=True)
        ok = st.checkbox("راجعت القائمة وأوافق على الاقتراحات")
        if st.button("اعتماد الكل", disabled=not (ok and reviewer)):
            t0 = time.time()
            for _, r in quick.iterrows():
                save(path, dec, r.issue_id, r.agent, "", "اعتماد جماعي بعد مراجعة القائمة", reviewer, 0, r.agent)
            secs = (time.time() - st.session_state.get("bulk_t0", t0)) / len(quick)
            dec.loc[dec.issue_id.isin(quick.issue_id), "seconds_on_issue"] = f"{secs:.1f}"
            dec.to_csv(path, index=False)
            st.rerun()
        st.session_state.setdefault("bulk_t0", time.time())

# ------------------------------------------------------------ one issue ---
if view.empty:
    st.success("ما فيه ملاحظات في هالقائمة 🎉")
    st.stop()

ids = view.issue_id.tolist()
pos = min(st.session_state.get("pos", 0), len(ids) - 1)
issue = view[view.issue_id == ids[pos]].iloc[0]
if st.session_state.get("shown_id") != issue.issue_id:
    st.session_state["shown_id"], st.session_state["t0"] = issue.issue_id, time.time()

c1, c2, c3 = st.columns([1, 4, 1])
if c1.button("◀ السابقة", disabled=pos == 0):
    st.session_state["pos"] = pos - 1; st.rerun()
c2.markdown(f"**{pos + 1} / {len(ids)}** · `{issue.issue_id}` · {issue.check} · خطورة: {issue.severity}")
if c3.button("التالية ▶", disabled=pos >= len(ids) - 1):
    st.session_state["pos"] = pos + 1; st.rerun()

st.subheader(issue.key)
st.write(issue.detail)
st.caption(issue.evidence)
fig = chart(issue)
if fig:
    st.pyplot(fig)

left, right = st.columns(2)
with left:
    st.markdown("#### 🤖 اقتراح الإيجنت")
    if issue.agent:
        st.markdown(f"**{LABELS.get(issue.agent, issue.agent)}** · {CONF.get(issue.confidence, issue.confidence)}")
        st.write(issue.reason)
        st.caption(f"المصدر: {issue.model}")
    else:
        st.info("ما فيه اقتراح لهالملاحظة.")
    with st.expander("الحقائق اللي اعتمد عليها"):
        st.json(build_context(issue))

with right:
    st.markdown("#### 👤 قرارك")
    if issue.decision:
        st.success(f"القرار الحالي: {LABELS.get(issue.decision, issue.decision)} ({issue.reviewer or 'بدون اسم'})")
    options = sorted(ALLOWED.get(issue.check, []))
    default = options.index(issue.agent) if issue.agent in options else 0
    decision = st.radio("القرار", options, index=default, format_func=lambda o: LABELS.get(o, o), horizontal=True)
    value = st.text_input("الاسم الموحد (للدمج)", value=issue.value) if decision == "map" else ""
    note = st.text_input("ملاحظة (اختياري)", value=issue.note)
    if not reviewer:
        st.warning("اكتب اسمك في الشريط الجانبي عشان ينحفظ القرار باسمك.")
    if st.button("حفظ القرار", type="primary", disabled=not reviewer):
        save(path, dec, issue.issue_id, decision, value, note, reviewer,
             time.time() - st.session_state["t0"], issue.agent)
        st.toast("انحفظ ✓")
        st.rerun()
