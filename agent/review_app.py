"""Review screen: the agent suggests, the reviewer decides.

    streamlit run agent/review_app.py

Each decision is saved to decisions.csv with who made it, when, how long it took,
and whether it agreed with the agent. "Practice mode" works on a separate copy,
so the real decisions are never touched while trying the app.
"""
from __future__ import annotations

import html
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import altair as alt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from agent.context import build_context, load_tables  # noqa: E402
from agent.rules import ALLOWED  # noqa: E402
from agent.labels import ar, ar_date  # noqa: E402

REVIEW = Path("data/review")
EXTRA = ["decided_at", "seconds_on_issue", "agent_suggestion", "agreed_with_agent"]

# ---------------------------------------------------------------- words ---
DECISION = {"keep": "إبقاء الرقم", "exclude": "استبعاده من التحليل", "map": "دمج الاسمين",
            "separate": "إبقاؤهم منفصلين", "document": "توثيق فقط", "needs_review": "يحتاج مراجعتك"}
CONF = {"high": ("ثقة عالية", "#2e7d32"), "medium": ("ثقة متوسطة", "#b26a00"), "low": ("ثقة منخفضة", "#c62828")}
CHECK = {"outlier": ("رقم غير معتاد", "orange"), "name_mismatch": ("اسم مختلف بين المصدرين", "blue"),
         "missing_weeks": ("أسابيع ناقصة", "gray")}
FACTS = {"value_m_sar": "قيمة الأسبوع (مليون ريال)", "pct_vs_neighbouring_weeks": "الفرق عن الأسابيع حوله (%)",
         "calendar_events": "مناسبات الأسبوع", "others_moving_same_way": "تحركوا بنفس الاتجاه",
         "median_move_of_others_pct": "متوسط حركة الباقين (%)", "spelling_similarity": "تشابه الكتابة",
         "weekly_sales_csv_last_8_weeks_m_sar": "مبيعات الاسم الأول (مليون/أسبوع)",
         "weekly_sales_pdf_first_8_weeks_m_sar": "مبيعات الاسم الثاني (مليون/أسبوع)",
         "level_ratio_pdf_to_csv": "نسبة المبيعات بينهم", "detail": "التفاصيل", "note": "ملاحظة"}
def title_of(issue) -> tuple[str, str]:
    """Arabic title and one-line description for an issue."""
    if issue.check == "outlier":
        entity, week = issue.key.split(" | ")
        pct = issue.detail.split("by ")[1].split("%")[0] if "by " in issue.detail else ""
        up = issue.detail.startswith("Above")
        return (f"{ar(entity)}: أسبوع {ar_date(week)}",
                f"المبيعات {'أعلى' if up else 'أقل'} من الأسابيع اللي حوله بـ {pct}%")
    if issue.check == "name_mismatch":
        b = issue.evidence.split("'")[1] if "'" in issue.evidence else ""
        return (f"<bdi>{html.escape(issue.key)}</bdi> ↔ <bdi>{html.escape(b)}</bdi>",
                "اسم في ملف كابسارك ما له تطابق حرفي في تقارير ساما الجديدة")
    if issue.check == "missing_weeks":
        n = issue.detail.split(" ")[0]
        return (f"{n} أسابيع ناقصة قبل {ar_date(issue.key)}", "بيانات مكة: فجوة بين التقارير المتوفرة")
    return issue.key, issue.detail


# ---------------------------------------------------------------- style ---
st.set_page_config(page_title="مراجعة جودة البيانات", page_icon="🔎", layout="wide")
st.markdown("""
<style>
html, body, .stApp *:not([data-testid="stIconMaterial"]):not(code) { font-family: 'IBM Plex Sans Arabic', 'SF Arabic', 'Geeza Pro', 'Segoe UI', 'Noto Sans Arabic', sans-serif !important; }
[data-testid="stVegaLiteChart"], .vega-embed { direction: ltr; }
.stApp, section[data-testid="stSidebar"] { direction: rtl; text-align: right; }
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; max-width: 1150px; }
.hero h1 { font-size: 1.9rem; margin: 0; color: #0f2a44; }
.hero p { color: #5b6b7b; margin: .2rem 0 1.2rem; font-size: 1.05rem; }
.kpis { display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 1.2rem; }
.kpi { background: #f6f8fb; border: 1px solid #e3e8ef; border-radius: 14px; padding: 14px 16px; }
.kpi .n { font-size: 1.9rem; font-weight: 700; color: #0f2a44; line-height: 1.1; }
.kpi .l { color: #5b6b7b; font-size: .9rem; }
.kpi.accent { background: #0f2a44; border-color: #0f2a44; }
.kpi.accent .n, .kpi.accent .l { color: #fff; }
.issue-title { font-size: 1.45rem; font-weight: 700; color: #0f2a44; margin: .3rem 0 0; }
.issue-sub { color: #5b6b7b; margin-bottom: .4rem; }
.agent { border-radius: 14px; padding: 16px 18px; background: #f6f8fb; border-right: 6px solid var(--c); }
.agent .h { font-weight: 600; color: #5b6b7b; font-size: .9rem; }
.agent .d { font-size: 1.35rem; font-weight: 700; color: #0f2a44; margin: .2rem 0; }
.pill { display: inline-block; padding: 2px 10px; border-radius: 999px; font-size: .8rem; color: #fff; background: var(--c); }
.agent .r { margin-top: .6rem; line-height: 1.8; color: #1d2b39; }
.done { background: #e8f5e9; color: #1b5e20; border-radius: 10px; padding: 8px 12px; margin-bottom: .6rem; }
.muted { color: #8a97a5; font-size: .8rem; }
</style>""", unsafe_allow_html=True)


# ----------------------------------------------------------------- data ---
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
    sugg = sugg.drop(columns=[c for c in ("check", "key", "created_at") if c in sugg]).rename(columns={"suggestion": "agent"})
    df = issues.merge(dec[["issue_id", "decision", "value", "note", "reviewer"]], on="issue_id", how="left")
    df = df.merge(sugg, on="issue_id", how="left").fillna("")
    for c in ("agent", "confidence", "reason", "model", "needs_human", "basis"):
        if c not in df:
            df[c] = ""
    return df, dec


def save(path, dec, issue_id, decision, value, note, reviewer, seconds, agent_suggestion):
    i = dec.index[dec.issue_id == issue_id][0]
    dec.loc[i, ["decision", "value", "note", "reviewer"]] = [decision, value, note, reviewer]
    dec.loc[i, EXTRA] = [datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S"), f"{seconds:.0f}",
                         agent_suggestion, str(agent_suggestion == decision) if agent_suggestion else ""]
    dec.to_csv(path, index=False)


# ---------------------------------------------------------------- chart ---
def chart(issue):
    cities, sectors = load_tables()
    if issue.check == "outlier":
        entity, week = issue.key.split(" | ")
        week = pd.Timestamp(week)
        t, col = (cities, "city") if entity in set(cities.city) else (sectors, "sectors")
        s = t[t[col] == entity].set_index("starting_date").sales_m_sar.sort_index()
        s = s[~s.index.duplicated()]
        win = slice(week - pd.Timedelta(weeks=14), week + pd.Timedelta(weeks=14))
        d = pd.DataFrame({"الأسبوع": s[win].index, "المبيعات": s[win].values,
                          "المعتاد": s.rolling(9, center=True, min_periods=3).median()[win].values})
        base = alt.Chart(d).encode(x=alt.X("الأسبوع:T", title=None, axis=alt.Axis(format="%b %Y", labelAngle=0)))
        line = base.mark_line(point=alt.OverlayMarkDef(size=30), color="#1f4e79", strokeWidth=2.5).encode(
            y=alt.Y("المبيعات:Q", title="مليون ريال / أسبوع"), tooltip=["الأسبوع:T", alt.Tooltip("المبيعات:Q", format=",.0f")])
        usual = base.mark_line(strokeDash=[6, 4], color="#9aa7b4").encode(y="المعتاد:Q")
        flag = alt.Chart(d[d["الأسبوع"] == week]).mark_point(size=260, filled=True, color="#d1495b").encode(
            x="الأسبوع:T", y="المبيعات:Q")
        return (usual + line + flag).properties(height=260)
    if issue.check == "name_mismatch":
        ctx = build_context(issue)
        a, b = ctx["name_in_csv"], ctx["closest_name_in_pdf"]
        d = pd.DataFrame({"الاسم": [f"{a} (كابسارك)", f"{b} (ساما)"],
                          "المبيعات": [ctx["weekly_sales_csv_last_8_weeks_m_sar"], ctx["weekly_sales_pdf_first_8_weeks_m_sar"]]})
        return alt.Chart(d).mark_bar(cornerRadiusEnd=6, size=28).encode(
            y=alt.Y("الاسم:N", title=None, sort=None, axis=alt.Axis(labelLimit=260, labelFontSize=13)), x=alt.X("المبيعات:Q", title="مبيعات أسبوعية عند التقاء المصدرين (مليون ريال)"),
            color=alt.Color("الاسم:N", legend=None, scale=alt.Scale(range=["#9fb3c8", "#1f4e79"])),
            tooltip=["الاسم", alt.Tooltip("المبيعات:Q", format=",.0f")]).properties(height=alt.Step(46), padding={"left": 24})
    return None


# -------------------------------------------------------------- sidebar ---
with st.sidebar:
    st.markdown("### الإعدادات")
    practice = st.toggle("وضع التجربة", value=True, help="يحفظ في نسخة منفصلة ولا يلمس قراراتك الحقيقية")
    path = decisions_path(practice)
    df, dec = load(path)
    real = pd.read_csv(REVIEW / "decisions.csv", dtype=str).fillna("")
    last = real.loc[real.reviewer != "", "reviewer"]
    reviewer = st.text_input("اسم المراجع", value=st.session_state.get("reviewer", last.iloc[-1] if len(last) else ""))
    st.session_state["reviewer"] = reviewer
    st.caption("القرارات تنحفظ في " + ("practice_decisions.csv" if practice else "decisions.csv"))
    st.caption("🔒 كل شي يشتغل على جهازك. الصفحة ما تحمّل شي من الإنترنت، ولا ترسل بيانات لأي مكان.")

if not (REVIEW / "agent_suggestions.csv").exists():
    st.warning("ما فيه اقتراحات بعد. شغّل أول: python -m agent.run")

# ----------------------------------------------------------------- top ---
n = len(df)
human = df[df.needs_human == "True"]
quick = df[df.needs_human == "False"]
done = (df.decision != "").sum()
st.markdown(f"""
<div class="hero"><h1>مراجعة جودة البيانات</h1><p>مبيعات نقاط البيع في السعودية · الإيجنت يقترح، وأنت تقرر</p></div>
<div class="kpis">
  <div class="kpi"><div class="n">{n}</div><div class="l">ملاحظة طلعتها الفحوصات</div></div>
  <div class="kpi"><div class="n">{len(quick)}</div><div class="l">فسّرها الإيجنت بسبب واضح</div></div>
  <div class="kpi accent"><div class="n">{len(human)}</div><div class="l">تحتاج قرارك</div></div>
  <div class="kpi"><div class="n">{done}<span style="font-size:1rem;color:#8a97a5"> / {n}</span></div><div class="l">تم القرار فيها</div></div>
</div>""", unsafe_allow_html=True)
st.progress(done / n)

views = {f"تحتاج قرارك ({len(human)})": "human", f"فسّرها الإيجنت ({len(quick)})": "quick", f"الكل ({n})": "all"}
view = views[st.segmented_control("اعرض", list(views), default=list(views)[0], label_visibility="collapsed")
             or list(views)[0]]

# -------------------------------------------------------- quick approval ---
if view == "quick":
    pending = quick[quick.decision == ""]
    with st.container(border=True):
        st.markdown(f"#### ⚡ {len(quick)} ملاحظة الإيجنت فسّرها بسبب واضح")
        st.caption("أغلبها أسابيع فيها رمضان أو عيد أو راتب، أو أسابيع تحرك فيها السوق كله. راجع الأسباب، واعتمدها مرة وحدة.")
        table = quick.assign(الملاحظة=[title_of(r)[0] for r in quick.itertuples()],
                             الاقتراح=quick.agent.map(DECISION), السبب=quick.reason,
                             الحالة=quick.decision.map(lambda x: "✓ تم" if x else "معلّقة"))
        st.dataframe(table[["الملاحظة", "الاقتراح", "السبب", "الحالة"]], hide_index=True, width="stretch", height=360)
        ok = st.checkbox("راجعت القائمة وأوافق على الاقتراحات", disabled=pending.empty)
        if st.button(f"اعتماد {len(pending)} اقتراح", type="primary", disabled=not (ok and reviewer and len(pending))):
            secs = (time.time() - st.session_state.get("quick_t0", time.time())) / max(len(pending), 1)
            for r in pending.itertuples():
                save(path, dec, r.issue_id, r.agent, "", "اعتماد جماعي بعد مراجعة القائمة", reviewer, secs, r.agent)
            st.rerun()
        st.session_state.setdefault("quick_t0", time.time())
        if not reviewer:
            st.caption("اكتب اسمك في الشريط الجانبي أول.")
    st.stop()

# ------------------------------------------------------------ one issue ---
items = human if view == "human" else df
if items.empty:
    st.success("ما فيه ملاحظات هنا 🎉")
    st.stop()
ids = items.issue_id.tolist()
key = f"pos_{view}"
pos = min(st.session_state.get(key, 0), len(ids) - 1)
issue = items[items.issue_id == ids[pos]].iloc[0]
if st.session_state.get("shown_id") != issue.issue_id:
    st.session_state["shown_id"], st.session_state["t0"] = issue.issue_id, time.time()

nav = st.columns([1, 6, 1])
if nav[0].button("→ السابقة", disabled=pos == 0, width="stretch"):
    st.session_state[key] = pos - 1; st.rerun()
nav[1].markdown(f"<div style='text-align:center;padding-top:6px;color:#5b6b7b'>ملاحظة {pos + 1} من {len(ids)}</div>",
                unsafe_allow_html=True)
if nav[2].button("التالية ←", disabled=pos >= len(ids) - 1, width="stretch"):
    st.session_state[key] = pos + 1; st.rerun()

with st.container(border=True):
    label, color = CHECK.get(issue.check, (issue.check, "gray"))
    t, sub = title_of(issue)
    st.badge(label, color=color)
    st.markdown(f"<div class='issue-title'>{t}</div><div class='issue-sub'>{sub}</div>", unsafe_allow_html=True)
    c = chart(issue)
    if c is not None:
        st.altair_chart(c, width="stretch")
    st.markdown(f"<div class='muted'>رقم الملاحظة: <bdi>{issue.issue_id}</bdi></div>", unsafe_allow_html=True)

left, right = st.columns(2, gap="medium")
with left:
    if issue.agent:
        conf, cc = CONF.get(issue.confidence, (issue.confidence, "#607d8b"))
        st.markdown(f"""<div class="agent" style="--c:{cc}">
            <div class="h">🤖 اقتراح الإيجنت</div>
            <div class="d">{DECISION.get(issue.agent, issue.agent)}</div>
            <span class="pill" style="--c:{cc}">{conf}</span>
            <div class="r">{html.escape(issue.reason)}</div></div>""", unsafe_allow_html=True)
    else:
        st.info("ما فيه اقتراح لهالملاحظة.")
    with st.expander("الحقائق اللي اعتمد عليها"):
        ctx = build_context(issue)
        rows = "".join(f"<tr><td style='color:#5b6b7b;padding:4px 0'>{FACTS[k]}</td>"
                       f"<td style='font-weight:600;padding:4px 12px'><bdi>{html.escape(str(v))}</bdi></td></tr>"
                       for k, v in ctx.items() if k in FACTS and v not in ("", None))
        st.markdown(f"<table style='width:100%;border:none'>{rows}</table>", unsafe_allow_html=True)

with right:
    with st.container(border=True):
        st.markdown("**👤 قرارك**")
        if issue.decision:
            st.markdown(f"<div class='done'>✓ القرار الحالي: {DECISION.get(issue.decision, issue.decision)} · "
                        f"{html.escape(issue.reviewer or '')}</div>", unsafe_allow_html=True)
        options = sorted(ALLOWED.get(issue.check, []))
        default = issue.decision or (issue.agent if issue.agent in options else None)
        decision = st.segmented_control("القرار", options, default=default, format_func=lambda o: DECISION.get(o, o),
                                        key=f"d_{issue.issue_id}", label_visibility="collapsed")
        value = st.text_input("الاسم الموحد", value=issue.value, key=f"v_{issue.issue_id}") if decision == "map" else ""
        note = st.text_input("ملاحظة (اختياري)", value=issue.note, key=f"n_{issue.issue_id}")
        if st.button("حفظ القرار", type="primary", width="stretch", disabled=not (reviewer and decision)):
            save(path, dec, issue.issue_id, decision, value, note, reviewer,
                 time.time() - st.session_state["t0"], issue.agent)
            st.toast("انحفظ ✓")
            if pos < len(ids) - 1:
                st.session_state[key] = pos + 1
            st.rerun()
        if not reviewer:
            st.caption("اكتب اسمك في الشريط الجانبي عشان ينحفظ القرار باسمك.")
