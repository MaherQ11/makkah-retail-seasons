"""Rule-based triage: works with no API key.

For each issue it proposes a decision, a confidence and a reason in simple Arabic.
High confidence means the facts clearly explain the issue; the reviewer can approve it quickly.
Anything that would change the data (map, exclude) or that the facts don't explain is sent to a person.
"""
from __future__ import annotations

from agent.labels import ar, ar_date

# Decisions the reviewer can record, per check (same list as notebook 03)
ALLOWED = {
    "name_mismatch": {"map", "separate"},
    "outlier": {"keep", "exclude"},
    "missing_weeks": {"document"},
}
EVENT_AR = {
    "last 10 days of Ramadan": "العشر الأواخر من رمضان", "Ramadan": "رمضان", "Eid al-Fitr": "عيد الفطر",
    "Hajj": "الحج", "Eid al-Adha": "عيد الأضحى", "salary week": "أسبوع الراتب", "COVID curfew": "حظر كورونا",
    "reopening after COVID curfew": "إعادة الفتح بعد كورونا", "Saudi National Day": "اليوم الوطني",
    "Founding Day": "يوم التأسيس", "school start": "بداية الدراسة", "White Friday sales": "تخفيضات الجمعة البيضاء",
    "year-end holidays": "إجازة نهاية السنة",
}


def _ar(events: str) -> str:
    return "، ".join(EVENT_AR.get(e.strip(), e.strip()) for e in events.split(",") if e.strip())


def triage(ctx: dict) -> dict:
    check = ctx["check"]

    if check == "missing_weeks":
        return dict(suggestion="document", confidence="high", needs_human=False, basis="report not published",
                    reason="ساما تخلي آخر 10 تقارير بس على موقعها، فهالأسابيع غير متوفرة. نوثّقها وما نعبّيها بأرقام من عندنا.")

    if check == "name_mismatch":
        sim, ratio = ctx["spelling_similarity"], ctx["level_ratio_pdf_to_csv"]
        a, b = ctx["name_in_csv"], ctx["closest_name_in_pdf"]
        if ratio is not None and sim >= 0.6 and 0.67 <= ratio <= 1.5:
            return dict(suggestion="map", confidence="medium", needs_human=True, basis="name: spelling + sales level",
                        reason=f"'{a}' و'{b}' متشابهة في الكتابة ({sim:.0%})، ومبيعاتهم الأسبوعية متقاربة عند نقطة التقاء المصدرين "
                               f"(النسبة {ratio:.2f}). غالبًا نفس المدينة، بس الدمج يغيّر البيانات فلازم تأكيدك.")
        if ratio is not None and not 0.67 <= ratio <= 1.5:
            return dict(suggestion="separate", confidence="medium", needs_human=True, basis="name: spelling + sales level",
                        reason=f"الاسمين متشابهين، بس حجم المبيعات مختلف كثير (النسبة {ratio:.2f})، "
                               f"فغالبًا ما يقصدون نفس الشي. مثلًا مجموعة 'أخرى' تغيّر تعريفها لما زاد عدد المدن.")
        return dict(suggestion="needs_review", confidence="low", needs_human=True, basis="not enough facts",
                    reason="ما فيه أرقام كافية للمقارنة بين الاسمين.")

    if check == "outlier":
        pct, share, events = ctx["pct_vs_neighbouring_weeks"], ctx["share_moving_same_way"], ctx["calendar_events"]
        direction = "أعلى" if pct > 0 else "أقل"
        base = f"{ar(ctx['entity'])}، أسبوع {ar_date(ctx['week'])}: {direction} من الأسابيع اللي حوله بـ {abs(pct):.0f}%."
        if events:
            return dict(suggestion="keep", confidence="high", needs_human=False, basis="calendar event",
                        reason=f"{base} الأسبوع فيه {_ar(events)}، وهذا يفسّر الحركة. رقم حقيقي، نبقيه.")
        if share >= 0.6:
            return dict(suggestion="keep", confidence="high", needs_human=False, basis="whole market moved",
                        reason=f"{base} وفي نفس الأسبوع {ctx['others_moving_same_way']} تحركوا بنفس الاتجاه، "
                               f"فهي حركة في السوق كله مو خطأ في رقم واحد. نبقيه.")
        if share >= 0.3:
            return dict(suggestion="keep", confidence="medium", needs_human=True, basis="part of market moved",
                        reason=f"{base} ما فيه مناسبة معروفة، بس {ctx['others_moving_same_way']} تحركوا بنفس الاتجاه. "
                               f"غالبًا حقيقي، يحتاج نظرة.")
        return dict(suggestion="needs_review", confidence="low", needs_human=True, basis="not explained",
                    reason=f"{base} ما فيه مناسبة معروفة، والباقين ما تحركوا مثله. راجع التقرير الأصلي لهالأسبوع.")

    return dict(suggestion="needs_review", confidence="low", needs_human=True, basis="unknown check", reason="نوع ملاحظة غير معروف.")
