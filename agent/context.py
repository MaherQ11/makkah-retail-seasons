"""Gather the facts a reviewer needs to judge one issue.

The checks in dq/checks.py say *what* looks wrong. This module adds *why it might be*:
the value against its neighbouring weeks, the calendar events of that week, and whether
the rest of the market moved the same way. The agent (rules or LLM) reasons only from these facts.
"""
from __future__ import annotations

import difflib
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd

from dq.checks import _name_key

INTERIM = Path("data/interim")


@lru_cache(maxsize=1)
def load_tables():
    cities = pd.read_csv(INTERIM / "cities_weekly.csv", parse_dates=["starting_date"])
    sectors = pd.read_csv(INTERIM / "sectors_weekly.csv", parse_dates=["starting_date"])
    cities["city"] = cities["city"].astype(str)
    return cities, sectors


def _vs_neighbours(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """% difference of every week from the median of its 9 neighbouring weeks, per entity."""
    df = df.sort_values("starting_date").copy()
    med = df.groupby(col)["sales_m_sar"].transform(lambda s: s.rolling(9, center=True, min_periods=3).median())
    df["pct_vs_neighbours"] = (df["sales_m_sar"] / med - 1) * 100
    return df


@lru_cache(maxsize=1)
def _moves():
    cities, sectors = load_tables()
    return _vs_neighbours(cities, "city"), _vs_neighbours(sectors, "sectors")


def outlier_context(issue: pd.Series) -> dict:
    entity, week = issue["key"].split(" | ")
    week = pd.Timestamp(week)
    city_moves, sector_moves = _moves()
    is_city = entity in set(city_moves.city)
    table, col = (city_moves, "city") if is_city else (sector_moves, "sectors")

    row = table[(table[col] == entity) & (table.starting_date == week)].iloc[0]
    same_week = table[(table.starting_date == week) & (table[col] != entity)].dropna(subset=["pct_vs_neighbours"])
    up = row.pct_vs_neighbours > 0
    same_dir = same_week[(same_week.pct_vs_neighbours > 10) if up else (same_week.pct_vs_neighbours < -10)]

    detail = issue["detail"]
    events = detail.split(" — during ")[1] if " — during " in detail else ""
    return {
        "check": "outlier",
        "entity": entity,
        "entity_type": "city" if is_city else "sector",
        "week": f"{week:%Y-%m-%d}",
        "value_m_sar": round(float(row.sales_m_sar), 1),
        "pct_vs_neighbouring_weeks": round(float(row.pct_vs_neighbours), 0),
        "calendar_events": events,
        "others_moving_same_way": f"{len(same_dir)} من {len(same_week)}",
        "share_moving_same_way": round(len(same_dir) / max(len(same_week), 1), 2),
        "median_move_of_others_pct": round(float(same_week.pct_vs_neighbours.median()), 0) if len(same_week) else None,
        "source": row.get("source", "kapsarc_csv") if is_city else "kapsarc_csv",
    }


def name_context(issue: pd.Series) -> dict:
    """Compare the two names, and their sales level at the point where the sources meet."""
    cities, _ = load_tables()
    a = issue["key"]
    b = issue["evidence"].split("'")[1] if "'" in issue["evidence"] else ""
    csv = cities[(cities.city == a) & (cities.source == "kapsarc_csv")].sort_values("starting_date")
    pdf = cities[(cities.city == b) & (cities.source == "sama_pdf")].sort_values("starting_date")
    level_a = csv.sales_m_sar.tail(8).median() if len(csv) else np.nan
    level_b = pdf.sales_m_sar.head(8).median() if len(pdf) else np.nan
    ratio = level_b / level_a if level_a and level_b else np.nan
    return {
        "check": "name_mismatch",
        "name_in_csv": a,
        "closest_name_in_pdf": b,
        "spelling_similarity": round(difflib.SequenceMatcher(None, _name_key(a), _name_key(b)).ratio(), 2),
        "weekly_sales_csv_last_8_weeks_m_sar": round(float(level_a), 1) if level_a == level_a else None,
        "weekly_sales_pdf_first_8_weeks_m_sar": round(float(level_b), 1) if level_b == level_b else None,
        "level_ratio_pdf_to_csv": round(float(ratio), 2) if ratio == ratio else None,
        "note": "CSV lists 11 cities + 'Other'; PDF lists ~60 cities + 'Others'",
    }


def missing_context(issue: pd.Series) -> dict:
    return {
        "check": "missing_weeks",
        "series": issue["table"],
        "missing_before": issue["key"],
        "detail": issue["detail"],
        "note": "SAMA's website keeps only its 10 latest weekly reports",
    }


def build_context(issue: pd.Series) -> dict:
    return {"outlier": outlier_context, "name_mismatch": name_context,
            "missing_weeks": missing_context}.get(issue["check"], lambda i: {"check": i["check"], "detail": i["detail"]})(issue)
