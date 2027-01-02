"""Streamlit entrypoint for the GBI Strategic Partnership & Evaluation Engine.

Designed to sit alongside the existing Dash app (`app.py`) in the repository root
without renaming, modifying, or deleting any existing files or breaking Dash CI tests.
Reads directly from `gbi_master_database.csv` (falling back to `data/gbi_programs.json`),
`data/economic_context.json`, and `theme_tokens.py`.
"""

from __future__ import annotations

import csv
import datetime
import io
import json
import os
import re
from collections.abc import Sequence
from urllib.parse import urlparse

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

from theme_tokens import (
    ACCESSIBLE_CHART_PALETTE,
    ACCESSIBLE_PLASMA_SCALE,
    ACCESSIBLE_REDS_SCALE,
    ACCESSIBLE_VIRIDIS_SCALE,
    MAP_HALO_COLOR,
    MAP_HALO_OPACITY,
    MAP_HALO_SIZE_DELTA,
    MAP_MARKER_OPACITY,
    UI_COLORS,
)

# ---------------------------------------------------------
# 0. Paths, Constants & Domain Configuration
# ---------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, "gbi_master_database.csv")
PROGRAMS_JSON_FILENAME = os.path.join(BASE_DIR, "data", "gbi_programs.json")
ECONOMIC_CONTEXT_FILENAME = os.path.join(BASE_DIR, "data", "economic_context.json")
STALE_THRESHOLD_DAYS = 180

REQUIRED_COLUMNS = (
    "Jurisdiction",
    "Lat",
    "Lon",
    "Status",
    "Need_Index",
    "Viability_Score",
    "Funding_Category",
    "Funding_Detail",
    "Demographic",
    "Intake_Partner",
    "Disbursement_Partner",
    "Vendor_Rationale",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Monthly_Amount_Min",
    "Monthly_Amount_Max",
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Rationale",
    "Eval_Link",
    "Last_Verified_Date",
    "Source_URL",
)

FULL_EXPORT_COLUMNS: tuple[str, ...] = (
    "Jurisdiction",
    "Lat",
    "Lon",
    "Status",
    "Need_Index",
    "Viability_Score",
    "Funding_Category",
    "Funding_Detail",
    "Demographic",
    "Intake_Partner",
    "Disbursement_Partner",
    "Vendor_Rationale",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Monthly_Amount_Min",
    "Monthly_Amount_Max",
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Rationale",
    "Deployment_Playbook",
    "Effectiveness_Score",
    "Eval_Summary",
    "Eval_Link",
    "Last_Verified_Date",
    "Source_URL",
    "Opportunity_Score",
)

TABLE_COLUMNS = [
    "Jurisdiction",
    "Status",
    "Timeline",
    "Intake_Partner",
    "Disbursement_Partner",
    "Funding_Category",
    "Demographic",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Opportunity_Score",
    "Effectiveness_Score",
]

TIMELINE_PRESENT_END_DATE = datetime.date(2026, 12, 31)
PAYMENT_RANGE_MIN = 350
PAYMENT_RANGE_MAX = 1000
DEFAULT_PAYMENT_RANGE = (PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX)
COHORT_RANGE_MIN = 25
COHORT_RANGE_MAX = 5000
DEFAULT_COHORT_RANGE = (COHORT_RANGE_MIN, COHORT_RANGE_MAX)
LAUNCH_YEAR_MIN = 2018
LAUNCH_YEAR_MAX = 2027
DEFAULT_LAUNCH_YEAR_RANGE = (LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX)

DEFAULT_METRIC = "Opportunity_Score"
DEFAULT_PRIMARY_VIEW = "Geographic Map"
PRIMARY_VIEW_TO_PARAM = {
    "Geographic Map": "map",
    "Pilot Timelines": "timeline",
    "Outcomes Synthesis": "outcomes",
}
PARAM_TO_PRIMARY_VIEW = {v: k for k, v in PRIMARY_VIEW_TO_PARAM.items()}

EXCLUDED_PARTNERS = {"Unknown", "Pending RFP"}
MAX_PINNED_PILOTS = 4

PARTNER_LAYER_CONFIG = {
    "Intake_Partner": {
        "label": "Intake Software",
        "title": "Verified Market Share: Guaranteed Income Intake Providers",
        "partner_label": "Intake Partner",
        "header": "Verified Intake Market Share",
        "subtitle": "Analyzing verified technology platforms managing municipal guaranteed income pilot intake.",
        "color": ACCESSIBLE_CHART_PALETTE[0],
    },
    "Disbursement_Partner": {
        "label": "Disbursement Fintech",
        "title": "Verified Market Share: Fintech & Disbursement Partners",
        "partner_label": "Disbursement Partner",
        "header": "Verified Disbursement Partner Share",
        "subtitle": "Comparing verified fintech and disbursement partners executing direct cash transfers.",
        "color": ACCESSIBLE_CHART_PALETTE[2],
    },
}

METRIC_OPTIONS = {
    "Opportunity_Score": "Proactive Pipeline (Opportunity Score)",
    "Need_Index": "Gap Analysis (Structural Need Index)",
    "Viability_Score": "Launch Viability (Risk Score)",
    "Cohort_Size": "Program Scale (Cohort Size Area)",
    "Effectiveness_Score": "Program Effectiveness (Evaluation Score)",
}

METRIC_LEGEND_LABELS = {
    "Need_Index": "Structural Need Index (0-100)",
    "Viability_Score": "Launch Viability Score (0-100)",
    "Opportunity_Score": "Opportunity Score (0-100)",
    "Cohort_Size": "Program Scale (Cohort Size)",
    "Effectiveness_Score": "Program Effectiveness (Evaluation Score)",
}

METRIC_HOVER_LABELS = {
    "Need_Index": "Structural Need Index",
    "Viability_Score": "Launch Viability Score",
    "Opportunity_Score": "Opportunity Score",
    "Cohort_Size": "Program Scale (Cohort Size)",
    "Effectiveness_Score": "Effectiveness Score",
}

STATUS_COLOR_MAP = {
    "Active Pilot": ACCESSIBLE_CHART_PALETTE[0],
    "Target Opportunity": ACCESSIBLE_CHART_PALETTE[1],
    "Completed": ACCESSIBLE_CHART_PALETTE[2],
    "Banned / Blocked": ACCESSIBLE_CHART_PALETTE[3],
}

STATUS_SYMBOL_MAP = {
    "Active Pilot": "circle",
    "Target Opportunity": "diamond",
    "Completed": "square",
    "Banned / Blocked": "triangle-up",
}

OUTCOME_THEMES: tuple[str, ...] = (
    "Housing Stability",
    "Food Security",
    "Employment",
    "Mental Health and Stress",
    "Debt and Savings",
    "Healthcare and Childcare",
)

OUTCOME_THEME_PATTERNS: dict[str, re.Pattern[str]] = {
    "Housing Stability": re.compile(
        r"\b(housing|housed|rent|homelessness|utility|utilities)\b", re.IGNORECASE
    ),
    "Food Security": re.compile(r"\b(food|nutrition|groceries)\b", re.IGNORECASE),
    "Employment": re.compile(r"\b(employment|workforce|jobs?|career)\b", re.IGNORECASE),
    "Mental Health and Stress": re.compile(
        r"\b(stress|psychological|distress|depressive|mental health|anxiety)\b", re.IGNORECASE
    ),
    "Debt and Savings": re.compile(
        r"\b(debt|(?<!cost )savings?|credit|payday loan|solvency|bank account|income volatility)\b",
        re.IGNORECASE,
    ),
    "Healthcare and Childcare": re.compile(
        r"\b(health ?care|child ?care|children|medical)\b", re.IGNORECASE
    ),
}

POLICY_GLOSSARY = [
    (
        "GBI",
        "Guaranteed Basic Income — recurring, unconditional cash payments targeted to specific low-income or vulnerable populations.",
    ),
    (
        "UBI",
        "Universal Basic Income — recurring, unconditional cash payments provided to all residents regardless of income.",
    ),
    (
        "ARPA",
        "American Rescue Plan Act — 2021 federal fiscal recovery funding commonly used by cities and counties to launch guaranteed income pilots.",
    ),
    (
        "ALICE",
        "Asset Limited, Income Constrained, Employed — households earning above the federal poverty level that still struggle to afford basic necessities.",
    ),
    (
        "CGIR",
        "Center for Guaranteed Income Research — University of Pennsylvania research center conducting independent evaluations of U.S. pilots.",
    ),
    (
        "TANF",
        "Temporary Assistance for Needy Families — federal block grant funding state and local cash assistance programs for low-income families.",
    ),
    (
        "RFP",
        "Request for Proposals — formal municipal procurement solicitation used to select software or disbursement vendors.",
    ),
    (
        "RCT",
        "Randomized Controlled Trial — experimental evaluation comparing cash recipients against a randomized control group.",
    ),
]

_MONTH_MAP: dict[str, int] = {
    "jan": 1, "january": 1,
    "feb": 2, "february": 2,
    "mar": 3, "march": 3,
    "apr": 4, "april": 4,
    "may": 5,
    "jun": 6, "june": 6,
    "jul": 7, "july": 7,
    "aug": 8, "august": 8,
    "sep": 9, "sept": 9, "september": 9,
    "oct": 10, "october": 10,
    "nov": 11, "november": 11,
    "dec": 12, "december": 12,
}

_MONTH_YEAR_RE = re.compile(r"^([A-Za-z]+)\s+(\d{4})$")
_YEAR_ONLY_RE = re.compile(r"^(\d{4})$")
_PROPOSED_RE = re.compile(r"proposed\s+(\d{4})(?:\s*/\s*(\d{4}))?", re.IGNORECASE)
_HALTED_RE = re.compile(r"(?:halted|terminated)\s+(\d{4})", re.IGNORECASE)
_TIMELINE_SPLIT_RE = re.compile(r"\s*(?:\u2013|\u2014|-)\s*")
_RECURRING_RATE_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:/\s*mo(?:nth)?|per\s+month|monthly)\b",
    re.IGNORECASE,
)
_RANGE_RATE_RE = re.compile(
    r"\$\s*([\d,]+(?:\.\d+)?)\s*(?:-|\u2013|\u2014|\bto\b)\s*\$?\s*([\d,]+(?:\.\d+)?)",
    re.IGNORECASE,
)
_SIMPLE_DOLLAR_RE = re.compile(r"^\$\s*([\d,]+(?:\.\d+)?)$")
_ANY_DOLLAR_RE = re.compile(r"\$\s*([\d,]+(?:\.\d+)?)")
_URL_RANGE_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[-,]\s*([+-]?\d+(?:\.\d+)?)\s*$")


# ---------------------------------------------------------
# 1. Pure Parsing, Loading & Calculation Helpers
# ---------------------------------------------------------
def _is_populated(value) -> bool:
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _is_safe_http_url(url) -> bool:
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value) -> str:
    num = float(value)
    return str(int(num)) if num.is_integer() else f"{num:.1f}"


def _last_day_of_month(year: int, month: int) -> int:
    if month == 12:
        return 31
    return (datetime.date(year, month + 1, 1) - datetime.timedelta(days=1)).day


def _parse_date_token(token: str, *, is_end: bool = False) -> datetime.date | None:
    cleaned = token.strip()
    if not cleaned:
        return None
    m_my = _MONTH_YEAR_RE.match(cleaned)
    if m_my:
        month = _MONTH_MAP.get(m_my.group(1).lower())
        year = int(m_my.group(2))
        if month is not None:
            day = _last_day_of_month(year, month) if is_end else 1
            return datetime.date(year, month, day)
    m_y = _YEAR_ONLY_RE.match(cleaned)
    if m_y:
        year = int(m_y.group(1))
        return datetime.date(year, 12, 31) if is_end else datetime.date(year, 1, 1)
    return None


def parse_timeline_entry(
    raw_timeline,
    reference_date: datetime.date | None = None,
) -> dict:
    """Parse a Timeline string into structured dates, launch year, category, and milestone flag."""
    ref_end = reference_date or TIMELINE_PRESENT_END_DATE
    text = "" if pd.isna(raw_timeline) else str(raw_timeline).strip()
    if not text:
        return {
            "Timeline_Start": None,
            "Timeline_End": None,
            "Launch_Year": None,
            "Timeline_Category": "Unknown",
            "Timeline_Is_Milestone": True,
        }

    m_proposed = _PROPOSED_RE.search(text)
    if m_proposed:
        start_year = int(m_proposed.group(1))
        end_year = int(m_proposed.group(2)) if m_proposed.group(2) else start_year
        return {
            "Timeline_Start": datetime.date(start_year, 1, 1),
            "Timeline_End": datetime.date(end_year, 12, 31),
            "Launch_Year": start_year,
            "Timeline_Category": "Proposed",
            "Timeline_Is_Milestone": True,
        }

    m_halted = _HALTED_RE.search(text)
    if m_halted:
        year = int(m_halted.group(1))
        return {
            "Timeline_Start": datetime.date(year, 1, 1),
            "Timeline_End": datetime.date(year, 12, 31),
            "Launch_Year": year,
            "Timeline_Category": "Halted",
            "Timeline_Is_Milestone": True,
        }

    parts = _TIMELINE_SPLIT_RE.split(text, maxsplit=1)
    if len(parts) == 2:
        start_str, end_str = parts[0].strip(), parts[1].strip()
        start_date = _parse_date_token(start_str, is_end=False)
        if "present" in end_str.lower():
            if start_date is not None:
                end_date = max(ref_end, start_date + datetime.timedelta(days=30))
                return {
                    "Timeline_Start": start_date,
                    "Timeline_End": end_date,
                    "Launch_Year": start_date.year,
                    "Timeline_Category": "Ongoing",
                    "Timeline_Is_Milestone": False,
                }
        else:
            end_date = _parse_date_token(end_str, is_end=True)
            if start_date is not None and end_date is not None:
                if end_date < start_date:
                    end_date = start_date
                return {
                    "Timeline_Start": start_date,
                    "Timeline_End": end_date,
                    "Launch_Year": start_date.year,
                    "Timeline_Category": "Completed",
                    "Timeline_Is_Milestone": False,
                }

    years = re.findall(r"\b(20\d{2})\b", text)
    if years:
        start_year = int(years[0])
        end_year = int(years[-1])
        return {
            "Timeline_Start": datetime.date(start_year, 1, 1),
            "Timeline_End": datetime.date(end_year, 12, 31),
            "Launch_Year": start_year,
            "Timeline_Category": "Completed",
            "Timeline_Is_Milestone": start_year == end_year,
        }

    return {
        "Timeline_Start": None,
        "Timeline_End": None,
        "Launch_Year": None,
        "Timeline_Category": "Unknown",
        "Timeline_Is_Milestone": True,
    }


def extract_outcome_themes(eval_summary) -> tuple[str, ...]:
    if not _is_populated(eval_summary):
        return ()
    text = str(eval_summary).strip()
    return tuple(
        theme for theme in OUTCOME_THEMES if OUTCOME_THEME_PATTERNS[theme].search(text) is not None
    )


def _to_float_dollar(num_text: str) -> float:
    return float(num_text.replace(",", ""))


def parse_monthly_disbursement(raw_value) -> tuple[float | None, bool]:
    if not _is_populated(raw_value):
        return None, True

    text = re.sub(r"\s+", " ", str(raw_value).strip())
    lower = text.lower()
    if "tbd" in lower or lower in {"n/a", "na", "unknown", "none"}:
        return None, True

    simple_match = _SIMPLE_DOLLAR_RE.match(text)
    if simple_match:
        return _to_float_dollar(simple_match.group(1)), False

    recurring_match = _RECURRING_RATE_RE.search(text)
    if recurring_match:
        amount = _to_float_dollar(recurring_match.group(1))
        is_compound = recurring_match.start() > 0 or recurring_match.end() < len(text)
        return amount, is_compound

    range_match = _RANGE_RATE_RE.search(text)
    if range_match:
        low = _to_float_dollar(range_match.group(1))
        high = _to_float_dollar(range_match.group(2))
        return (low + high) / 2.0, True

    any_match = _ANY_DOLLAR_RE.search(text)
    if any_match:
        return _to_float_dollar(any_match.group(1)), True

    return None, True


def load_dataset(
    csv_path: str = CSV_FILENAME,
    json_fallback_path: str = PROGRAMS_JSON_FILENAME,
) -> pd.DataFrame:
    """Load the GBI dataset read-only from CSV (or fallback JSON) and compute derived fields."""
    if os.path.exists(csv_path):
        dataframe = pd.read_csv(csv_path)
    elif os.path.exists(json_fallback_path):
        with open(json_fallback_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        programs = payload.get("programs", []) if isinstance(payload, dict) else payload
        dataframe = pd.DataFrame(programs)
    else:
        raise FileNotFoundError(
            f"Required GBI dataset not found at '{csv_path}' or '{json_fallback_path}'."
        )

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset is missing required column(s): {', '.join(missing_columns)}"
        )

    for num_col in (
        "Lat",
        "Lon",
        "Need_Index",
        "Viability_Score",
        "Cohort_Size",
        "Monthly_Amount_Min",
        "Monthly_Amount_Max",
        "Effectiveness_Score",
    ):
        if num_col in dataframe.columns:
            dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors="coerce")

    dataframe["Opportunity_Score"] = (
        (dataframe["Viability_Score"] * 0.6) + (dataframe["Need_Index"] * 0.4)
    ).round(1)

    eval_summaries = (
        dataframe["Eval_Summary"]
        if "Eval_Summary" in dataframe.columns
        else pd.Series([None] * len(dataframe))
    )
    dataframe["Outcome_Themes"] = [extract_outcome_themes(v) for v in eval_summaries]

    parsed_timelines = [parse_timeline_entry(v) for v in dataframe["Timeline"]]
    dataframe["Timeline_Start"] = [p["Timeline_Start"] for p in parsed_timelines]
    dataframe["Timeline_End"] = [p["Timeline_End"] for p in parsed_timelines]
    dataframe["Launch_Year"] = pd.to_numeric(
        [p["Launch_Year"] for p in parsed_timelines], errors="coerce"
    )
    dataframe["Timeline_Category"] = [p["Timeline_Category"] for p in parsed_timelines]
    dataframe["Timeline_Is_Milestone"] = [p["Timeline_Is_Milestone"] for p in parsed_timelines]
    return dataframe


def load_economic_context(json_path: str = ECONOMIC_CONTEXT_FILENAME) -> dict:
    """Load static BLS macroeconomic context and policy markers with a safe empty fallback."""
    empty_fallback: dict = {"metadata": {}, "series": [], "policy_markers": []}
    if not json_path or not os.path.exists(json_path):
        return empty_fallback

    try:
        with open(json_path, encoding="utf-8") as fh:
            payload = json.load(fh)
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return empty_fallback

    if not isinstance(payload, dict):
        return empty_fallback

    metadata = payload.get("metadata") if isinstance(payload.get("metadata"), dict) else {}
    valid_series: list[dict] = []
    if isinstance(payload.get("series"), list):
        for entry in payload["series"]:
            if not isinstance(entry, dict):
                continue
            date_val = entry.get("date")
            unemp = entry.get("unemployment_rate")
            cpi = entry.get("cpi_yoy_inflation")
            if (
                isinstance(date_val, str)
                and date_val.strip()
                and isinstance(unemp, (int, float))
                and not isinstance(unemp, bool)
                and isinstance(cpi, (int, float))
                and not isinstance(cpi, bool)
            ):
                q_val = entry.get("quarter")
                valid_series.append(
                    {
                        "date": date_val.strip(),
                        "quarter": q_val.strip()
                        if isinstance(q_val, str) and q_val.strip()
                        else date_val.strip(),
                        "unemployment_rate": float(unemp),
                        "cpi_yoy_inflation": float(cpi),
                    }
                )

    valid_markers: list[dict] = []
    if isinstance(payload.get("policy_markers"), list):
        for marker in payload["policy_markers"]:
            if not isinstance(marker, dict):
                continue
            date_val = marker.get("date")
            label_val = marker.get("label")
            if (
                isinstance(date_val, str)
                and date_val.strip()
                and isinstance(label_val, str)
                and label_val.strip()
            ):
                short_val = marker.get("short_label")
                desc_val = marker.get("description")
                valid_markers.append(
                    {
                        "date": date_val.strip(),
                        "label": label_val.strip(),
                        "short_label": short_val.strip()
                        if isinstance(short_val, str) and short_val.strip()
                        else label_val.strip(),
                        "description": desc_val.strip() if isinstance(desc_val, str) else "",
                    }
                )

    return {
        "metadata": metadata,
        "series": valid_series,
        "policy_markers": valid_markers,
    }


def compute_freshness_summary(
    dataframe: pd.DataFrame,
    today: datetime.date | None = None,
    stale_threshold_days: int = STALE_THRESHOLD_DAYS,
) -> dict:
    ref_date = today or datetime.date.today()
    parsed_dates = []
    stale_count = 0

    for raw_val in dataframe["Last_Verified_Date"]:
        text = "" if pd.isna(raw_val) else str(raw_val).strip()
        try:
            verified_date = datetime.date.fromisoformat(text)
            parsed_dates.append(verified_date)
            if (ref_date - verified_date).days > stale_threshold_days:
                stale_count += 1
        except ValueError:
            stale_count += 1

    latest_date = max(parsed_dates).isoformat() if parsed_dates else "Unknown"
    oldest_date = min(parsed_dates).isoformat() if parsed_dates else "Unknown"
    return {
        "latest_date": latest_date,
        "oldest_date": oldest_date,
        "stale_count": stale_count,
        "total_count": len(dataframe),
        "stale_threshold_days": stale_threshold_days,
    }


def is_record_stale(
    verified_date_value,
    today: datetime.date | None = None,
    stale_threshold_days: int = STALE_THRESHOLD_DAYS,
) -> bool:
    ref_date = today or datetime.date.today()
    text = "" if pd.isna(verified_date_value) else str(verified_date_value).strip()
    try:
        verified_date = datetime.date.fromisoformat(text)
    except ValueError:
        return True
    return (ref_date - verified_date).days > stale_threshold_days


def filter_dataframe(
    base_df: pd.DataFrame,
    selected_statuses: Sequence[str],
    selected_demos: Sequence[str],
    selected_funding: Sequence[str],
    payment_range: tuple[int, int] = DEFAULT_PAYMENT_RANGE,
    include_unspecified: bool = True,
    cohort_range: tuple[int, int] = DEFAULT_COHORT_RANGE,
    launch_year_range: tuple[int, int] = DEFAULT_LAUNCH_YEAR_RANGE,
    evaluated_only: bool = False,
    selected_themes: Sequence[str] = (),
) -> pd.DataFrame:
    statuses = list(selected_statuses)
    demos = list(selected_demos) if selected_demos else base_df["Demographic"].dropna().unique().tolist()
    funding = (
        list(selected_funding)
        if selected_funding
        else base_df["Funding_Category"].dropna().unique().tolist()
    )

    pay_low, pay_high = payment_range
    cohort_low, cohort_high = cohort_range
    year_low, year_high = launch_year_range

    has_payment = base_df["Monthly_Amount_Min"].notna() & base_df["Monthly_Amount_Max"].notna()
    payment_match = (
        has_payment
        & (base_df["Monthly_Amount_Max"] >= pay_low)
        & (base_df["Monthly_Amount_Min"] <= pay_high)
    )
    payment_mask = (payment_match | (~has_payment)) if include_unspecified else payment_match

    cohort_mask = base_df["Cohort_Size"].between(cohort_low, cohort_high, inclusive="both")
    year_mask = base_df["Launch_Year"].between(year_low, year_high, inclusive="both")
    eval_mask = (
        base_df["Effectiveness_Score"].notna()
        if evaluated_only
        else pd.Series(True, index=base_df.index)
    )
    if selected_themes:
        theme_set = set(selected_themes)
        theme_mask = base_df["Outcome_Themes"].apply(
            lambda row_themes: bool(theme_set.intersection(row_themes))
        )
    else:
        theme_mask = pd.Series(True, index=base_df.index)

    return base_df[
        (base_df["Status"].isin(statuses))
        & (base_df["Demographic"].isin(demos))
        & (base_df["Funding_Category"].isin(funding))
        & payment_mask
        & cohort_mask
        & year_mask
        & eval_mask
        & theme_mask
    ].copy()


def compute_kpis(filtered_df: pd.DataFrame) -> dict:
    pilot_count = len(filtered_df)
    if pilot_count == 0:
        return {
            "pilot_count": 0,
            "total_cohort": 0,
            "avg_disbursement": None,
            "valid_disbursement_count": 0,
            "non_standard_disbursement_count": 0,
            "avg_opportunity_score": None,
            "avg_effectiveness_score": None,
            "evaluated_count": 0,
        }

    total_cohort = int(filtered_df["Cohort_Size"].fillna(0).sum())
    parsed_amounts = []
    non_standard_count = 0
    for raw_val in filtered_df["Disbursement_Monthly"]:
        amount, is_non_standard = parse_monthly_disbursement(raw_val)
        if amount is not None:
            parsed_amounts.append(amount)
        if is_non_standard:
            non_standard_count += 1

    avg_disbursement = (sum(parsed_amounts) / len(parsed_amounts)) if parsed_amounts else None
    opp_series = filtered_df["Opportunity_Score"].dropna()
    avg_opp = float(opp_series.mean()) if not opp_series.empty else None
    eff_series = filtered_df["Effectiveness_Score"].dropna()
    avg_eff = float(eff_series.mean()) if not eff_series.empty else None

    return {
        "pilot_count": pilot_count,
        "total_cohort": total_cohort,
        "avg_disbursement": avg_disbursement,
        "valid_disbursement_count": len(parsed_amounts),
        "non_standard_disbursement_count": non_standard_count,
        "avg_opportunity_score": avg_opp,
        "avg_effectiveness_score": avg_eff,
        "evaluated_count": len(eff_series),
    }


def _get_evaluated_subset(filtered_df: pd.DataFrame) -> pd.DataFrame:
    if filtered_df is None or filtered_df.empty:
        return filtered_df.iloc[0:0].copy()
    return filtered_df[filtered_df["Effectiveness_Score"].notna()].copy()


def _compute_outcome_theme_counts(evaluated_df: pd.DataFrame) -> pd.DataFrame:
    total_eval = len(evaluated_df)
    rows = []
    for theme in OUTCOME_THEMES:
        count = (
            sum(1 for items in evaluated_df["Outcome_Themes"] if theme in items)
            if total_eval > 0
            else 0
        )
        share = round((count / total_eval) * 100, 1) if total_eval > 0 else 0.0
        rows.append({"Outcome_Theme": theme, "Pilots": count, "Share_Pct": share})
    return (
        pd.DataFrame(rows)
        .sort_values(by=["Pilots", "Outcome_Theme"], ascending=[False, True])
        .reset_index(drop=True)
    )


def _dataframe_to_csv_string(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    export_cols = [c for c in columns if c in frame.columns]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(export_cols)
    for _, row in frame[export_cols].iterrows():
        writer.writerow(["" if pd.isna(row[c]) else row[c] for c in export_cols])
    return buffer.getvalue()


def get_pinned_dataframe(base_df: pd.DataFrame, pinned_pilots: Sequence[str]) -> pd.DataFrame:
    matched = []
    for name in pinned_pilots:
        rows = base_df[base_df["Jurisdiction"] == name]
        if not rows.empty:
            matched.append(rows.iloc[0])
    if not matched:
        return base_df.iloc[0:0].copy()
    return pd.DataFrame(matched)


def build_cited_comparison_markdown(
    base_df: pd.DataFrame,
    pinned_pilots: Sequence[str],
    latest_verified_date: str,
) -> str:
    pinned_df = get_pinned_dataframe(base_df, pinned_pilots)
    if pinned_df.empty:
        return ""

    def _cell(val, fallback="N/A"):
        if not _is_populated(val):
            return fallback
        return str(val).strip().replace("|", "\\|").replace("\n", " ")

    lines = [
        "# Guaranteed Basic Income (GBI) Cited Pilot Comparison Brief",
        "",
        f"Pinned Pilots: {len(pinned_df)} · Latest Dataset Verification: {latest_verified_date}",
        "",
        "## Side-by-Side Summary",
        "",
        "| Jurisdiction | Status | Demographic | Cohort Size | Monthly Disbursement | Timeline | Funding Category | Opportunity Score | Effectiveness Score | Last Verified Date |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in pinned_df.iterrows():
        cohort_str = (
            f"{round(float(row['Cohort_Size'])):,}" if _is_populated(row["Cohort_Size"]) else "N/A"
        )
        opp_str = (
            f"{_format_score(row['Opportunity_Score'])}/100"
            if _is_populated(row["Opportunity_Score"])
            else "N/A"
        )
        eff_str = (
            f"{_format_score(row['Effectiveness_Score'])}/100"
            if _is_populated(row["Effectiveness_Score"])
            else "Not yet evaluated"
        )
        lines.append(
            f"| {_cell(row['Jurisdiction'])} | {_cell(row['Status'])} | {_cell(row['Demographic'])} "
            f"| {cohort_str} | {_cell(row['Disbursement_Monthly'])} | {_cell(row['Timeline'])} "
            f"| {_cell(row['Funding_Category'])} | {opp_str} | {eff_str} "
            f"| {_cell(row['Last_Verified_Date'], fallback='Unknown')} |"
        )

    lines.extend(["", "## Evaluation Findings & Verified Sources", ""])
    for _, row in pinned_df.iterrows():
        jurisdiction = _cell(row["Jurisdiction"])
        eval_summary = _cell(row.get("Eval_Summary"), fallback="Not yet evaluated")
        eval_link = (
            str(row.get("Eval_Link")).strip()
            if _is_safe_http_url(row.get("Eval_Link"))
            else "Not yet evaluated"
        )
        source_url = (
            str(row.get("Source_URL")).strip()
            if _is_safe_http_url(row.get("Source_URL"))
            else "N/A"
        )
        verified_date = _cell(row.get("Last_Verified_Date"), fallback="Unknown")
        lines.extend(
            [
                f"### {jurisdiction}",
                f"- **Eval_Summary**: {eval_summary}",
                f"- **Eval_Link**: {eval_link}",
                f"- **Source_URL**: {source_url}",
                f"- **Last_Verified_Date**: {verified_date}",
                "",
            ]
        )

    return "\n".join(lines).strip() + "\n"


def build_cited_comparison_csv(base_df: pd.DataFrame, pinned_pilots: Sequence[str]) -> str:
    pinned_df = get_pinned_dataframe(base_df, pinned_pilots)
    if pinned_df.empty:
        return ""
    return _dataframe_to_csv_string(pinned_df, FULL_EXPORT_COLUMNS)


# ---------------------------------------------------------
# 2. Plotly Figure Builders (WCAG 2.2 AA Token Parity)
# ---------------------------------------------------------
def build_empty_figure(
    title: str,
    message: str = "No programs match the current filters.<br>Adjust filters or click 'Reset All Filters'.",
) -> go.Figure:
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": UI_COLORS["dark"]},
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        height=360,
    )
    return fig


def build_map_figure(filtered_df: pd.DataFrame, selected_metric: str) -> go.Figure:
    if filtered_df.empty:
        return build_empty_figure("Geographic Program Distribution")

    current_label = METRIC_LEGEND_LABELS[selected_metric]
    hover_metric_label = METRIC_HOVER_LABELS[selected_metric]
    map_custom_data = [
        "Jurisdiction",
        "Status",
        "Cohort_Size",
        "Opportunity_Score",
        "Need_Index",
        "Viability_Score",
        "Effectiveness_Score",
    ]
    map_df = filtered_df.copy()

    if selected_metric == "Effectiveness_Score":
        map_df = _get_evaluated_subset(filtered_df)
        if map_df.empty:
            return build_empty_figure(
                "Geographic Program Distribution",
                message=(
                    "No matching pilots have published evaluation scores.<br>"
                    "Adjust filters or click 'Reset All Filters'."
                ),
            )
        size_col = "Effectiveness_Score"
        color_col = "Effectiveness_Score"
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[1]}<br>"
            f"{hover_metric_label}: " + "%{customdata[6]} / 100<br>"
            "Cohort Size: %{customdata[2]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        )
    elif selected_metric == "Cohort_Size":
        map_df["Visual_Size"] = np.sqrt(map_df["Cohort_Size"].replace(0, 10)) + 4
        size_col = "Visual_Size"
        color_col = "Cohort_Size"
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 35
        map_hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[1]}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        )
    elif selected_metric == "Need_Index":
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_REDS_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[1]}<br>"
            f"{hover_metric_label}: " + "%{customdata[4]}<br>"
            "Cohort Size: %{customdata[2]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        )
    elif selected_metric == "Viability_Score":
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[1]}<br>"
            f"{hover_metric_label}: " + "%{customdata[5]}<br>"
            "Cohort Size: %{customdata[2]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_PLASMA_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[1]}<br>"
            "Cohort Size: %{customdata[2]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[3]}<extra></extra>"
        )

    use_maplibre = hasattr(px, "scatter_map") and hasattr(go, "Scattermap")
    if use_maplibre:
        fig_map = px.scatter_map(
            map_df,
            lat="Lat",
            lon="Lon",
            color=color_col,
            size=size_col,
            hover_name="Jurisdiction",
            custom_data=map_custom_data,
            color_continuous_scale=color_scale,
            size_max=max_map_size,
            zoom=3.4,
            center={"lat": 39.5, "lon": -96.0},
            map_style="carto-positron",
            labels={color_col: current_label},
        )
    else:
        fig_map = px.scatter_mapbox(
            map_df,
            lat="Lat",
            lon="Lon",
            color=color_col,
            size=size_col,
            hover_name="Jurisdiction",
            custom_data=map_custom_data,
            color_continuous_scale=color_scale,
            size_max=max_map_size,
            zoom=3.4,
            center={"lat": 39.5, "lon": -96.0},
            mapbox_style="carto-positron",
            labels={color_col: current_label},
        )
    fig_map.update_traces(
        marker={"opacity": MAP_MARKER_OPACITY},
        hovertemplate=map_hovertemplate,
    )

    primary_trace = fig_map.data[0]
    raw_sizes = np.asarray(primary_trace.marker.size, dtype=float)
    sizeref = primary_trace.marker.sizeref
    if sizeref and sizeref > 0:
        if primary_trace.marker.sizemode == "area":
            base_diameters = np.sqrt(np.maximum(raw_sizes, 0.0) / float(sizeref))
        else:
            base_diameters = np.maximum(raw_sizes, 0.0) / float(sizeref)
    else:
        base_diameters = np.maximum(raw_sizes, 0.0)

    halo_cls = go.Scattermap if use_maplibre else go.Scattermapbox
    halo_trace = halo_cls(
        lat=map_df["Lat"],
        lon=map_df["Lon"],
        mode="markers",
        marker={
            "size": (base_diameters + MAP_HALO_SIZE_DELTA).tolist(),
            "sizemode": "diameter",
            "color": MAP_HALO_COLOR,
            "opacity": MAP_HALO_OPACITY,
        },
        hoverinfo="skip",
        showlegend=False,
    )
    fig_map.add_trace(halo_trace)
    fig_map.data = (fig_map.data[-1], *fig_map.data[:-1])
    fig_map.update_layout(
        height=490,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig_map


def build_donut_figure(filtered_df: pd.DataFrame) -> go.Figure:
    if filtered_df.empty:
        return build_empty_figure("Funding Distribution")

    fig_donut = px.pie(
        filtered_df,
        names="Funding_Category",
        hole=0.6,
        title="Funding Distribution",
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo="percent+label",
        marker={"line": {"color": "#ffffff", "width": 2}},
    )
    fig_donut.update_layout(
        height=390,
        title={"text": "Funding Distribution", "font": {"size": 14}, "x": 0.5, "xanchor": "center"},
        piecolorway=ACCESSIBLE_CHART_PALETTE,
        margin={"r": 12, "t": 44, "l": 12, "b": 56},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.05,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return fig_donut


def build_risk_matrix_figure(filtered_df: pd.DataFrame) -> go.Figure:
    if filtered_df.empty:
        return build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")

    matrix_df = filtered_df.copy()
    matrix_df["Bubble_Size"] = matrix_df["Cohort_Size"].replace(0, 100)
    fig_matrix = px.scatter(
        matrix_df,
        x="Need_Index",
        y="Viability_Score",
        color="Status",
        symbol="Status",
        size="Bubble_Size",
        hover_name="Jurisdiction",
        custom_data=["Jurisdiction", "Cohort_Size", "Status", "Opportunity_Score"],
        title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={
            "Need_Index": "Structural Need (0-100)",
            "Viability_Score": "Launch Viability (0-100)",
        },
        color_discrete_map=STATUS_COLOR_MAP,
        symbol_map=STATUS_SYMBOL_MAP,
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_matrix.update_traces(
        marker={"line": {"color": "#222222", "width": 1.5}, "opacity": 0.9},
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[2]}<br>"
            "Structural Need: %{x}<br>"
            "Launch Viability: %{y}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        ),
    )
    fig_matrix.update_layout(
        height=390,
        margin={"r": 20, "t": 44, "l": 20, "b": 60},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    return fig_matrix


def build_pilot_timeline_figure(
    filtered_df: pd.DataFrame,
    show_economic_context: bool = False,
    economic_context: dict | None = None,
) -> go.Figure:
    if filtered_df is None or filtered_df.empty:
        return build_empty_figure("Pilot Timelines (2018\u20132027)")

    ordered_df = filtered_df.copy()
    ordered_df["_sort_start"] = pd.to_datetime(ordered_df["Timeline_Start"], errors="coerce")
    ordered_df = ordered_df.sort_values(
        by=["_sort_start", "Jurisdiction"], ascending=[False, True], na_position="last"
    )

    econ_series = economic_context.get("series", []) if isinstance(economic_context, dict) else []
    policy_markers = (
        economic_context.get("policy_markers", []) if isinstance(economic_context, dict) else []
    )
    overlay_active = bool(show_economic_context) and bool(econ_series)

    pilot_height = max(420, len(ordered_df) * 28 + 130)
    if overlay_active:
        econ_height = 220
        chart_height = pilot_height + econ_height
        econ_ratio = round(econ_height / chart_height, 3)
        pilot_ratio = round(1.0 - econ_ratio, 3)
        fig = make_subplots(
            rows=2,
            cols=1,
            shared_xaxes=True,
            vertical_spacing=0.04,
            row_heights=[econ_ratio, pilot_ratio],
        )
        dates = [pt["date"] for pt in econ_series]
        quarters = [pt.get("quarter", pt["date"]) for pt in econ_series]
        unemployment_vals = [pt["unemployment_rate"] for pt in econ_series]
        cpi_vals = [pt["cpi_yoy_inflation"] for pt in econ_series]

        fig.add_trace(
            go.Scatter(
                name="U.S. Unemployment Rate (%)",
                legendgroup="econ-unemployment",
                mode="lines+markers",
                x=dates,
                y=unemployment_vals,
                text=quarters,
                line={"color": ACCESSIBLE_CHART_PALETTE[0], "width": 2.5, "dash": "solid"},
                marker={"color": ACCESSIBLE_CHART_PALETTE[0], "symbol": "circle", "size": 6},
                hovertemplate=(
                    "<b>U.S. Unemployment Rate</b><br>"
                    "Quarter: %{text}<br>"
                    "Rate: %{y:.1f}%<br>"
                    "Source: BLS LNS14000000<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
        fig.add_trace(
            go.Scatter(
                name="CPI-U Inflation YoY (%)",
                legendgroup="econ-cpi",
                mode="lines+markers",
                x=dates,
                y=cpi_vals,
                text=quarters,
                line={"color": ACCESSIBLE_CHART_PALETTE[1], "width": 2.5, "dash": "dash"},
                marker={"color": ACCESSIBLE_CHART_PALETTE[1], "symbol": "square", "size": 6},
                hovertemplate=(
                    "<b>CPI-U Inflation (YoY)</b><br>"
                    "Quarter: %{text}<br>"
                    "Rate: %{y:.1f}%<br>"
                    "Source: BLS CUSR0000SA0<extra></extra>"
                ),
            ),
            row=1,
            col=1,
        )
    else:
        chart_height = pilot_height
        fig = go.Figure()

    trace_kwargs = {"row": 2, "col": 1} if overlay_active else {}
    status_order = ["Active Pilot", "Completed", "Banned / Blocked", "Target Opportunity"]
    seen_statuses = list(
        dict.fromkeys(
            [s for s in status_order if s in ordered_df["Status"].values]
            + ordered_df["Status"].dropna().unique().tolist()
        )
    )

    legend_shown: set[str] = set()
    for status in seen_statuses:
        status_rows = ordered_df[ordered_df["Status"] == status]
        color = STATUS_COLOR_MAP.get(status, ACCESSIBLE_CHART_PALETTE[0])

        bar_rows = status_rows[
            (~status_rows["Timeline_Is_Milestone"])
            & status_rows["Timeline_Start"].notna()
            & status_rows["Timeline_End"].notna()
        ]
        if not bar_rows.empty:
            starts = [pd.Timestamp(d) for d in bar_rows["Timeline_Start"]]
            ends = [pd.Timestamp(d) for d in bar_rows["Timeline_End"]]
            durations_ms = [
                max(int((e - s).total_seconds() * 1000), 90 * 86400 * 1000)
                for s, e in zip(starts, ends, strict=True)
            ]
            custom_data = [
                [
                    str(r["Jurisdiction"]),
                    str(r["Status"]),
                    str(r["Disbursement_Monthly"])
                    if _is_populated(r["Disbursement_Monthly"])
                    else "TBD",
                    f"{round(float(r['Cohort_Size'])):,}"
                    if _is_populated(r["Cohort_Size"])
                    else "N/A",
                    str(r["Timeline"]),
                    str(r["Timeline_Category"]),
                ]
                for _, r in bar_rows.iterrows()
            ]
            fig.add_trace(
                go.Bar(
                    name=status,
                    legendgroup=status,
                    showlegend=status not in legend_shown,
                    orientation="h",
                    y=bar_rows["Jurisdiction"].tolist(),
                    x=durations_ms,
                    base=[s.isoformat() for s in starts],
                    marker={"color": color, "line": {"color": "#1f2937", "width": 0.75}},
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Status: %{customdata[1]} (%{customdata[5]})<br>"
                        "Monthly Payment: %{customdata[2]}<br>"
                        "Cohort Size: %{customdata[3]}<br>"
                        "Timeline: %{customdata[4]}<extra></extra>"
                    ),
                ),
                **trace_kwargs,
            )
            legend_shown.add(status)

        milestone_rows = status_rows[
            status_rows["Timeline_Is_Milestone"] & status_rows["Timeline_Start"].notna()
        ]
        if not milestone_rows.empty:
            milestone_dates = []
            for _, r in milestone_rows.iterrows():
                s = pd.Timestamp(r["Timeline_Start"])
                e = pd.Timestamp(r["Timeline_End"]) if pd.notna(r["Timeline_End"]) else s
                mid = s + (e - s) / 2
                milestone_dates.append(mid.isoformat())

            custom_data = [
                [
                    str(r["Jurisdiction"]),
                    str(r["Status"]),
                    str(r["Disbursement_Monthly"])
                    if _is_populated(r["Disbursement_Monthly"])
                    else "TBD",
                    f"{round(float(r['Cohort_Size'])):,}"
                    if _is_populated(r["Cohort_Size"])
                    else "N/A",
                    str(r["Timeline"]),
                    str(r["Timeline_Category"]),
                ]
                for _, r in milestone_rows.iterrows()
            ]
            symbol = STATUS_SYMBOL_MAP.get(status, "diamond")
            fig.add_trace(
                go.Scatter(
                    name=status,
                    legendgroup=status,
                    showlegend=status not in legend_shown,
                    mode="markers",
                    x=milestone_dates,
                    y=milestone_rows["Jurisdiction"].tolist(),
                    marker={
                        "color": color,
                        "symbol": symbol,
                        "size": 13,
                        "line": {"color": "#1f2937", "width": 1.5},
                    },
                    customdata=custom_data,
                    hovertemplate=(
                        "<b>%{customdata[0]}</b><br>"
                        "Status: %{customdata[1]} (%{customdata[5]} milestone)<br>"
                        "Monthly Payment: %{customdata[2]}<br>"
                        "Cohort Size: %{customdata[3]}<br>"
                        "Timeline: %{customdata[4]}<extra></extra>"
                    ),
                ),
                **trace_kwargs,
            )
            legend_shown.add(status)

    if overlay_active:
        for idx, marker in enumerate(policy_markers):
            marker_date = marker["date"]
            marker_label = marker.get("short_label") or marker["label"]
            fig.add_shape(
                type="line",
                x0=marker_date,
                x1=marker_date,
                y0=0,
                y1=1,
                xref="x2",
                yref="paper",
                line={"color": ACCESSIBLE_CHART_PALETTE[6], "width": 1.5, "dash": "dot"},
            )
            fig.add_annotation(
                x=marker_date,
                y=1.0,
                xref="x2",
                yref="paper",
                text=marker_label,
                showarrow=False,
                yanchor="bottom",
                xanchor="right" if idx == 0 else "left",
                xshift=-4 if idx == 0 else 4,
                yshift=2,
                font={"size": 10, "color": ACCESSIBLE_CHART_PALETTE[6]},
                bgcolor="rgba(255,255,255,0.9)",
                borderpad=2,
            )

        fig.update_layout(
            title={
                "text": "Pilot Timelines & U.S. Economic Context (2018\u20132027)",
                "font": {"size": 14, "color": UI_COLORS["dark"]},
                "y": 0.99,
            },
            barmode="overlay",
            height=chart_height,
            margin={"r": 20, "t": 72, "l": 20, "b": 68},
            xaxis={
                "type": "date",
                "range": ["2018-01-01", "2027-12-31"],
                "dtick": "M12",
                "tickformat": "%Y",
                "gridcolor": "#dee2e6",
                "showticklabels": False,
            },
            xaxis2={
                "type": "date",
                "range": ["2018-01-01", "2027-12-31"],
                "dtick": "M12",
                "tickformat": "%Y",
                "gridcolor": "#dee2e6",
                "automargin": True,
                "title": "Timeline Year",
            },
            yaxis={
                "title": "Rate (%)",
                "ticksuffix": "%",
                "rangemode": "tozero",
                "gridcolor": "#dee2e6",
                "automargin": True,
                "tickfont": {"size": 11},
            },
            yaxis2={
                "categoryorder": "array",
                "categoryarray": ordered_df["Jurisdiction"].tolist(),
                "autorange": "reversed",
                "automargin": True,
                "tickfont": {"size": 11},
            },
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            legend={
                "orientation": "h",
                "yanchor": "top",
                "y": -0.05,
                "xanchor": "center",
                "x": 0.5,
                "font": {"size": 11},
            },
        )
        return fig

    fig.update_layout(
        title={
            "text": "Pilot Timelines (2018\u20132027) — Click any pilot bar or marker for details",
            "font": {"size": 14, "color": UI_COLORS["dark"]},
        },
        barmode="overlay",
        height=chart_height,
        margin={"r": 20, "t": 44, "l": 20, "b": 48},
        xaxis={
            "type": "date",
            "range": ["2018-01-01", "2027-12-31"],
            "dtick": "M12",
            "tickformat": "%Y",
            "gridcolor": "#dee2e6",
            "automargin": True,
            "title": "Timeline Year",
        },
        yaxis={
            "categoryorder": "array",
            "categoryarray": ordered_df["Jurisdiction"].tolist(),
            "autorange": "reversed",
            "automargin": True,
            "tickfont": {"size": 11},
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.08,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return fig


def build_outcomes_theme_figure(evaluated_df: pd.DataFrame) -> go.Figure:
    if evaluated_df.empty:
        return build_empty_figure(
            "Published Outcome Themes",
            message="No matching pilots have published evaluations.<br>Adjust filters or click 'Reset All Filters'.",
        )

    counts_df = _compute_outcome_theme_counts(evaluated_df)
    nonzero_df = counts_df[counts_df["Pilots"] > 0].copy()
    if nonzero_df.empty:
        return build_empty_figure(
            "Published Outcome Themes",
            message="No standardized outcome themes matched the current evaluated pilots.",
        )

    ordered_df = nonzero_df.sort_values(by=["Pilots", "Outcome_Theme"], ascending=[True, False])
    fig = px.bar(
        ordered_df,
        x="Pilots",
        y="Outcome_Theme",
        orientation="h",
        text="Pilots",
        custom_data=["Share_Pct"],
        title=f"Outcome Themes Across {len(evaluated_df)} Evaluated Pilots",
        labels={"Pilots": "Evaluated Pilots", "Outcome_Theme": "Outcome Theme"},
        color="Outcome_Theme",
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{y}</b><br>"
            "Evaluated Pilots: %{x}<br>"
            "Share of Matching Evaluated Pilots: %{customdata[0]:.1f}%<extra></extra>"
        ),
    )
    fig.update_layout(
        showlegend=False,
        height=380,
        margin={"r": 36, "t": 44, "l": 12, "b": 36},
        xaxis={"dtick": 1, "automargin": True, "rangemode": "tozero"},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"font": {"size": 14}, "x": 0.02, "xanchor": "left"},
    )
    return fig


def build_outcomes_score_figure(evaluated_df: pd.DataFrame) -> go.Figure:
    if evaluated_df.empty:
        return build_empty_figure(
            "Effectiveness Score Comparison",
            message="No matching pilots have published evaluations.<br>Adjust filters or click 'Reset All Filters'.",
        )

    ordered_df = evaluated_df.sort_values(
        by=["Effectiveness_Score", "Jurisdiction"], ascending=[True, False]
    ).copy()
    ordered_df["Score_Label"] = ordered_df["Effectiveness_Score"].apply(_format_score)

    fig = px.bar(
        ordered_df,
        x="Effectiveness_Score",
        y="Jurisdiction",
        color="Demographic",
        orientation="h",
        text="Score_Label",
        custom_data=["Jurisdiction", "Demographic", "Cohort_Size", "Effectiveness_Score"],
        title="Effectiveness Score by Pilot & Target Cohort",
        labels={
            "Effectiveness_Score": "Effectiveness Score (0-100)",
            "Jurisdiction": "Pilot Jurisdiction",
            "Demographic": "Target Cohort",
        },
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_traces(
        textposition="outside",
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Target Cohort: %{customdata[1]}<br>"
            "Effectiveness Score: %{customdata[3]} / 100<br>"
            "Cohort Size: %{customdata[2]:,}<extra></extra>"
        ),
    )
    min_score = max(0, int(ordered_df["Effectiveness_Score"].min()) - 5)
    chart_height = max(360, min(620, 120 + len(ordered_df) * 24))
    fig.update_layout(
        height=chart_height,
        margin={"r": 36, "t": 44, "l": 12, "b": 48},
        xaxis={"range": [min_score, 100], "automargin": True},
        yaxis={"categoryorder": "total ascending", "automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"font": {"size": 14}, "x": 0.02, "xanchor": "left"},
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.16,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return fig


def build_partner_bar_chart(filtered_df: pd.DataFrame, layer: str) -> tuple[go.Figure, pd.DataFrame]:
    cfg = PARTNER_LAYER_CONFIG[layer]
    valid_df = filtered_df[
        filtered_df[layer].notna()
        & (~filtered_df[layer].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    if valid_df.empty:
        if filtered_df.empty:
            empty_msg = (
                f"No verified {cfg['partner_label'].lower()} data matches the current filters.<br>"
                "Adjust filters or click 'Reset All Filters'."
            )
        else:
            count = len(filtered_df)
            noun = "program" if count == 1 else "programs"
            empty_msg = (
                f"No verified {cfg['partner_label'].lower()} data matches the current filters.<br>"
                f"All {count} matching {noun} currently have 'Unknown' or 'Pending RFP' {cfg['partner_label'].lower()}s."
            )
        return build_empty_figure(cfg["title"], empty_msg), pd.DataFrame(columns=[layer, "Program Count"])

    partner_counts = valid_df.groupby(layer).size().reset_index(name="Program Count")
    partner_counts = partner_counts.sort_values(
        by=["Program Count", layer], ascending=[True, False]
    )
    chart_height = max(380, len(partner_counts) * 32 + 110)

    fig = px.bar(
        partner_counts,
        x="Program Count",
        y=layer,
        orientation="h",
        title=cfg["title"],
        labels={layer: cfg["partner_label"], "Program Count": "Number of Verified Pilots"},
        color_discrete_sequence=[cfg["color"]],
    )
    fig.update_layout(
        height=chart_height,
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 30},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig, partner_counts.sort_values(by=["Program Count", layer], ascending=[False, True])


def _extract_selected_jurisdiction(event, allowed: set[str]) -> str | None:
    """Safely extract a Jurisdiction string from a Streamlit Plotly selection event."""
    if not event:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if not selection:
        return None
    points = selection.get("points", []) if isinstance(selection, dict) else getattr(selection, "points", [])
    if not points:
        return None
    pt = points[0]
    if not isinstance(pt, dict):
        return None
    customdata = pt.get("customdata")
    if isinstance(customdata, (list, tuple)) and customdata:
        cand = str(customdata[0]).strip()
        if cand in allowed:
            return cand
    for field in ("hovertext", "y"):
        val = pt.get(field)
        if isinstance(val, str) and val.strip() in allowed:
            return val.strip()
    return None


# ---------------------------------------------------------
# 3. Cached Data & Streamlit State Management
# ---------------------------------------------------------
@st.cache_data
def get_cached_data() -> tuple[pd.DataFrame, dict, dict]:
    dataframe = load_dataset(CSV_FILENAME, PROGRAMS_JSON_FILENAME)
    econ = load_economic_context(ECONOMIC_CONTEXT_FILENAME)
    freshness = compute_freshness_summary(dataframe)
    return dataframe, econ, freshness


def _parse_qp_range(raw_val: str | None, min_b: int, max_b: int) -> tuple[int, int]:
    if not isinstance(raw_val, str):
        return (min_b, max_b)
    m = _URL_RANGE_PATTERN.fullmatch(raw_val)
    if not m:
        return (min_b, max_b)
    lo = max(min_b, min(max_b, round(float(m.group(1)))))
    hi = max(min_b, min(max_b, round(float(m.group(2)))))
    return (min(lo, hi), max(lo, hi))


def init_session_state(
    all_statuses: list[str],
    all_demos: list[str],
    all_funding: list[str],
    allowed_jurisdictions: set[str],
) -> None:
    if st.session_state.get("_gbi_initialized"):
        return

    qp = st.query_params

    def _get_list(key: str, allowed: set[str]) -> list[str]:
        vals = qp.get_all(key) if hasattr(qp, "get_all") else []
        return [v for v in vals if v in allowed]

    metric_qp = qp.get("metric")
    st.session_state["metric_toggle"] = (
        metric_qp if metric_qp in METRIC_OPTIONS else DEFAULT_METRIC
    )

    view_qp = qp.get("view")
    st.session_state["primary_view"] = PARAM_TO_PRIMARY_VIEW.get(view_qp, DEFAULT_PRIMARY_VIEW)

    partner_qp = qp.get("partner")
    st.session_state["partner_layer"] = (
        partner_qp if partner_qp in PARTNER_LAYER_CONFIG else "Intake_Partner"
    )

    statuses_qp = _get_list("status", set(all_statuses))
    st.session_state["status_filter"] = statuses_qp if statuses_qp else list(all_statuses)

    st.session_state["demo_filter"] = _get_list("demo", set(all_demos))
    st.session_state["funding_filter"] = _get_list("funding", set(all_funding))
    st.session_state["payment_range"] = _parse_qp_range(
        qp.get("payment"), PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX
    )
    unspec_qp = str(qp.get("unspecified", "1")).strip().lower()
    st.session_state["include_unspecified"] = unspec_qp not in {"0", "false", "no", "off"}
    st.session_state["cohort_range"] = _parse_qp_range(
        qp.get("cohort"), COHORT_RANGE_MIN, COHORT_RANGE_MAX
    )
    st.session_state["launch_year_range"] = _parse_qp_range(
        qp.get("years"), LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX
    )
    eval_qp = str(qp.get("evaluated", "0")).strip().lower()
    st.session_state["evaluated_only"] = eval_qp in {"1", "true", "yes"}
    st.session_state["outcome_themes"] = _get_list("theme", set(OUTCOME_THEMES))
    st.session_state["show_econ_overlay"] = False

    pilot_qp = qp.get("pilot")
    st.session_state["active_jurisdiction"] = (
        pilot_qp if pilot_qp in allowed_jurisdictions else None
    )

    compare_qp = _get_list("compare", allowed_jurisdictions)[:MAX_PINNED_PILOTS]
    st.session_state["pinned_pilots"] = list(dict.fromkeys(compare_qp))
    st.session_state["pin_limit_msg"] = None
    st.session_state["_last_map_loc"] = None
    st.session_state["_last_matrix_loc"] = None
    st.session_state["_last_timeline_loc"] = None
    st.session_state["_last_outcomes_loc"] = None
    st.session_state["_gbi_initialized"] = True


def sync_query_params(all_statuses: list[str]) -> None:
    target: dict[str, str | list[str]] = {}
    if st.session_state["primary_view"] != DEFAULT_PRIMARY_VIEW:
        target["view"] = PRIMARY_VIEW_TO_PARAM[st.session_state["primary_view"]]
    if st.session_state["partner_layer"] != "Intake_Partner":
        target["partner"] = st.session_state["partner_layer"]
    if st.session_state["metric_toggle"] != DEFAULT_METRIC:
        target["metric"] = st.session_state["metric_toggle"]
    if set(st.session_state["status_filter"]) != set(all_statuses):
        target["status"] = st.session_state["status_filter"]
    if st.session_state["demo_filter"]:
        target["demo"] = st.session_state["demo_filter"]
    if st.session_state["funding_filter"]:
        target["funding"] = st.session_state["funding_filter"]
    if tuple(st.session_state["payment_range"]) != DEFAULT_PAYMENT_RANGE:
        lo, hi = st.session_state["payment_range"]
        target["payment"] = f"{lo}-{hi}"
    if not st.session_state["include_unspecified"]:
        target["unspecified"] = "0"
    if tuple(st.session_state["cohort_range"]) != DEFAULT_COHORT_RANGE:
        lo, hi = st.session_state["cohort_range"]
        target["cohort"] = f"{lo}-{hi}"
    if tuple(st.session_state["launch_year_range"]) != DEFAULT_LAUNCH_YEAR_RANGE:
        lo, hi = st.session_state["launch_year_range"]
        target["years"] = f"{lo}-{hi}"
    if st.session_state["evaluated_only"]:
        target["evaluated"] = "1"
    if st.session_state["outcome_themes"]:
        target["theme"] = st.session_state["outcome_themes"]
    if st.session_state.get("active_jurisdiction"):
        target["pilot"] = st.session_state["active_jurisdiction"]
    if st.session_state.get("pinned_pilots"):
        target["compare"] = st.session_state["pinned_pilots"]

    current = {k: st.query_params.get_all(k) for k in st.query_params}
    normalized_target = {k: (v if isinstance(v, list) else [v]) for k, v in target.items()}
    if current != normalized_target:
        st.query_params.clear()
        for k, v in target.items():
            st.query_params[k] = v


def build_active_filter_parts(all_statuses: list[str], all_demos: list[str], all_funding: list[str]) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    if set(st.session_state["status_filter"]) != set(all_statuses):
        txt = ", ".join(st.session_state["status_filter"]) or "None selected"
        parts.append(("Status", txt))
    if st.session_state["demo_filter"] and set(st.session_state["demo_filter"]) != set(all_demos):
        parts.append(("Demographic", ", ".join(st.session_state["demo_filter"])))
    if st.session_state["funding_filter"] and set(st.session_state["funding_filter"]) != set(all_funding):
        parts.append(("Funding", ", ".join(st.session_state["funding_filter"])))
    if tuple(st.session_state["payment_range"]) != DEFAULT_PAYMENT_RANGE:
        lo, hi = st.session_state["payment_range"]
        parts.append(("Payment", f"${lo:,}-${hi:,}"))
    if not st.session_state["include_unspecified"]:
        parts.append(("Unspecified Amounts", "Excluded"))
    if tuple(st.session_state["cohort_range"]) != DEFAULT_COHORT_RANGE:
        lo, hi = st.session_state["cohort_range"]
        parts.append(("Cohort", f"{lo:,}-{hi:,}"))
    if tuple(st.session_state["launch_year_range"]) != DEFAULT_LAUNCH_YEAR_RANGE:
        lo, hi = st.session_state["launch_year_range"]
        parts.append(("Launch Year", f"{lo}-{hi}"))
    if st.session_state["evaluated_only"]:
        parts.append(("Evaluation", "Evaluated only"))
    if st.session_state["outcome_themes"]:
        parts.append(("Outcome Themes", ", ".join(st.session_state["outcome_themes"])))
    return parts


def toggle_pin_pilot(jurisdiction: str) -> None:
    pinned = list(st.session_state.get("pinned_pilots", []))
    if jurisdiction in pinned:
        pinned = [p for p in pinned if p != jurisdiction]
        st.session_state["pin_limit_msg"] = None
    elif len(pinned) >= MAX_PINNED_PILOTS:
        st.session_state["pin_limit_msg"] = (
            f"Comparison limit reached ({MAX_PINNED_PILOTS} of {MAX_PINNED_PILOTS} pilots pinned). "
            "Remove a pinned pilot before adding another."
        )
    else:
        pinned.append(jurisdiction)
        st.session_state["pin_limit_msg"] = None
    st.session_state["pinned_pilots"] = pinned


def unpin_pilot(jurisdiction: str) -> None:
    st.session_state["pinned_pilots"] = [
        p for p in st.session_state.get("pinned_pilots", []) if p != jurisdiction
    ]
    st.session_state["pin_limit_msg"] = None


def clear_all_pins() -> None:
    st.session_state["pinned_pilots"] = []
    st.session_state["pin_limit_msg"] = None


def render_comparison_dialog(base_df: pd.DataFrame, latest_verified_date: str) -> None:
    @st.dialog("Side-by-Side Pilot Comparison", width="large")
    def _show_modal():
        pinned = st.session_state.get("pinned_pilots", [])
        pinned_df = get_pinned_dataframe(base_df, pinned)
        if len(pinned_df) < 2:
            st.info("Pin at least 2 pilots to compare them side by side.")
            return

        def _fmt_text(val, fallback="N/A"):
            return str(val).strip() if _is_populated(val) else fallback

        def _fmt_cohort(val):
            return f"{round(float(val)):,}" if _is_populated(val) else "N/A"

        def _fmt_score(val, fallback="N/A"):
            return f"{_format_score(val)} / 100" if _is_populated(val) else fallback

        field_specs = [
            ("Status", lambda r: _fmt_text(r.get("Status"))),
            ("Demographic", lambda r: _fmt_text(r.get("Demographic"))),
            ("Cohort Size", lambda r: _fmt_cohort(r.get("Cohort_Size"))),
            ("Monthly Disbursement", lambda r: _fmt_text(r.get("Disbursement_Monthly"))),
            ("Timeline", lambda r: _fmt_text(r.get("Timeline"))),
            ("Funding Category", lambda r: _fmt_text(r.get("Funding_Category"))),
            ("Intake Partner", lambda r: _fmt_text(r.get("Intake_Partner"))),
            ("Disbursement Partner", lambda r: _fmt_text(r.get("Disbursement_Partner"))),
            ("Need Index", lambda r: _fmt_score(r.get("Need_Index"))),
            ("Viability Score", lambda r: _fmt_score(r.get("Viability_Score"))),
            ("Opportunity Score", lambda r: _fmt_score(r.get("Opportunity_Score"))),
            ("Effectiveness Score", lambda r: _fmt_score(r.get("Effectiveness_Score"), "Not yet evaluated")),
            ("Evaluation Summary", lambda r: _fmt_text(r.get("Eval_Summary"), "Not yet evaluated")),
            ("Evaluation Report", lambda r: _fmt_text(r.get("Eval_Link"), "Not yet evaluated")),
            ("Primary Source", lambda r: _fmt_text(r.get("Source_URL"), "N/A")),
            ("Last Verified Date", lambda r: _fmt_text(r.get("Last_Verified_Date"), "Unknown")),
        ]

        rows_list = [row for _, row in pinned_df.iterrows()]
        comp_dict = {"Metric": [label for label, _ in field_specs]}
        for row in rows_list:
            comp_dict[str(row["Jurisdiction"])] = [fmt(row) for _, fmt in field_specs]
        comp_table = pd.DataFrame(comp_dict)
        st.dataframe(comp_table, width="stretch", hide_index=True, height=560)

        rm_cols = st.columns(len(rows_list))
        for idx, row in enumerate(rows_list):
            j_name = str(row["Jurisdiction"])
            with rm_cols[idx]:
                if st.button(f"Remove {j_name}", key=f"modal_rm_{j_name}", width="stretch"):
                    unpin_pilot(j_name)
                    st.rerun()

        st.divider()
        e1, e2, e3 = st.columns([2, 2, 1])
        md_text = build_cited_comparison_markdown(base_df, pinned, latest_verified_date)
        csv_text = build_cited_comparison_csv(base_df, pinned)
        with e1:
            st.download_button(
                "Export Cited Brief (MD)",
                data=md_text.encode("utf-8"),
                file_name="gbi_cited_comparison_brief.md",
                mime="text/markdown",
                width="stretch",
            )
        with e2:
            st.download_button(
                "Export Cited CSV (27 cols)",
                data=csv_text.encode("utf-8"),
                file_name="gbi_cited_comparison.csv",
                mime="text/csv",
                width="stretch",
            )
        with e3:
            if st.button("Clear All", key="modal_clear_all", width="stretch"):
                clear_all_pins()
                st.rerun()

    _show_modal()


def render_program_details(base_df: pd.DataFrame, loc_name: str, key_prefix: str = "main") -> None:
    matches = base_df[base_df["Jurisdiction"] == loc_name]
    if matches.empty:
        return
    row = matches.iloc[0]
    pinned = st.session_state.get("pinned_pilots", [])
    is_pinned = loc_name in pinned

    with st.container(border=True):
        top_left, top_right = st.columns([8, 4])
        with top_left:
            st.subheader(loc_name)
            st.markdown(
                f"**Status:** `{row['Status']}` &nbsp;|&nbsp; "
                f"**Demographic:** `{row['Demographic']}` &nbsp;|&nbsp; "
                f"**Timeline:** `{row['Timeline']}`"
            )
        with top_right:
            pin_label = "Unpin from Comparison" if is_pinned else "Pin for Comparison"
            if st.button(
                pin_label,
                key=f"{key_prefix}_pin_{loc_name}",
                type="secondary" if is_pinned else "primary",
                width="stretch",
            ):
                toggle_pin_pilot(loc_name)
                st.rerun()
            st.caption(f"{len(pinned)} / {MAX_PINNED_PILOTS} pilots pinned")

        if st.session_state.get("pin_limit_msg"):
            st.warning(st.session_state["pin_limit_msg"])

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Opportunity Score", f"{_format_score(row['Opportunity_Score'])} / 100")
        m2.metric("Structural Need", f"{_format_score(row['Need_Index'])} / 100")
        m3.metric("Launch Viability", f"{_format_score(row['Viability_Score'])} / 100")
        m4.metric(
            "Cohort Size",
            f"{round(float(row['Cohort_Size'])):,}" if _is_populated(row["Cohort_Size"]) else "N/A",
        )

        min_amt = row.get("Monthly_Amount_Min")
        max_amt = row.get("Monthly_Amount_Max")
        numeric_range_label = ""
        if pd.notna(min_amt) and pd.notna(max_amt):
            min_i, max_i = round(float(min_amt)), round(float(max_amt))
            numeric_range_label = (
                f" (${min_i:,}/mo recurring)"
                if min_i == max_i
                else f" (${min_i:,}\u2013${max_i:,}/mo recurring)"
            )
        disb_str = row["Disbursement_Monthly"] if _is_populated(row["Disbursement_Monthly"]) else "N/A"
        st.markdown(f"**Monthly Disbursement:** {disb_str}{numeric_range_label}")

        col_a, col_b, col_c = st.columns(3)
        with col_a:
            st.markdown("#### Verified Provenance")
            verified_date = (
                str(row["Last_Verified_Date"]).strip()
                if _is_populated(row.get("Last_Verified_Date"))
                else "Unknown"
            )
            stale = is_record_stale(verified_date)
            badge = ":red[Stale]" if stale else ":green[Current]"
            st.markdown(f"- **Last Verified:** {verified_date} ({badge})")
            source_url = row.get("Source_URL")
            if _is_safe_http_url(source_url):
                st.markdown(f"- **Primary Source:** [{source_url}]({str(source_url).strip()})")

        with col_b:
            st.markdown("#### Administration & Tech Stack")
            st.markdown(f"- **Intake Partner:** {row.get('Intake_Partner', 'N/A')}")
            st.markdown(f"- **Disbursement Partner:** {row.get('Disbursement_Partner', 'N/A')}")
            st.caption(str(row.get("Vendor_Rationale", "N/A")))

        with col_c:
            st.markdown("#### Funding Source & Mechanism")
            st.markdown(f"- **Category:** {row.get('Funding_Category', 'N/A')}")
            st.caption(str(row.get("Funding_Detail", "Detailed funding data verified.")))

        if _is_populated(row.get("Deployment_Playbook")):
            st.markdown("#### Deployment Playbook")
            st.warning(str(row["Deployment_Playbook"]).strip())

        has_eff = _is_populated(row.get("Effectiveness_Score"))
        has_eval_sum = _is_populated(row.get("Eval_Summary"))
        has_eval_link = _is_safe_http_url(row.get("Eval_Link"))
        if has_eff or has_eval_sum or has_eval_link:
            st.markdown("#### Impact & Evaluation Outcomes")
            score_prefix = (
                f"**Effectiveness Score: {_format_score(row['Effectiveness_Score'])}/100** — "
                if has_eff
                else ""
            )
            summary_body = str(row["Eval_Summary"]).strip() if has_eval_sum else ""
            st.success(f"{score_prefix}{summary_body}")
            if has_eval_link:
                st.markdown(f"[View Official Evaluation Report]({str(row['Eval_Link']).strip()})")

        st.markdown("#### Policy Evaluation Rationale")
        st.info(
            str(
                row.get(
                    "Rationale",
                    "Part of the rapidly expanding national network of guaranteed income pilots.",
                )
            )
        )

        with st.expander("Score Calculations, Formulas & Methodology"):
            need_math = str(row["Need_Math"]) if _is_populated(row.get("Need_Math")) else "N/A"
            viab_math = str(row["Viability_Math"]) if _is_populated(row.get("Viability_Math")) else "N/A"
            opp_math = (
                f"Viability ({_format_score(row['Viability_Score'])} × 0.6) + "
                f"Need ({_format_score(row['Need_Index'])} × 0.4) = "
                f"{_format_score(row['Opportunity_Score'])}"
            )
            st.markdown(
                f"- **Structural Need ({_format_score(row['Need_Index'])}/100):** {need_math}\n"
                f"- **Launch Viability ({_format_score(row['Viability_Score'])}/100):** {viab_math}\n"
                f"- **Opportunity Score ({_format_score(row['Opportunity_Score'])}/100):** `{opp_math}`\n\n"
                "**Framework Rationale:** Structural Need measures baseline socioeconomic vulnerability "
                "(child poverty, housing cost burden, benefits cliff exposure); Launch Viability evaluates "
                "legal/preemption risk and benefit waiver protections; Opportunity Score weights 60% Viability + 40% Need."
            )


# ---------------------------------------------------------
# 4. Main Application Entrypoint
# ---------------------------------------------------------
def main() -> None:
    st.set_page_config(
        page_title="Guaranteed Basic Income (GBI) Strategic Evaluation Engine",
        page_icon="🏛️",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    df, economic_context, freshness_summary = get_cached_data()
    all_statuses = df["Status"].dropna().unique().tolist()
    all_demos = df["Demographic"].dropna().unique().tolist()
    all_funding = df["Funding_Category"].dropna().unique().tolist()
    allowed_jurisdictions = set(df["Jurisdiction"].dropna().astype(str).tolist())
    total_programs = len(df)

    init_session_state(all_statuses, all_demos, all_funding, allowed_jurisdictions)

    def _reset_all_filters() -> None:
        st.session_state["metric_toggle"] = DEFAULT_METRIC
        st.session_state["status_filter"] = list(all_statuses)
        st.session_state["demo_filter"] = []
        st.session_state["funding_filter"] = []
        st.session_state["payment_range"] = DEFAULT_PAYMENT_RANGE
        st.session_state["include_unspecified"] = True
        st.session_state["cohort_range"] = DEFAULT_COHORT_RANGE
        st.session_state["launch_year_range"] = DEFAULT_LAUNCH_YEAR_RANGE
        st.session_state["evaluated_only"] = False
        st.session_state["outcome_themes"] = []

    # ---------------------------------------------------------
    # SIDEBAR: EVALUATION FILTERS
    # ---------------------------------------------------------
    with st.sidebar:
        st.header("Evaluation Filters")

        st.selectbox(
            "1. Forecast Overlay",
            options=list(METRIC_OPTIONS.keys()),
            format_func=lambda k: METRIC_OPTIONS[k],
            key="metric_toggle",
        )
        st.multiselect(
            "2. Project Status",
            options=all_statuses,
            key="status_filter",
        )
        st.multiselect(
            "3. Target Demographic",
            options=all_demos,
            placeholder="All demographics",
            key="demo_filter",
        )
        st.multiselect(
            "4. Funding Mechanism",
            options=all_funding,
            placeholder="All funding mechanisms",
            key="funding_filter",
        )

        st.divider()
        st.slider(
            "5. Monthly Payment ($350 – $1,000)",
            min_value=PAYMENT_RANGE_MIN,
            max_value=PAYMENT_RANGE_MAX,
            step=25,
            format="$%d",
            key="payment_range",
        )
        st.checkbox(
            "Include unspecified amounts",
            key="include_unspecified",
        )
        st.slider(
            "6. Cohort Size (25 – 5,000)",
            min_value=COHORT_RANGE_MIN,
            max_value=COHORT_RANGE_MAX,
            step=25,
            key="cohort_range",
        )
        st.slider(
            "7. Launch Year (2018 – 2027)",
            min_value=LAUNCH_YEAR_MIN,
            max_value=LAUNCH_YEAR_MAX,
            step=1,
            key="launch_year_range",
        )

        st.divider()
        st.markdown("**8. Evaluation & Outcomes**")
        st.checkbox("Evaluated pilots only", key="evaluated_only")
        st.multiselect(
            "Outcome Themes",
            options=list(OUTCOME_THEMES),
            placeholder="All outcome themes",
            key="outcome_themes",
        )

        st.button(
            "Reset All Filters",
            on_click=_reset_all_filters,
            width="stretch",
        )

        st.divider()
        with st.expander("Policy Terms & Acronym Glossary"):
            for term, definition in POLICY_GLOSSARY:
                st.markdown(f"**{term}:** {definition}")

    # Filter dataset once per rerun
    filtered_df = filter_dataframe(
        df,
        selected_statuses=st.session_state["status_filter"],
        selected_demos=st.session_state["demo_filter"],
        selected_funding=st.session_state["funding_filter"],
        payment_range=st.session_state["payment_range"],
        include_unspecified=st.session_state["include_unspecified"],
        cohort_range=st.session_state["cohort_range"],
        launch_year_range=st.session_state["launch_year_range"],
        evaluated_only=st.session_state["evaluated_only"],
        selected_themes=st.session_state["outcome_themes"],
    )

    # Sidebar Quick Jurisdiction Lookup (reactive to filtered_df)
    matching_jurisdictions = sorted(filtered_df["Jurisdiction"].dropna().unique().tolist())
    with st.sidebar:
        st.divider()
        st.markdown("**Quick Jurisdiction Lookup**")
        quick_pick = st.selectbox(
            "Jump to a jurisdiction",
            options=matching_jurisdictions,
            index=None,
            placeholder="Select a matching jurisdiction...",
            key="quick_lookup_select",
            label_visibility="collapsed",
        )
        if quick_pick and st.button("Inspect Selected Jurisdiction", width="stretch"):
            st.session_state["active_jurisdiction"] = quick_pick

    # ---------------------------------------------------------
    # GLOBAL HEADER & FRESHNESS BADGES
    # ---------------------------------------------------------
    h_left, h_right = st.columns([8, 4])
    with h_left:
        st.title("🏛️ Guaranteed Basic Income (GBI): Strategic Partnership & Evaluation Engine")
        st.caption(
            "National directory tracking verified municipal partnerships, software market share, and compliance frameworks."
        )
    with h_right:
        stale_cnt = freshness_summary["stale_count"]
        latest_dt = freshness_summary["latest_date"]
        threshold = freshness_summary["stale_threshold_days"]
        if stale_cnt == 0:
            st.success(
                f"Data Verified: **{latest_dt}** · All {freshness_summary['total_count']} records current (≤{threshold}d)"
            )
        else:
            st.warning(
                f"Data Verified: **{latest_dt}** · {stale_cnt} of {freshness_summary['total_count']} records stale (>{threshold}d)"
            )

    # ---------------------------------------------------------
    # GLOBAL DYNAMIC 5-CARD KPI STRIP
    # ---------------------------------------------------------
    kpis = compute_kpis(filtered_df)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric("Matching Pilots", f"{kpis['pilot_count']:,}", f"of {total_programs} total pilots", delta_color="off")
    k2.metric("Total Cohort Size", f"{kpis['total_cohort']:,}", "verified participants", delta_color="off")

    if kpis["avg_disbursement"] is not None:
        disb_val = f"${kpis['avg_disbursement']:,.0f}/mo"
        noun = "pilot" if kpis["valid_disbursement_count"] == 1 else "pilots"
        if kpis["non_standard_disbursement_count"] > 0:
            disb_sub = f"{kpis['valid_disbursement_count']} {noun} · {kpis['non_standard_disbursement_count']} non-std"
        else:
            disb_sub = f"across {kpis['valid_disbursement_count']} {noun}"
    else:
        disb_val = "N/A"
        disb_sub = (
            f"{kpis['non_standard_disbursement_count']} non-standard (TBD)"
            if kpis["non_standard_disbursement_count"] > 0
            else "no numeric rates"
        )
    k3.metric("Avg Monthly Disbursement", disb_val, disb_sub, delta_color="off")

    opp_val = f"{kpis['avg_opportunity_score']:.1f} / 100" if kpis["avg_opportunity_score"] is not None else "N/A"
    k4.metric("Avg Opportunity Score", opp_val, "weighted viability & need", delta_color="off")

    eff_val = (
        f"{kpis['avg_effectiveness_score']:.1f} / 100"
        if kpis["avg_effectiveness_score"] is not None
        else "N/A"
    )
    eval_noun = "pilot" if kpis["evaluated_count"] == 1 else "pilots"
    k5.metric("Avg Effectiveness Score", eff_val, f"{kpis['evaluated_count']} evaluated {eval_noun}", delta_color="off")

    # ---------------------------------------------------------
    # PERSISTENT PINNED COMPARISON TRAY
    # ---------------------------------------------------------
    pinned_pilots = st.session_state.get("pinned_pilots", [])
    with st.container(border=True):
        tray_left, tray_actions = st.columns([7, 5])
        with tray_left:
            st.markdown(f"**📌 Compare Tray (`{len(pinned_pilots)} / {MAX_PINNED_PILOTS}`)**")
            if not pinned_pilots:
                st.caption("Inspect any pilot below and click **Pin for Comparison** to compare 2 to 4 pilots side by side.")
            else:
                chip_cols = st.columns(len(pinned_pilots))
                for idx, p_name in enumerate(pinned_pilots):
                    with chip_cols[idx]:
                        if st.button(f"✕ {p_name}", key=f"tray_unpin_{p_name}", width="stretch"):
                            unpin_pilot(p_name)
                            st.rerun()

        with tray_actions:
            b1, b2, b3 = st.columns([2, 2, 1])
            can_compare = len(pinned_pilots) >= 2
            with b1:
                if st.button(
                    f"Compare ({len(pinned_pilots)})",
                    type="primary",
                    disabled=not can_compare,
                    width="stretch",
                ):
                    render_comparison_dialog(df, freshness_summary["latest_date"])
            with b2:
                md_brief = (
                    build_cited_comparison_markdown(df, pinned_pilots, freshness_summary["latest_date"])
                    if can_compare
                    else ""
                )
                st.download_button(
                    "Cited Brief (MD)",
                    data=md_brief.encode("utf-8"),
                    file_name="gbi_cited_comparison_brief.md",
                    mime="text/markdown",
                    disabled=not can_compare,
                    width="stretch",
                )
            with b3:
                if st.button("Clear", disabled=len(pinned_pilots) == 0, width="stretch"):
                    clear_all_pins()
                    st.rerun()

    # Active Filter Summary String
    active_parts = build_active_filter_parts(all_statuses, all_demos, all_funding)
    if not active_parts:
        filter_banner_text = f"All **{len(filtered_df)} / {total_programs}** programs · No active filters"
    else:
        detail = " · ".join(f"**{lbl}:** {val}" for lbl, val in active_parts)
        f_word = "filter" if len(active_parts) == 1 else "filters"
        filter_banner_text = f"**{len(active_parts)} active {f_word}** ({detail}) · **{len(filtered_df)} / {total_programs}** programs"

    # ---------------------------------------------------------
    # 3 MAIN DASHBOARD TABS
    # ---------------------------------------------------------
    tab1, tab2, tab3 = st.tabs([
        "Strategic Forecast Matrix",
        "Software & Platform Landscape",
        "National Basic Income Directory (GBI / UBI)",
    ])

    # =========================================================
    # TAB 1: STRATEGIC FORECAST MATRIX
    # =========================================================
    with tab1:
        st.info(filter_banner_text)

        view_col, hint_col = st.columns([5, 7])
        with view_col:
            st.radio(
                "Primary visualization view",
                options=list(PRIMARY_VIEW_TO_PARAM.keys()),
                horizontal=True,
                key="primary_view",
                label_visibility="collapsed",
            )
        with hint_col:
            st.caption("Click any pilot marker, timeline bar, or outcome score bar to inspect full provenance & evaluation details.")

        selected_view = st.session_state["primary_view"]
        selected_metric = st.session_state["metric_toggle"]
        clicked_jurisdiction: str | None = None

        # Primary Visualization
        if selected_view == "Geographic Map":
            fig_map = build_map_figure(filtered_df, selected_metric)
            map_event = st.plotly_chart(
                fig_map,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="gbi_map_chart",
            )
            map_loc = _extract_selected_jurisdiction(map_event, allowed_jurisdictions)
            if map_loc and map_loc != st.session_state.get("_last_map_loc"):
                st.session_state["_last_map_loc"] = map_loc
                clicked_jurisdiction = map_loc

            with st.expander("Accessible Map Summary & Data Table"):
                metric_lbl = METRIC_LEGEND_LABELS[selected_metric]
                if selected_metric == "Effectiveness_Score":
                    eval_sub = _get_evaluated_subset(filtered_df)
                    st.write(
                        f"Map showing {len(eval_sub)} evaluated programs colored by {metric_lbl} "
                        f"({len(filtered_df) - len(eval_sub)} unevaluated programs excluded)."
                    )
                    st.dataframe(
                        eval_sub[["Jurisdiction", "Status", "Effectiveness_Score"]],
                        width="stretch",
                        hide_index=True,
                    )
                else:
                    st.write(f"Map showing {len(filtered_df)} guaranteed income programs colored by {metric_lbl}.")
                    st.dataframe(
                        filtered_df[["Jurisdiction", "Status", selected_metric]],
                        width="stretch",
                        hide_index=True,
                    )

        elif selected_view == "Pilot Timelines":
            ov_col, ov_note = st.columns([6, 6])
            with ov_col:
                st.toggle(
                    "Show Economic Context Overlay (U.S. Unemployment & CPI-U Inflation)",
                    key="show_econ_overlay",
                )
            with ov_note:
                st.caption("BLS LNS14000000 & CUSR0000SA0 (2018–2026) with COVID-19 & ARPA milestones")

            fig_timeline = build_pilot_timeline_figure(
                filtered_df,
                show_economic_context=st.session_state["show_econ_overlay"],
                economic_context=economic_context,
            )
            timeline_event = st.plotly_chart(
                fig_timeline,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="pilot_timeline_chart",
            )
            tl_loc = _extract_selected_jurisdiction(timeline_event, allowed_jurisdictions)
            if tl_loc and tl_loc != st.session_state.get("_last_timeline_loc"):
                st.session_state["_last_timeline_loc"] = tl_loc
                clicked_jurisdiction = tl_loc

            with st.expander("Accessible Pilot Timelines Summary & Data Table"):
                counts = filtered_df["Timeline_Category"].value_counts().to_dict()
                breakdown = ", ".join(f"{cnt} {cat}" for cat, cnt in counts.items())
                st.write(f"Pilot timelines across 2018–2027 covering {len(filtered_df)} programs ({breakdown}).")
                st.dataframe(
                    filtered_df[
                        ["Jurisdiction", "Status", "Timeline", "Timeline_Category", "Disbursement_Monthly", "Cohort_Size"]
                    ],
                    width="stretch",
                    hide_index=True,
                )

        else:  # Outcomes Synthesis
            evaluated_df = _get_evaluated_subset(filtered_df)
            if evaluated_df.empty:
                st.warning(
                    "No matching pilots have published evaluations. Published evaluation scores and outcome "
                    "summaries are currently available for completed pilots—adjust filters or click Reset All Filters."
                )
            else:
                o_left, o_right = st.columns(2)
                with o_left:
                    fig_themes = build_outcomes_theme_figure(evaluated_df)
                    st.plotly_chart(fig_themes, width="stretch", key="outcomes_theme_chart")
                with o_right:
                    fig_scores = build_outcomes_score_figure(evaluated_df)
                    outcomes_event = st.plotly_chart(
                        fig_scores,
                        width="stretch",
                        on_select="rerun",
                        selection_mode="points",
                        key="outcomes_score_chart",
                    )
                    out_loc = _extract_selected_jurisdiction(outcomes_event, allowed_jurisdictions)
                    if out_loc and out_loc != st.session_state.get("_last_outcomes_loc"):
                        st.session_state["_last_outcomes_loc"] = out_loc
                        clicked_jurisdiction = out_loc

                st.markdown(f"#### Published Evaluation Findings & Reports ({len(evaluated_df)} Evaluated Pilots)")
                eval_display = (
                    evaluated_df.sort_values(by=["Effectiveness_Score", "Jurisdiction"], ascending=[False, True])
                    .assign(
                        Outcome_Themes_Text=lambda d: d["Outcome_Themes"].apply(
                            lambda ts: ", ".join(ts) if ts else "—"
                        )
                    )[
                        ["Jurisdiction", "Effectiveness_Score", "Outcome_Themes_Text", "Eval_Summary", "Eval_Link"]
                    ]
                    .rename(
                        columns={
                            "Effectiveness_Score": "Effectiveness Score",
                            "Outcome_Themes_Text": "Outcome Themes",
                            "Eval_Summary": "Evaluation Summary",
                            "Eval_Link": "Report URL",
                        }
                    )
                )
                st.dataframe(
                    eval_display,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Report URL": st.column_config.LinkColumn("Report", display_text="Open Report"),
                    },
                )

        # Comparative Analytics Row (Funding Donut + Need vs Viability Matrix)
        c_donut, c_matrix = st.columns([4, 8])
        with c_donut:
            fig_donut = build_donut_figure(filtered_df)
            st.plotly_chart(fig_donut, width="stretch", key="funding_donut_chart")
            with st.expander("Funding Distribution Table"):
                f_counts = filtered_df.groupby("Funding_Category").size().reset_index(name="Programs")
                st.dataframe(f_counts, width="stretch", hide_index=True)

        with c_matrix:
            fig_matrix = build_risk_matrix_figure(filtered_df)
            matrix_event = st.plotly_chart(
                fig_matrix,
                width="stretch",
                on_select="rerun",
                selection_mode="points",
                key="risk_matrix_chart",
            )
            mat_loc = _extract_selected_jurisdiction(matrix_event, allowed_jurisdictions)
            if mat_loc and mat_loc != st.session_state.get("_last_matrix_loc"):
                st.session_state["_last_matrix_loc"] = mat_loc
                clicked_jurisdiction = mat_loc
            with st.expander("Strategic Evaluation Matrix Table"):
                st.dataframe(
                    filtered_df[["Jurisdiction", "Status", "Need_Index", "Viability_Score", "Cohort_Size"]],
                    width="stretch",
                    hide_index=True,
                )

        # Sync active jurisdiction from any chart click
        if clicked_jurisdiction:
            st.session_state["active_jurisdiction"] = clicked_jurisdiction
        elif (
            st.session_state.get("active_jurisdiction") not in matching_jurisdictions
            and matching_jurisdictions
        ):
            st.session_state["active_jurisdiction"] = matching_jurisdictions[0]

        st.divider()
        st.markdown("### Program Intelligence Details")
        if matching_jurisdictions:
            current_active = st.session_state.get("active_jurisdiction")
            if current_active not in matching_jurisdictions:
                current_active = matching_jurisdictions[0]
            chosen_loc = st.selectbox(
                "Inspect jurisdiction (synced with map, timeline, matrix, and outcome clicks):",
                options=matching_jurisdictions,
                index=matching_jurisdictions.index(current_active),
                key="tab1_detail_selector",
            )
            st.session_state["active_jurisdiction"] = chosen_loc
            render_program_details(df, chosen_loc, key_prefix="tab1")
        else:
            st.info("No jurisdictions match the current filters.")

    # =========================================================
    # TAB 2: SOFTWARE & PLATFORM LANDSCAPE
    # =========================================================
    with tab2:
        t2_banner, t2_reset = st.columns([9, 3])
        with t2_banner:
            st.info(f"Active Filters from Strategic Forecast Matrix: {filter_banner_text}")
        with t2_reset:
            st.button(
                "Reset All Filters",
                key="tab2_reset_btn",
                on_click=_reset_all_filters,
                width="stretch",
            )

        v_left, v_right = st.columns([8, 4])
        with v_left:
            st.radio(
                "Partner layer",
                options=list(PARTNER_LAYER_CONFIG.keys()),
                format_func=lambda k: PARTNER_LAYER_CONFIG[k]["label"],
                horizontal=True,
                key="partner_layer",
            )
            layer = st.session_state["partner_layer"]
            cfg = PARTNER_LAYER_CONFIG[layer]
            st.subheader(cfg["header"])
            st.caption(cfg["subtitle"])

            fig_partner, partner_table = build_partner_bar_chart(filtered_df, layer)
            st.plotly_chart(fig_partner, width="stretch", key="partner_bar_chart")

            with st.expander(f"{cfg['partner_label']} Market Share Table"):
                st.dataframe(partner_table, width="stretch", hide_index=True)

        with v_right:
            with st.container(border=True):
                st.markdown("#### Procurement Strategy: Why Methodologies Are Chosen")
                st.markdown("**Public Treasury Funds — American Rescue Plan Act (ARPA)**")
                st.markdown(
                    "- **Why it wins:** Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks.\n"
                    "- **The tradeoff:** Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."
                )
                st.divider()
                st.markdown("**Private Philanthropic Capital**")
                st.markdown(
                    "- **Why it wins:** Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy.\n"
                    "- **The tradeoff:** These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."
                )
                st.divider()
                st.markdown("**The Fintech Disbursement Layer**")
                st.markdown(
                    "- **Why it wins:** Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity.\n"
                    "- **The tradeoff:** Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."
                )

    # =========================================================
    # TAB 3: NATIONAL BASIC INCOME DIRECTORY
    # =========================================================
    with tab3:
        st.subheader("Complete Verified National Guaranteed Basic Income (GBI) & Universal Basic Income (UBI) Pilot Database")
        st.caption(
            "Search, sort, and export comprehensive program parameters, timelines, and administrators. "
            "Select any row to inspect full program intelligence below."
        )

        d1, d2, d3 = st.columns([6, 3, 3])
        with d1:
            search_term = st.text_input(
                "Search directory",
                placeholder="Filter by jurisdiction, status, intake/disbursement partner, or demographic...",
                label_visibility="collapsed",
            )
        with d2:
            st.button(
                "Reset Directory Filters",
                key="tab3_reset_btn",
                on_click=_reset_all_filters,
                width="stretch",
            )
        with d3:
            full_csv_bytes = _dataframe_to_csv_string(filtered_df, FULL_EXPORT_COLUMNS).encode("utf-8")
            st.download_button(
                "Download Full Cited CSV (27 cols)",
                data=full_csv_bytes,
                file_name="gbi_full_cited_directory_27cols.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        df_dir = filtered_df[TABLE_COLUMNS].copy()
        if search_term.strip():
            mask = (
                df_dir.astype(str)
                .apply(lambda col: col.str.contains(search_term.strip(), case=False, na=False))
                .any(axis=1)
            )
            df_dir = df_dir[mask].copy()

        df_dir = df_dir.reset_index(drop=True)
        table_event = st.dataframe(
            df_dir,
            width="stretch",
            hide_index=True,
            on_select="rerun",
            selection_mode="single-row",
            key="directory_table",
        )

        selected_rows = []
        if table_event and getattr(table_event, "selection", None):
            sel = table_event.selection
            selected_rows = sel.get("rows", []) if isinstance(sel, dict) else getattr(sel, "rows", [])

        if selected_rows and 0 <= selected_rows[0] < len(df_dir):
            row_jurisdiction = str(df_dir.iloc[selected_rows[0]]["Jurisdiction"])
            st.session_state["active_jurisdiction"] = row_jurisdiction
            st.divider()
            render_program_details(df, row_jurisdiction, key_prefix="tab3")

    # Sync non-default URL query parameters at end of rerun
    sync_query_params(all_statuses)


if __name__ == "__main__":
    main()
