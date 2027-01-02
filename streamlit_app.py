"""Streamlit entrypoint for the GBI Strategic Partnership & Evaluation Engine.

Designed to sit alongside the existing Dash app (`app.py`) in the repository root
without renaming, modifying, or deleting any existing files or breaking Dash CI tests.
Reads directly from `gbi_master_database.csv` (falling back to `data/gbi_programs.json`),
`data/economic_context.json`, and `theme_tokens.py`.
"""

from __future__ import annotations

import base64
import csv
import datetime
import html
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
import streamlit as st
from plotly.subplots import make_subplots

from scripts.validation_common import CSV_COLUMNS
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
COUNTY_CANDIDATES_FILENAME = os.path.join(BASE_DIR, "data", "county_candidates.csv")
STATE_LEGAL_RISK_FILENAME = os.path.join(BASE_DIR, "data", "state_legal_risk.json")
PILOT_EVALUATIONS_FILENAME = os.path.join(BASE_DIR, "data", "pilot_evaluations.json")
MASTER_EXPANSION_FILENAME = os.path.join(BASE_DIR, "data", "national_pilots_master.json")
PILOT_SYNC_REPORT_FILENAME = os.path.join(BASE_DIR, "data", "pilot_directory_sync_report.json")
STALE_THRESHOLD_DAYS = 180
DEFAULT_VIABILITY_WEIGHT_PCT = 60
DEFAULT_AUDIT_WEIGHT_PCT = 0
DEFAULT_BRAND_ORG = "GBI Strategic Evaluation Engine"
DEFAULT_BRAND_SUBTITLE = "Institutional Partnership, Capital Underwriting & Policy Evaluation"
MAX_LOGO_UPLOAD_BYTES = 2 * 1024 * 1024

INSTITUTIONAL_THEMES: dict[str, dict[str, str]] = {
    "Institutional Emerald": {
        "primary": "#0f6b58",
        "primary_dark": "#134e4a",
        "gradient": "linear-gradient(135deg, #0f172a 0%, #134e4a 100%)",
        "eyebrow": "#99f6e4",
        "soft": "#ecfdf5",
        "border_soft": "#a7f3d0",
        "text_on_soft": "#065f46",
    },
    "Private Bank Navy": {
        "primary": "#1e3a8a",
        "primary_dark": "#172554",
        "gradient": "linear-gradient(135deg, #0f172a 0%, #1e3a8a 100%)",
        "eyebrow": "#bfdbfe",
        "soft": "#eff6ff",
        "border_soft": "#bfdbfe",
        "text_on_soft": "#1e3a8a",
    },
    "Executive Slate": {
        "primary": "#334155",
        "primary_dark": "#1e293b",
        "gradient": "linear-gradient(135deg, #0f172a 0%, #334155 100%)",
        "eyebrow": "#cbd5e1",
        "soft": "#f1f5f9",
        "border_soft": "#cbd5e1",
        "text_on_soft": "#1e293b",
    },
    "Civic Burgundy": {
        "primary": "#881337",
        "primary_dark": "#4c0519",
        "gradient": "linear-gradient(135deg, #1f1218 0%, #881337 100%)",
        "eyebrow": "#fecdd3",
        "soft": "#fff1f2",
        "border_soft": "#fecdd3",
        "text_on_soft": "#881337",
    },
}

SOFTWARE_INTAKE_PLATFORMS = {
    "AidKit",
    "UpTogether",
    "FORWARD",
    "AidKit / YWCA",
    "AidKit / GiveDirectly",
    "GiveDirectly",
    "Steady",
}
GOV_INTAKE_AGENCIES = {
    "Allegheny County DHS",
    "City of Philadelphia",
    "Mayor\u2019s Office",
    "Birmingham City Government",
    "City of Saint Paul",
    "County Social Services",
    "SF Dept of Public Health",
    "BCFF / Mayor's Office",
    "City of Evanston / Northwestern",
    "State of Alaska DOR",
    "Federal HEW / SRI",
    "SF Human Services Agency",
    "Montgomery County HHS",
    "First 5 Sonoma County",
}

BASELINE_STATE_LEGAL_RISK: dict[str, dict] = {
    "IA": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Iowa HF 2319 prohibits local guaranteed income programs.",
        "active_bills": [],
    },
    "SD": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "South Dakota enacted statutory restriction on local UBI/GBI.",
        "active_bills": [],
    },
    "ID": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Idaho enacted statutory restriction on local guaranteed income.",
        "active_bills": [],
    },
    "AR": {
        "status": "Statutory Ban",
        "deduction": 100,
        "note": "Arkansas enacted statutory restriction on municipal GBI.",
        "active_bills": [],
    },
    "TX": {
        "status": "Active Litigation / Injunction",
        "deduction": 80,
        "note": "Texas AG & Supreme Court gift-clause challenges halted public pilots.",
        "active_bills": [],
    },
    "MO": {
        "status": "State Scrutiny / Preemption Risk",
        "deduction": 20,
        "note": "Recurring state preemption proposals targeting municipal cash pilots.",
        "active_bills": [],
    },
    "AL": {
        "status": "State Opposition Risk",
        "deduction": 20,
        "note": "Hostile state environment for public cash; private philanthropy preferred.",
        "active_bills": [],
    },
    "SC": {
        "status": "Preemption Risk",
        "deduction": 18,
        "note": "State-level legislative scrutiny on municipal unconditional cash.",
        "active_bills": [],
    },
    "NC": {
        "status": "Preemption Risk",
        "deduction": 20,
        "note": "Dillon's Rule constraints require careful statutory framing.",
        "active_bills": [],
    },
    "GA": {
        "status": "State Opposition Risk",
        "deduction": 15,
        "note": "Private philanthropic models bypass state restrictions.",
        "active_bills": [],
    },
    "FL": {
        "status": "State Opposition Risk",
        "deduction": 15,
        "note": "Private nonprofit models bypass state preemption scrutiny.",
        "active_bills": [],
    },
    "MS": {
        "status": "Preemption Risk",
        "deduction": 15,
        "note": "Private philanthropic funding structure recommended.",
        "active_bills": [],
    },
    "VA": {
        "status": "Dillon's Rule Scrutiny",
        "deduction": 10,
        "note": "Dillon's Rule authority check needed for public municipal funds.",
        "active_bills": [],
    },
    "PA": {
        "status": "Moderate Regulatory Friction",
        "deduction": 8,
        "note": "Requires state TANF/SNAP benefit waiver coordination.",
        "active_bills": [],
    },
    "MD": {
        "status": "Low Preemption Risk",
        "deduction": 5,
        "note": "Requires state public-benefit disregard verification.",
        "active_bills": [],
    },
}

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

FULL_EXPORT_COLUMNS: tuple[str, ...] = tuple(CSV_COLUMNS)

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
PAYMENT_RANGE_MIN = 200
PAYMENT_RANGE_MAX = 1500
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

EXCLUDED_PARTNERS = {"Unknown", "Pending RFP", "Not Disclosed"}
MAX_PINNED_PILOTS = 4

PARTNER_LAYER_CONFIG = {
    "Intake_Partner": {
        "label": "Intake Software & Admins",
        "title": "Tracked Sample Share: Disclosed Intake Platforms & Administrators",
        "partner_label": "Intake Partner",
        "header": "Disclosed Intake Share (Tracked Sample)",
        "subtitle": (
            "Reflects pilots with publicly disclosed intake partners only; "
            "toggle below to isolate commercial software platforms from government/CBO admins."
        ),
        "color": ACCESSIBLE_CHART_PALETTE[0],
    },
    "Disbursement_Partner": {
        "label": "Disbursement Fintech",
        "title": "Tracked Sample Share: Disclosed Fintech & Disbursement Partners",
        "partner_label": "Disbursement Partner",
        "header": "Disclosed Disbursement Share (Tracked Sample)",
        "subtitle": (
            "Reflects pilots with publicly disclosed payment rails only; "
            "undisclosed and pending-RFP programs are excluded from share counts."
        ),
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
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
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


def _format_compact_usd(amount: int | float) -> str:
    """Format dollar values compactly ($2.25M, $225K) so st.metric cards never truncate."""
    val = float(amount)
    abs_val = abs(val)
    sign = "-" if val < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        text = f"{abs_val / 1_000_000:.2f}".rstrip("0").rstrip(".")
        return f"{sign}${text}M"
    if abs_val >= 10_000:
        text = f"{abs_val / 1_000:.0f}"
        return f"{sign}${text}K"
    if abs_val >= 1_000:
        text = f"{abs_val / 1_000:.1f}".rstrip("0").rstrip(".")
        return f"{sign}${text}K"
    return f"{sign}${round(abs_val):,}"


def _format_compact_usd_range(low: int | float, high: int | float) -> str:
    return f"{_format_compact_usd(low)}\u2013{_format_compact_usd(high)}"


def _classify_intake_vendor_type(partner: object) -> str:
    text = "" if not _is_populated(partner) else str(partner).strip()
    if not text or text in {"Unknown", "Not Disclosed"}:
        return "Not Disclosed"
    if text == "Pending RFP":
        return "Pending RFP"
    if text in SOFTWARE_INTAKE_PLATFORMS:
        return "Software / Transfer Platform"
    if text in GOV_INTAKE_AGENCIES:
        return "Government Agency"
    return "Nonprofit / CBO / Research Partner"


def _derive_funding_track_2027(funding_cat: object, funding_detail: object, name: object) -> str:
    fc = "" if not _is_populated(funding_cat) else str(funding_cat).strip()
    fd = "" if not _is_populated(funding_detail) else str(funding_detail).lower()
    nm = "" if not _is_populated(name) else str(name).lower()
    if "rx kids" in nm or "tanf" in fd:
        return "TANF NRST & Philanthropy"
    if "sovereign" in fd or "negative income tax" in fd or "nit" in fd:
        return "Sovereign Wealth / Federal NIT"
    if "state general fund" in fd or "cdss" in fd or "state appropriation" in fd:
        return "State Appropriation"
    if fc == "Public ARPA":
        return "Historical ARPA (Expired Dec 2026)"
    if fc == "Public Municipal":
        return "Permanent County / Municipal Fund"
    if fc == "Public / Private Mix":
        return "Public / Private Mix"
    if fc == "Private Philanthropy":
        return "Private Philanthropy"
    return fc or "Pending / Seeking Funds"


def _extract_org_initials(org_name: str) -> str:
    words = [w for w in re.split(r"[^A-Za-z0-9]+", (org_name or "").strip()) if w]
    if not words:
        return "GBI"
    if len(words) == 1:
        return words[0][:3].upper()
    return "".join(w[0].upper() for w in words[:3])


def _build_monogram_seal_data_uri(org_name: str, primary_hex: str, eyebrow_hex: str) -> str:
    """Create a crisp offline SVG institutional seal encoded as a base64 data URI."""
    initials = html.escape(_extract_org_initials(org_name))
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64" width="64" height="64">'
        f'<rect x="2" y="2" width="60" height="60" rx="12" fill="{primary_hex}" '
        f'stroke="{eyebrow_hex}" stroke-width="2.5"/>'
        f'<rect x="7" y="7" width="50" height="50" rx="8" fill="none" '
        f'stroke="{eyebrow_hex}" stroke-opacity="0.45" stroke-width="1"/>'
        f'<text x="32" y="38" text-anchor="middle" font-family="Georgia, serif" '
        f'font-size="20" font-weight="700" letter-spacing="1" fill="#ffffff">{initials}</text>'
        "</svg>"
    )
    b64 = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return f"data:image/svg+xml;base64,{b64}"


def _encode_uploaded_logo(uploaded_file) -> str | None:
    """Safely encode an uploaded PNG/JPG/SVG file as a base64 data URI (<= 2 MB)."""
    if uploaded_file is None:
        return None
    raw_bytes = uploaded_file.getvalue()
    if not raw_bytes or len(raw_bytes) > MAX_LOGO_UPLOAD_BYTES:
        return None
    fname = str(getattr(uploaded_file, "name", "")).lower()
    if fname.endswith(".png"):
        mime = "image/png"
    elif fname.endswith((".jpg", ".jpeg")):
        mime = "image/jpeg"
    elif fname.endswith(".svg"):
        mime = "image/svg+xml"
    else:
        return None
    b64 = base64.b64encode(raw_bytes).decode("ascii")
    return f"data:{mime};base64,{b64}"


def build_brand_profile(
    org_name: str = DEFAULT_BRAND_ORG,
    subtitle: str = DEFAULT_BRAND_SUBTITLE,
    prepared_for: str = "",
    theme_name: str = "Institutional Emerald",
    logo_data_uri: str | None = None,
) -> dict[str, str]:
    """Assemble validated institutional branding tokens + offline logo URI."""
    clean_org = (org_name or "").strip() or DEFAULT_BRAND_ORG
    clean_sub = (subtitle or "").strip() or DEFAULT_BRAND_SUBTITLE
    clean_prep = (prepared_for or "").strip()
    resolved_theme_name = (
        theme_name if theme_name in INSTITUTIONAL_THEMES else "Institutional Emerald"
    )
    theme = INSTITUTIONAL_THEMES[resolved_theme_name]
    seal_uri = logo_data_uri or _build_monogram_seal_data_uri(
        clean_org, theme["primary"], theme["eyebrow"]
    )
    return {
        "org_name": clean_org,
        "subtitle": clean_sub,
        "prepared_for": clean_prep,
        "theme_name": resolved_theme_name,
        "primary": theme["primary"],
        "primary_dark": theme["primary_dark"],
        "gradient": theme["gradient"],
        "eyebrow": theme["eyebrow"],
        "soft": theme["soft"],
        "border_soft": theme["border_soft"],
        "text_on_soft": theme["text_on_soft"],
        "logo_uri": seal_uri,
        "has_custom_logo": "1" if logo_data_uri else "0",
    }


def apply_custom_opportunity_weights(
    dataframe: pd.DataFrame,
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
) -> pd.DataFrame:
    """Return a copy of the dataset with Opportunity_Score computed from custom Viability/Need weights."""
    v_pct = max(0, min(100, int(viability_weight_pct)))
    v_w = v_pct / 100.0
    n_w = (100 - v_pct) / 100.0
    out = dataframe.copy()
    out["Opportunity_Score"] = ((out["Viability_Score"] * v_w) + (out["Need_Index"] * n_w)).round(1)
    return out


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
    supplement_path: str = MASTER_EXPANSION_FILENAME,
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
        raise ValueError(f"Dataset is missing required column(s): {', '.join(missing_columns)}")

    # Merge unified national_pilots_master.json expansion & post-ARPA status overrides if present
    if "Program_Era" not in dataframe.columns:
        dataframe["Program_Era"] = "Modern Pilot (2018+)"

    if supplement_path and os.path.exists(supplement_path):
        try:
            with open(supplement_path, encoding="utf-8") as fh:
                supp = json.load(fh)
            overrides = supp.get("status_overrides", {}) if isinstance(supp, dict) else {}
            if isinstance(overrides, dict):
                for j_name, patch in overrides.items():
                    if not isinstance(patch, dict):
                        continue
                    idx_mask = dataframe["Jurisdiction"] == j_name
                    if idx_mask.any():
                        for col_k, col_v in patch.items():
                            if col_k not in dataframe.columns:
                                dataframe[col_k] = None
                            dataframe.loc[idx_mask, col_k] = col_v

            additions = supp.get("additional_programs", []) if isinstance(supp, dict) else []
            if isinstance(additions, list) and additions:
                existing_names = set(dataframe["Jurisdiction"].dropna().astype(str).tolist())
                new_rows = [
                    r
                    for r in additions
                    if isinstance(r, dict) and str(r.get("Jurisdiction", "")) not in existing_names
                ]
                if new_rows:
                    add_df = pd.DataFrame(new_rows)
                    dataframe = pd.concat([dataframe, add_df], ignore_index=True)
        except (OSError, json.JSONDecodeError, TypeError, ValueError):
            pass

    dataframe["Program_Era"] = dataframe["Program_Era"].fillna("Modern Pilot (2018+)").astype(str)
    dataframe["Vendor_Type_Intake"] = [
        _classify_intake_vendor_type(v) for v in dataframe["Intake_Partner"]
    ]
    if "Funding_Track_2027" not in dataframe.columns:
        dataframe["Funding_Track_2027"] = None
    dataframe["Funding_Track_2027"] = [
        str(ft).strip() if _is_populated(ft) else _derive_funding_track_2027(fc, fd, nm)
        for ft, fc, fd, nm in zip(
            dataframe["Funding_Track_2027"],
            dataframe["Funding_Category"],
            dataframe["Funding_Detail"],
            dataframe["Jurisdiction"],
            strict=True,
        )
    ]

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
    modern_only: bool = True,
) -> pd.DataFrame:
    statuses = list(selected_statuses)
    demos = (
        list(selected_demos)
        if selected_demos
        else base_df["Demographic"].dropna().unique().tolist()
    )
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

    era_series = (
        base_df["Program_Era"]
        if "Program_Era" in base_df.columns
        else pd.Series("Modern Pilot (2018+)", index=base_df.index)
    )
    if modern_only:
        era_mask = era_series == "Modern Pilot (2018+)"
        cohort_mask = base_df["Cohort_Size"].between(cohort_low, cohort_high, inclusive="both")
        year_mask = base_df["Launch_Year"].between(year_low, year_high, inclusive="both")
    else:
        era_mask = pd.Series(True, index=base_df.index)
        is_hist = era_series != "Modern Pilot (2018+)"
        cohort_mask = (
            base_df["Cohort_Size"].between(cohort_low, cohort_high, inclusive="both") | is_hist
        )
        year_mask = base_df["Launch_Year"].between(year_low, year_high, inclusive="both") | is_hist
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
        era_mask
        & (base_df["Status"].isin(statuses))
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


DIRECTORY_SORT_DEFAULT = "Default Order"


def _dataframe_to_csv_string(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    export_cols = [c for c in columns if c in frame.columns]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(export_cols)
    for _, row in frame[export_cols].iterrows():
        writer.writerow(["" if pd.isna(row[c]) else row[c] for c in export_cols])
    return buffer.getvalue()


def _normalize_sort_spec(
    columns: Sequence[str],
    sort_by: str | Sequence[str] | None,
    sort_ascending: bool | Sequence[bool],
) -> tuple[list[str], list[bool]]:
    if not sort_by:
        return [], []
    if isinstance(sort_by, str):
        raw_cols = [sort_by]
    else:
        raw_cols = [str(c) for c in sort_by]

    if isinstance(sort_ascending, bool):
        raw_asc = [sort_ascending] * len(raw_cols)
    else:
        asc_list = [bool(v) for v in sort_ascending]
        raw_asc = [asc_list[i] if i < len(asc_list) else False for i in range(len(raw_cols))]

    available = set(columns)
    valid_cols: list[str] = []
    valid_asc: list[bool] = []
    for col, asc in zip(raw_cols, raw_asc, strict=False):
        if col and col != DIRECTORY_SORT_DEFAULT and col in available and col not in valid_cols:
            valid_cols.append(col)
            valid_asc.append(asc)
    return valid_cols, valid_asc


def prepare_directory_dataframe(
    filtered_df: pd.DataFrame,
    search_term: str = "",
    sort_by: str | Sequence[str] | None = None,
    sort_ascending: bool | Sequence[bool] = False,
) -> pd.DataFrame:
    """Apply Directory search and deterministic sort while preserving all canonical columns."""
    if filtered_df is None or filtered_df.empty:
        return (
            pd.DataFrame(columns=list(FULL_EXPORT_COLUMNS))
            if filtered_df is None
            else filtered_df.iloc[0:0].copy().reset_index(drop=True)
        )

    out = filtered_df.copy()
    query = (search_term or "").strip()
    if query:
        search_cols = [c for c in TABLE_COLUMNS if c in out.columns] or list(out.columns)
        mask = (
            out[search_cols]
            .astype(str)
            .apply(lambda col: col.str.contains(query, case=False, na=False, regex=False))
            .any(axis=1)
        )
        out = out[mask].copy()

    sort_cols, sort_asc = _normalize_sort_spec(out.columns, sort_by, sort_ascending)
    if sort_cols and not out.empty:
        out = out.sort_values(
            by=sort_cols,
            ascending=sort_asc,
            kind="mergesort",
            na_position="last",
            key=lambda s: (
                s
                if pd.api.types.is_numeric_dtype(s)
                else s.map(lambda v: v.lower() if isinstance(v, str) else v)
            ),
        )

    return out.reset_index(drop=True)


def build_directory_export_csv(
    filtered_df: pd.DataFrame,
    search_term: str = "",
    sort_by: str | Sequence[str] | None = None,
    sort_ascending: bool | Sequence[bool] = False,
) -> str:
    """Serialize the exact visible Directory rows and sort order with all FULL_EXPORT_COLUMNS."""
    visible_df = prepare_directory_dataframe(
        filtered_df,
        search_term=search_term,
        sort_by=sort_by,
        sort_ascending=sort_ascending,
    )
    return _dataframe_to_csv_string(visible_df, FULL_EXPORT_COLUMNS)


def build_directory_filter_badge(
    visible_count: int,
    total_count: int,
    search_term: str = "",
    sort_by: str | Sequence[str] | None = None,
    sort_ascending: bool | Sequence[bool] = False,
    sidebar_filtered: bool = False,
) -> dict[str, str]:
    """Format visible Directory row count and active filter/sort status for the Directory badge."""
    safe_visible = max(0, int(visible_count))
    safe_total = max(0, int(total_count))
    count_label = f"{safe_visible:,} / {safe_total:,} programs"

    query = (search_term or "").strip()
    sort_cols, sort_asc = _normalize_sort_spec(TABLE_COLUMNS, sort_by, sort_ascending)

    parts: list[str] = []
    if query:
        parts.append(f'Table filter active ("{query}")')
    if sidebar_filtered:
        parts.append("Sidebar filters active")
    if sort_cols:
        sort_desc = ", ".join(
            f"{col.replace('_', ' ')} ({'asc' if asc else 'desc'})"
            for col, asc in zip(sort_cols, sort_asc, strict=False)
        )
        parts.append(f"Sorted by {sort_desc}")

    status_label = " · ".join(parts) if parts else "All programs shown"

    if safe_visible == 0:
        tone = "red"
    elif query or sidebar_filtered:
        tone = "amber"
    else:
        tone = "green"

    return {
        "count_label": count_label,
        "status_label": status_label,
        "tone": tone,
        "summary_text": f"{count_label} · {status_label}",
    }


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


def _extract_state_abbr_from_jurisdiction(jurisdiction: object) -> str | None:
    if not _is_populated(jurisdiction):
        return None
    m = re.search(r",\s*([A-Z]{2})\b", str(jurisdiction))
    return m.group(1).upper() if m else None


def _estimate_duration_months(row: pd.Series) -> int | None:
    start_d = row.get("Timeline_Start")
    end_d = row.get("Timeline_End")
    is_milestone = bool(row.get("Timeline_Is_Milestone", False))
    if is_milestone or start_d is None or end_d is None or pd.isna(start_d) or pd.isna(end_d):
        return None
    try:
        s_ts = pd.Timestamp(start_d)
        e_ts = pd.Timestamp(end_d)
        days = (e_ts - s_ts).days
        if days < 28:
            return None
        return max(1, round(days / 30.4375))
    except (TypeError, ValueError):
        return None


def _lookup_launch_macro_context(
    launch_year: object,
    timeline_start: object,
    economic_context: dict | None,
) -> dict[str, object]:
    """Match a pilot's launch quarter to exact BLS LNS14000000 & CUSR0000SA0 readings."""
    series = economic_context.get("series", []) if isinstance(economic_context, dict) else []
    if not series:
        return {
            "quarter": "BLS data unavailable",
            "unemployment_rate": None,
            "cpi_yoy_inflation": None,
        }

    target_quarter: str | None = None
    if timeline_start is not None and not pd.isna(timeline_start):
        try:
            ts = pd.Timestamp(timeline_start)
            q_num = ((ts.month - 1) // 3) + 1
            target_quarter = f"{ts.year} Q{q_num}"
        except (TypeError, ValueError):
            target_quarter = None
    elif _is_populated(launch_year):
        try:
            target_quarter = f"{int(float(launch_year))} Q1"
        except (TypeError, ValueError):
            target_quarter = None

    if target_quarter:
        for entry in series:
            if str(entry.get("quarter", "")).strip() == target_quarter:
                return {
                    "quarter": target_quarter,
                    "unemployment_rate": entry.get("unemployment_rate"),
                    "cpi_yoy_inflation": entry.get("cpi_yoy_inflation"),
                }

    q_label = (
        f"{target_quarter} (outside BLS 2018\u20132026 series)"
        if target_quarter
        else "Not reported"
    )
    return {
        "quarter": q_label,
        "unemployment_rate": None,
        "cpi_yoy_inflation": None,
    }


def compute_pilot_audit_profile(
    row: pd.Series,
    legal_risk_data: dict | None = None,
    evaluations_lookup: dict[str, dict] | None = None,
    economic_context: dict | None = None,
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
    audit_weight_pct: int = DEFAULT_AUDIT_WEIGHT_PCT,
) -> dict[str, object]:
    """Compute a deterministic, bank-grade audit & scrutiny profile for a single pilot record."""
    jurisdiction = str(row.get("Jurisdiction", "Unknown")).strip()
    state_abbr = _extract_state_abbr_from_jurisdiction(jurisdiction)
    states_map = (legal_risk_data or {}).get("states", {})
    st_info = states_map.get(state_abbr, {}) if state_abbr else {}
    deduction = float(st_info.get("deduction", 0)) if st_info else 0.0
    if deduction >= 80:
        legal_severity = "CRITICAL"
    elif deduction >= 15:
        legal_severity = "ELEVATED"
    else:
        legal_severity = "LOW"
    legal_status = (
        str(st_info.get("status", "Neutral / No Known Ban"))
        if st_info
        else "Multi-State / Check Local"
    )
    active_bills = st_info.get("active_bills") or []

    cohort_val = round(float(row["Cohort_Size"])) if _is_populated(row.get("Cohort_Size")) else None
    monthly_num, is_non_std = parse_monthly_disbursement(row.get("Disbursement_Monthly"))
    duration_mo = _estimate_duration_months(row)
    implied_direct_usd = (
        round(cohort_val * monthly_num * duration_mo)
        if (cohort_val is not None and monthly_num is not None and duration_mo is not None)
        else None
    )
    admin_low_usd = round(implied_direct_usd * 0.10) if implied_direct_usd is not None else None
    admin_high_usd = round(implied_direct_usd * 0.15) if implied_direct_usd is not None else None

    intake = (
        str(row.get("Intake_Partner", "")).strip()
        if _is_populated(row.get("Intake_Partner"))
        else ""
    )
    disb = (
        str(row.get("Disbursement_Partner", "")).strip()
        if _is_populated(row.get("Disbursement_Partner"))
        else ""
    )
    intake_disclosed = bool(intake) and intake not in EXCLUDED_PARTNERS
    disb_disclosed = bool(disb) and disb not in EXCLUDED_PARTNERS
    has_source_url = _is_safe_http_url(row.get("Source_URL"))
    verified_date = (
        str(row.get("Last_Verified_Date", "")).strip()
        if _is_populated(row.get("Last_Verified_Date"))
        else "Unknown"
    )
    is_fresh = not is_record_stale(verified_date)
    eval_rec = (evaluations_lookup or {}).get(jurisdiction)
    has_eval = (
        _is_populated(row.get("Effectiveness_Score"))
        or _is_safe_http_url(row.get("Eval_Link"))
        or eval_rec is not None
    )
    has_capital_inputs = (
        cohort_val is not None and monthly_num is not None and duration_mo is not None
    )

    checks = {
        "Primary Source URL Verified": has_source_url,
        "Verification Fresh (<=180d)": is_fresh,
        "Intake Partner Disclosed": intake_disclosed,
        "Disbursement Rail Disclosed": disb_disclosed,
        "Independent Evaluation Linked": has_eval,
        "Complete Capital Parameters": has_capital_inputs,
    }
    passed = sum(1 for v in checks.values() if v)
    completeness_pct = round((passed / len(checks)) * 100)
    if completeness_pct >= 83:
        confidence_tier = "Tier 1 - Audit-Ready"
        tier_code = "tier1"
    elif completeness_pct >= 50:
        confidence_tier = "Tier 2 - Partial Disclosure"
        tier_code = "tier2"
    else:
        confidence_tier = "Tier 3 - Gaps Flagged"
        tier_code = "tier3"

    funding_track = (
        str(row.get("Funding_Track_2027", "")).strip()
        if _is_populated(row.get("Funding_Track_2027"))
        else _derive_funding_track_2027(
            row.get("Funding_Category"), row.get("Funding_Detail"), jurisdiction
        )
    )
    is_expired_arpa = (
        "ARPA" in funding_track or str(row.get("Funding_Category", "")).strip() == "Public ARPA"
    )
    replicability_2027 = (
        "Historical ARPA Only (Expired Dec 31, 2026)"
        if is_expired_arpa
        else f"2027-Viable ({funding_track})"
    )

    risk_flags: list[str] = []
    if is_expired_arpa:
        risk_flags.append(
            "ARPA SLFRF funding expired Dec 31, 2026; requires non-ARPA capital replacement for 2027 replication."
        )
    if legal_severity == "CRITICAL":
        risk_flags.append(
            f"Critical state legal barrier ({state_abbr}: {legal_status}); public treasury funds blocked."
        )
    elif legal_severity == "ELEVATED":
        risk_flags.append(
            f"Elevated state legislative scrutiny ({state_abbr}: {legal_status}); private wrapper advised."
        )
    if not intake_disclosed:
        risk_flags.append("Intake software / administrator not publicly disclosed.")
    if not disb_disclosed:
        risk_flags.append("Disbursement fintech / payment rail not publicly disclosed.")
    if not has_eval:
        risk_flags.append("No published independent evaluation report linked yet.")
    if is_non_std:
        risk_flags.append(
            "Non-standard or tiered payment structure; unit-cost comparisons require cadence review."
        )
    if not is_fresh:
        risk_flags.append(
            f"Verification date ({verified_date}) exceeds 180-day freshness threshold."
        )
    if not risk_flags:
        risk_flags.append(
            "No material provenance, vendor-disclosure, or post-ARPA compliance gaps flagged."
        )

    macro_ctx = _lookup_launch_macro_context(
        row.get("Launch_Year"), row.get("Timeline_Start"), economic_context
    )

    v_pct = max(0, min(100, int(viability_weight_pct)))
    n_pct = 100 - v_pct
    a_pct = max(0, min(30, int(audit_weight_pct)))
    need_v = float(row["Need_Index"]) if _is_populated(row.get("Need_Index")) else None
    viab_v = float(row["Viability_Score"]) if _is_populated(row.get("Viability_Score")) else None
    if viab_v is not None and need_v is not None:
        weighted_opp = round((viab_v * (v_pct / 100.0)) + (need_v * (n_pct / 100.0)), 1)
    elif _is_populated(row.get("Opportunity_Score")):
        weighted_opp = float(row["Opportunity_Score"])
    else:
        weighted_opp = None

    if weighted_opp is not None:
        if a_pct > 0:
            eff_v = (v_pct / 100.0) * (1.0 - a_pct / 100.0)
            eff_n = (n_pct / 100.0) * (1.0 - a_pct / 100.0)
            eff_a = a_pct / 100.0
            decision_score = round(
                (weighted_opp * (1.0 - eff_a)) + (float(completeness_pct) * eff_a), 1
            )
            score_formula = (
                f"({viab_v:.0f} x {eff_v:.2f}) + ({need_v:.0f} x {eff_n:.2f}) + "
                f"(Audit {completeness_pct}% x {eff_a:.2f}) = {decision_score}"
                if (viab_v is not None and need_v is not None)
                else f"Weighted Decision Score = {decision_score}"
            )
        else:
            decision_score = weighted_opp
            score_formula = (
                f"({viab_v:.0f} x {v_pct / 100.0:.2f}) + ({need_v:.0f} x {n_pct / 100.0:.2f}) "
                f"= {decision_score}"
                if (viab_v is not None and need_v is not None)
                else f"Opportunity Score = {decision_score}"
            )
    else:
        decision_score = None
        score_formula = "N/A"

    return {
        "jurisdiction": jurisdiction,
        "state_abbr": state_abbr or "Multi/US",
        "status": str(row.get("Status", "N/A")),
        "era": str(row.get("Program_Era", "Modern Pilot (2018+)")),
        "demographic": str(row.get("Demographic", "N/A")),
        "timeline": str(row.get("Timeline", "N/A")),
        "duration_months": duration_mo,
        "cohort_size": cohort_val,
        "disbursement_monthly": str(row.get("Disbursement_Monthly", "N/A")),
        "monthly_numeric": monthly_num,
        "is_non_standard_payment": is_non_std,
        "implied_direct_usd": implied_direct_usd,
        "admin_low_usd": admin_low_usd,
        "admin_high_usd": admin_high_usd,
        "funding_category": str(row.get("Funding_Category", "N/A")),
        "funding_track_2027": funding_track,
        "funding_detail": str(row.get("Funding_Detail", "N/A")),
        "is_expired_arpa": is_expired_arpa,
        "replicability_2027": replicability_2027,
        "intake_partner": intake or "Not Disclosed",
        "vendor_type_intake": str(
            row.get("Vendor_Type_Intake", _classify_intake_vendor_type(intake))
        ),
        "disbursement_partner": disb or "Not Disclosed",
        "vendor_rationale": str(row.get("Vendor_Rationale", "N/A")),
        "need_index": float(row["Need_Index"]) if _is_populated(row.get("Need_Index")) else None,
        "viability_score": (
            float(row["Viability_Score"]) if _is_populated(row.get("Viability_Score")) else None
        ),
        "opportunity_score": weighted_opp,
        "decision_score": decision_score,
        "score_formula": score_formula,
        "viability_weight_pct": v_pct,
        "need_weight_pct": n_pct,
        "audit_weight_pct": a_pct,
        "effectiveness_score": (
            float(row["Effectiveness_Score"])
            if _is_populated(row.get("Effectiveness_Score"))
            else None
        ),
        "need_math": str(row.get("Need_Math", "N/A")),
        "viability_math": str(row.get("Viability_Math", "N/A")),
        "legal_status": legal_status,
        "legal_severity": legal_severity,
        "active_bills_count": len(active_bills),
        "outcome_themes": tuple(row.get("Outcome_Themes") or ()),
        "eval_summary": (
            str(row.get("Eval_Summary", "")).strip()
            if _is_populated(row.get("Eval_Summary"))
            else None
        ),
        "eval_link": (
            str(row.get("Eval_Link", "")).strip()
            if _is_safe_http_url(row.get("Eval_Link"))
            else None
        ),
        "source_url": (
            str(row.get("Source_URL", "")).strip()
            if _is_safe_http_url(row.get("Source_URL"))
            else None
        ),
        "deployment_playbook": (
            str(row.get("Deployment_Playbook", "")).strip()
            if _is_populated(row.get("Deployment_Playbook"))
            else None
        ),
        "last_verified_date": verified_date,
        "is_fresh": is_fresh,
        "structured_eval": eval_rec,
        "checks": checks,
        "checks_passed": passed,
        "checks_total": len(checks),
        "completeness_pct": completeness_pct,
        "confidence_tier": confidence_tier,
        "tier_code": tier_code,
        "risk_flags": risk_flags,
        "macro_launch": macro_ctx,
    }


def _svg_score_comparison_chart(profiles: list[dict[str, object]]) -> str:
    """Render an offline pure-SVG grouped bar chart comparing 4 deterministic scores across pilots."""
    metrics = [
        ("Need", "need_index", "#0f6b58"),
        ("Viability", "viability_score", "#1d4ed8"),
        ("Opportunity", "opportunity_score", "#7c3aed"),
        ("Effectiveness", "effectiveness_score", "#d97706"),
    ]
    n_p = max(1, len(profiles))
    width = 920
    margin_l, margin_r, margin_t, margin_b = 52, 24, 38, 72
    plot_w = width - margin_l - margin_r
    height = 290
    plot_h = height - margin_t - margin_b
    group_w = plot_w / n_p
    bar_w = min(30, (group_w * 0.72) / len(metrics))

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Comparative Score Benchmark Chart" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif;">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="8"/>',
    ]
    for tick in (0, 25, 50, 75, 100):
        y = margin_t + plot_h * (1.0 - tick / 100.0)
        parts.append(
            f'<line x1="{margin_l}" y1="{y:.1f}" x2="{width - margin_r}" y2="{y:.1f}" '
            'stroke="#e2e8f0" stroke-width="1"/>'
        )
        parts.append(
            f'<text x="{margin_l - 8}" y="{y + 4:.1f}" text-anchor="end" '
            f'font-size="11" fill="#64748b">{tick}</text>'
        )

    leg_x = margin_l
    for lbl, _, color in metrics:
        parts.append(f'<rect x="{leg_x}" y="10" width="12" height="12" rx="2" fill="{color}"/>')
        parts.append(
            f'<text x="{leg_x + 17}" y="20" font-size="11.5" font-weight="600" '
            f'fill="#1e293b">{html.escape(lbl)}</text>'
        )
        leg_x += 125

    for idx, prof in enumerate(profiles):
        gx = (
            margin_l
            + idx * group_w
            + (group_w - bar_w * len(metrics) - 4 * (len(metrics) - 1)) / 2.0
        )
        for m_idx, (_, key, color) in enumerate(metrics):
            val = prof.get(key)
            bx = gx + m_idx * (bar_w + 4)
            if val is not None:
                v_clamped = max(0.0, min(100.0, float(val)))
                bh = plot_h * (v_clamped / 100.0)
                by = margin_t + plot_h - bh
                parts.append(
                    f'<rect x="{bx:.1f}" y="{by:.1f}" width="{bar_w:.1f}" '
                    f'height="{bh:.1f}" rx="3" fill="{color}"/>'
                )
                parts.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by - 4:.1f}" text-anchor="middle" '
                    f'font-size="10" font-weight="700" fill="#0f172a">'
                    f"{_format_score(v_clamped)}</text>"
                )
            else:
                by = margin_t + plot_h - 14
                parts.append(
                    f'<text x="{bx + bar_w / 2:.1f}" y="{by:.1f}" text-anchor="middle" '
                    'font-size="9" fill="#94a3b8">N/A</text>'
                )

        j_lbl = str(prof["jurisdiction"])
        if len(j_lbl) > 26:
            line1 = j_lbl[:24]
            line2 = j_lbl[24:48] + ("..." if len(j_lbl) > 48 else "")
        else:
            line1, line2 = j_lbl, ""
        cx = margin_l + (idx + 0.5) * group_w
        parts.append(
            f'<text x="{cx:.1f}" y="{margin_t + plot_h + 20}" text-anchor="middle" '
            f'font-size="11.5" font-weight="700" fill="#0f172a">{html.escape(line1)}</text>'
        )
        if line2:
            parts.append(
                f'<text x="{cx:.1f}" y="{margin_t + plot_h + 35}" text-anchor="middle" '
                f'font-size="10.5" fill="#475569">{html.escape(line2)}</text>'
            )

    parts.append("</svg>")
    return "".join(parts)


def _svg_capital_benchmark_chart(profiles: list[dict[str, object]]) -> str:
    """Render an offline pure-SVG horizontal bar chart of Implied Direct Cash Outlay ($)."""
    width = 920
    row_h = 46
    margin_l, margin_r, margin_t, margin_b = 240, 140, 32, 20
    height = margin_t + margin_b + row_h * max(1, len(profiles))
    plot_w = width - margin_l - margin_r
    outlays = [
        float(p["implied_direct_usd"]) for p in profiles if p.get("implied_direct_usd") is not None
    ]
    max_val = max(outlays) if outlays else 1.0

    parts = [
        f'<svg viewBox="0 0 {width} {height}" width="100%" role="img" '
        'aria-label="Implied Direct Capital Outlay Chart" '
        'style="font-family: -apple-system, BlinkMacSystemFont, Segoe UI, Roboto, sans-serif;">',
        '<rect x="0" y="0" width="100%" height="100%" fill="#ffffff" rx="8"/>',
        f'<text x="{margin_l}" y="20" font-size="11.5" font-weight="700" fill="#334155">'
        "Implied Direct Cash Outlay (Cohort x Disclosed Monthly Rate x Parsed Duration; "
        "Uncalculated if Incomplete)</text>",
    ]
    for idx, prof in enumerate(profiles):
        y = margin_t + idx * row_h
        j_short = str(prof["jurisdiction"])
        if len(j_short) > 32:
            j_short = j_short[:30] + "..."
        parts.append(
            f'<text x="{margin_l - 10}" y="{y + 22}" text-anchor="end" '
            f'font-size="11.5" font-weight="600" fill="#0f172a">{html.escape(j_short)}</text>'
        )
        outlay = prof.get("implied_direct_usd")
        if outlay is not None and max_val > 0:
            bw = max(6.0, plot_w * (float(outlay) / max_val))
            bar_color = "#b45309" if prof.get("is_expired_arpa") else "#0f6b58"
            parts.append(
                f'<rect x="{margin_l}" y="{y + 7}" width="{bw:.1f}" height="24" '
                f'rx="4" fill="{bar_color}"/>'
            )
            lbl_txt = (
                f"{_format_compact_usd(float(outlay))} "
                f"({int(prof['cohort_size']):,} x {prof['duration_months']}m)"
            )
            parts.append(
                f'<text x="{margin_l + bw + 8:.1f}" y="{y + 23}" font-size="11" '
                f'font-weight="700" fill="#0f172a">{html.escape(lbl_txt)}</text>'
            )
        else:
            parts.append(
                f'<rect x="{margin_l}" y="{y + 7}" width="180" height="24" rx="4" '
                'fill="#f1f5f9" stroke="#cbd5e1" stroke-dasharray="4 2"/>'
            )
            parts.append(
                f'<text x="{margin_l + 10}" y="{y + 23}" font-size="10.5" fill="#64748b">'
                "Not calculable (variable/open)</text>"
            )
    parts.append("</svg>")
    return "".join(parts)


def build_executive_comparison_html(
    base_df: pd.DataFrame,
    pinned_pilots: Sequence[str],
    latest_verified_date: str,
    legal_risk_data: dict | None = None,
    evaluations_list: list[dict] | None = None,
    economic_context: dict | None = None,
    brand: dict[str, str] | None = None,
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
    audit_weight_pct: int = DEFAULT_AUDIT_WEIGHT_PCT,
) -> str:
    """Generate a self-contained, bank-grade HTML Executive Comparative Decision Dossier."""
    pinned_df = get_pinned_dataframe(base_df, pinned_pilots)
    if pinned_df.empty:
        return ""

    eval_lookup = {
        str(e["jurisdiction"]): e
        for e in (evaluations_list or [])
        if isinstance(e, dict) and e.get("jurisdiction")
    }
    active_brand = brand or build_brand_profile()
    v_pct = max(0, min(100, int(viability_weight_pct)))
    n_pct = 100 - v_pct
    a_pct = max(0, min(30, int(audit_weight_pct)))
    weight_summary = (
        f"{v_pct}% Viability / {n_pct}% Need (Audit Blend: {a_pct}%)"
        if a_pct > 0
        else f"{v_pct}% Viability / {n_pct}% Need"
    )
    profiles = [
        compute_pilot_audit_profile(
            row,
            legal_risk_data=legal_risk_data,
            evaluations_lookup=eval_lookup,
            economic_context=economic_context,
            viability_weight_pct=v_pct,
            audit_weight_pct=a_pct,
        )
        for _, row in pinned_df.iterrows()
    ]

    generated_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")
    total_cohort = sum(int(p["cohort_size"]) for p in profiles if p["cohort_size"] is not None)
    calc_outlays = [
        float(p["implied_direct_usd"]) for p in profiles if p["implied_direct_usd"] is not None
    ]
    total_outlay_str = _format_compact_usd(sum(calc_outlays)) if calc_outlays else "N/A"
    opp_scores = [float(p["decision_score"]) for p in profiles if p["decision_score"] is not None]
    avg_opp_str = f"{sum(opp_scores) / len(opp_scores):.1f} / 100" if opp_scores else "N/A"
    avg_prov_pct = round(sum(int(p["completeness_pct"]) for p in profiles) / len(profiles))
    ranked_profiles = sorted(
        profiles,
        key=lambda p: (
            p["decision_score"] if p["decision_score"] is not None else -1.0,
            int(p["completeness_pct"]),
        ),
        reverse=True,
    )
    top_rec = ranked_profiles[0]
    top_opp_str = (
        f"{_format_score(top_rec['decision_score'])}/100"
        if top_rec["decision_score"] is not None
        else "N/A"
    )

    latest_macro_txt = "BLS series unavailable"
    if isinstance(economic_context, dict) and economic_context.get("series"):
        last_pt = economic_context["series"][-1]
        latest_macro_txt = (
            f"{last_pt.get('quarter', 'Latest')}: Unemployment {last_pt.get('unemployment_rate')}% | "
            f"CPI-U YoY {last_pt.get('cpi_yoy_inflation')}%"
        )

    def _e(val: object, fallback: str = "Not Disclosed") -> str:
        if val is None or (isinstance(val, str) and not val.strip()):
            return html.escape(fallback)
        return html.escape(str(val).strip())

    def _link(url: str | None, label: str) -> str:
        if url and _is_safe_http_url(url):
            safe_u = html.escape(url, quote=True)
            return f'<a href="{safe_u}" target="_blank" rel="noopener noreferrer">{html.escape(label)}</a>'
        return '<span class="muted">Not linked</span>'

    cards_html = []
    for rank_idx, prof in enumerate(ranked_profiles, start=1):
        opp_txt = (
            f"{_format_score(prof['decision_score'])} / 100"
            if prof["decision_score"] is not None
            else "N/A"
        )
        outlay_txt = (
            f"{_format_compact_usd(float(prof['implied_direct_usd']))} "
            f"(${int(prof['implied_direct_usd']):,})"
            if prof["implied_direct_usd"] is not None
            else "Not calculable (open/variable)"
        )
        cohort_fmt = f"{prof['cohort_size']:,}" if prof["cohort_size"] is not None else "N/A"
        sev_cls = {
            "CRITICAL": "badge-red",
            "ELEVATED": "badge-amber",
            "LOW": "badge-green",
        }.get(str(prof["legal_severity"]), "badge-slate")
        arpa_cls = "badge-amber" if prof["is_expired_arpa"] else "badge-green"
        tier_cls = {"tier1": "badge-green", "tier2": "badge-amber", "tier3": "badge-red"}[
            str(prof["tier_code"])
        ]
        formula_str = str(prof["score_formula"])
        cards_html.append(
            f"""
            <div class="card">
              <div class="card-head">
                <span class="rank-pill">Rank #{rank_idx}</span>
                <span class="badge {tier_cls}">{_e(prof["confidence_tier"])} ({prof["checks_passed"]}/{prof["checks_total"]})</span>
              </div>
              <h3>{_e(prof["jurisdiction"])}</h3>
              <div class="meta-line">{_e(prof["status"])} &middot; {_e(prof["demographic"])} &middot; {_e(prof["timeline"])}</div>
              <div class="card-kpis">
                <div><span class="lbl">Opportunity Score</span><strong>{opp_txt}</strong><small>{html.escape(formula_str)}</small></div>
                <div><span class="lbl">Implied Direct Cash</span><strong>{html.escape(outlay_txt)}</strong><small>Cohort: {cohort_fmt} @ {_e(prof["disbursement_monthly"])}</small></div>
              </div>
              <div class="badge-row">
                <span class="badge {sev_cls}">Legal ({_e(prof["state_abbr"])}): {_e(prof["legal_severity"])}</span>
                <span class="badge {arpa_cls}">{_e(prof["replicability_2027"])}</span>
              </div>
            </div>
            """
        )

    def _fmt_macro_cell(p: dict[str, object]) -> str:
        mc = p["macro_launch"]
        if isinstance(mc, dict) and mc.get("unemployment_rate") is not None:
            return (
                f"{_e(mc.get('quarter'))}: Unemp {mc['unemployment_rate']}% / "
                f"CPI {mc['cpi_yoy_inflation']}%"
            )
        return _e(mc.get("quarter") if isinstance(mc, dict) else "N/A")

    def _fmt_admin_cell(p: dict[str, object]) -> str:
        if p["admin_low_usd"] is not None and p["admin_high_usd"] is not None:
            return f"${p['admin_low_usd']:,} &ndash; ${p['admin_high_usd']:,}"
        return '<span class="muted">Not calculable</span>'

    def _fmt_eval_design(p: dict[str, object]) -> str:
        se = p.get("structured_eval")
        if isinstance(se, dict):
            return f"{_e(se.get('study_design'))} &mdash; {_e(se.get('evaluator'))}"
        return '<span class="muted">Not in structured RCT registry</span>'

    matrix_sections: list[tuple[str, list[tuple[str, object]]]] = [
        (
            "A. Program Governance & Lifecycle",
            [
                ("Program Status", lambda p: _e(p["status"])),
                ("Program Era Classification", lambda p: _e(p["era"])),
                ("Target Demographic", lambda p: _e(p["demographic"])),
                ("Published Timeline", lambda p: _e(p["timeline"])),
                (
                    "Parsed Duration (Months)",
                    lambda p: (
                        f"{p['duration_months']} months"
                        if p["duration_months"]
                        else '<span class="muted">Milestone / Open</span>'
                    ),
                ),
                ("Launch-Quarter BLS Macro Context", _fmt_macro_cell),
            ],
        ),
        (
            "B. Capital Allocation, Unit Economics & 2027 Replicability",
            [
                (
                    "Verified Cohort Size",
                    lambda p: f"{p['cohort_size']:,}" if p["cohort_size"] is not None else "N/A",
                ),
                ("Disclosed Monthly Transfer", lambda p: _e(p["disbursement_monthly"])),
                (
                    "Implied Direct Cash Outlay",
                    lambda p: (
                        f"${p['implied_direct_usd']:,}"
                        if p["implied_direct_usd"] is not None
                        else '<span class="muted">Not calculable</span>'
                    ),
                ),
                ("Benchmark Admin Overhead (10%-15%)", _fmt_admin_cell),
                ("2027 Post-ARPA Funding Track", lambda p: _e(p["replicability_2027"])),
                ("Funding Mechanism Detail", lambda p: _e(p["funding_detail"])),
            ],
        ),
        (
            "C. Risk, Legal Preemption & Quantitative Scoring",
            [
                (
                    "State Legal Climate",
                    lambda p: (
                        f"{_e(p['state_abbr'])}: {_e(p['legal_status'])} (Severity: {_e(p['legal_severity'])})"
                    ),
                ),
                (
                    "Tracked State GBI Bills (LegiScan)",
                    lambda p: f"{p['active_bills_count']} active bill(s)",
                ),
                (
                    f"Structural Need Index ({n_pct}% base wt)",
                    lambda p: (
                        (
                            f"<strong>{_format_score(p['need_index'])}/100</strong><br>"
                            f"<small>{_e(p['need_math'])}</small>"
                        )
                        if p["need_index"] is not None
                        else "N/A"
                    ),
                ),
                (
                    f"Launch Viability Score ({v_pct}% base wt)",
                    lambda p: (
                        (
                            f"<strong>{_format_score(p['viability_score'])}/100</strong><br>"
                            f"<small>{_e(p['viability_math'])}</small>"
                        )
                        if p["viability_score"] is not None
                        else "N/A"
                    ),
                ),
                (
                    f"Weighted Decision Score ({weight_summary})",
                    lambda p: (
                        f"<strong>{_format_score(p['opportunity_score'])} / 100</strong>"
                        if p["opportunity_score"] is not None
                        else "N/A"
                    ),
                ),
            ],
        ),
        (
            "D. Operational & Vendor Architecture",
            [
                (
                    "Intake Partner / Platform",
                    lambda p: (
                        f"{_e(p['intake_partner'])} <small>({_e(p['vendor_type_intake'])})</small>"
                    ),
                ),
                ("Disbursement / Payment Rail", lambda p: _e(p["disbursement_partner"])),
                ("Vendor Selection Rationale", lambda p: _e(p["vendor_rationale"])),
                ("Deployment Playbook", lambda p: _e(p["deployment_playbook"], "Not documented")),
            ],
        ),
        (
            "E. Independent Outcomes & Evidence Rigor",
            [
                (
                    "Effectiveness Score",
                    lambda p: (
                        f"<strong>{_format_score(p['effectiveness_score'])} / 100</strong>"
                        if p["effectiveness_score"] is not None
                        else '<span class="muted">Not yet evaluated</span>'
                    ),
                ),
                ("Study Design & Evaluator", _fmt_eval_design),
                (
                    "Standardized Outcome Themes",
                    lambda p: _e(", ".join(p["outcome_themes"]), "None extracted"),
                ),
                (
                    "Published Evaluation Findings",
                    lambda p: _e(p["eval_summary"], "Not yet evaluated"),
                ),
            ],
        ),
    ]

    col_headers = "".join(f"<th>{_e(p['jurisdiction'])}</th>" for p in profiles)
    matrix_rows_html = []
    for sec_title, specs in matrix_sections:
        matrix_rows_html.append(
            f'<tr class="section-row"><td colspan="{len(profiles) + 1}">{html.escape(sec_title)}</td></tr>'
        )
        for label, fn in specs:
            cells = "".join(f"<td>{fn(p)}</td>" for p in profiles)
            matrix_rows_html.append(f"<tr><th>{html.escape(label)}</th>{cells}</tr>")

    scrutiny_rows_html = []
    for p in profiles:
        checks_badges = "".join(
            f'<span class="chk {"chk-pass" if ok else "chk-fail"}">'
            f"{'&#10003;' if ok else '&#10007;'} {html.escape(cname)}</span>"
            for cname, ok in p["checks"].items()
        )
        flags_list = "".join(f"<li>{html.escape(flg)}</li>" for flg in p["risk_flags"])
        scrutiny_rows_html.append(
            f"""
            <tr>
              <td><strong>{_e(p["jurisdiction"])}</strong><br><small>{_e(p["confidence_tier"])} ({p["completeness_pct"]}%)</small></td>
              <td><div class="chk-grid">{checks_badges}</div></td>
              <td><ul class="risk-list">{flags_list}</ul></td>
            </tr>
            """
        )

    citation_rows_html = []
    for p in profiles:
        eval_struct_url = (
            p["structured_eval"].get("report_url")
            if isinstance(p["structured_eval"], dict)
            else None
        )
        best_eval_url = p["eval_link"] or eval_struct_url
        fresh_tag = (
            '<span class="badge badge-green">Current</span>'
            if p["is_fresh"]
            else '<span class="badge badge-red">Stale (&gt;180d)</span>'
        )
        citation_rows_html.append(
            f"""
            <tr>
              <td><strong>{_e(p["jurisdiction"])}</strong></td>
              <td>{_e(p["last_verified_date"])} {fresh_tag}</td>
              <td>{_link(p["source_url"], p["source_url"] or "N/A")}</td>
              <td>{_link(best_eval_url, best_eval_url or "N/A")}</td>
            </tr>
            """
        )

    svg_scores = _svg_score_comparison_chart(profiles)
    svg_capital = _svg_capital_benchmark_chart(profiles)

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GBI Executive Comparative Decision Dossier ({len(profiles)} Pilots)</title>
  <style>
    :root {{
      --navy: #0f172a;
      --slate: #334155;
      --muted: #64748b;
      --border: #cbd5e1;
      --bg: #f8fafc;
      --card: #ffffff;
      --emerald: {active_brand["primary"]};
      --emerald-soft: {active_brand["soft"]};
      --amber: #b45309;
      --amber-soft: #fffbeb;
      --red: #b91c1c;
      --red-soft: #fef2f2;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px;
      background: var(--bg);
      color: var(--navy);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
      line-height: 1.5;
      font-size: 13.5px;
    }}
    .wrap {{ max-width: 1180px; margin: 0 auto; }}
    .masthead {{
      background: {active_brand["gradient"]};
      color: #ffffff;
      padding: 26px 32px;
      border-radius: 12px;
      margin-bottom: 20px;
    }}
    .masthead-top {{
      display: flex;
      align-items: center;
      gap: 18px;
      margin-bottom: 12px;
    }}
    .brand-logo {{
      width: 58px;
      height: 58px;
      object-fit: contain;
      border-radius: 10px;
      background: rgba(255,255,255,0.96);
      padding: 4px;
      flex-shrink: 0;
    }}
    .masthead .eyebrow {{
      text-transform: uppercase;
      letter-spacing: 0.08em;
      font-size: 11px;
      font-weight: 700;
      color: {active_brand["eyebrow"]};
      margin-bottom: 4px;
    }}
    .masthead h1 {{ margin: 0 0 8px 0; font-size: 24px; line-height: 1.25; }}
    .masthead .sub {{ color: #e2e8f0; margin: 0 0 14px 0; font-size: 13.5px; }}
    .meta-strip {{
      display: flex;
      flex-wrap: wrap;
      gap: 14px;
      font-size: 11.5px;
      color: #cbd5e1;
      border-top: 1px solid rgba(255,255,255,0.18);
      padding-top: 12px;
    }}
    .attestation {{
      background: #ffffff;
      border-left: 4px solid var(--emerald);
      border-top: 1px solid var(--border);
      border-right: 1px solid var(--border);
      border-bottom: 1px solid var(--border);
      border-radius: 8px;
      padding: 12px 16px;
      margin-bottom: 20px;
      font-size: 12.5px;
      color: var(--slate);
    }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(195px, 1fr));
      gap: 12px;
      margin-bottom: 22px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px 16px;
    }}
    .kpi .k-lbl {{ font-size: 11px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); font-weight: 700; }}
    .kpi .k-val {{ font-size: 22px; font-weight: 800; color: var(--navy); margin-top: 4px; }}
    .kpi .k-sub {{ font-size: 11.5px; color: var(--muted); margin-top: 2px; }}
    h2 {{
      font-size: 16.5px;
      color: var(--navy);
      border-bottom: 2px solid var(--emerald);
      padding-bottom: 6px;
      margin: 26px 0 14px 0;
    }}
    .cards {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(260px, 1fr));
      gap: 14px;
      margin-bottom: 18px;
    }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 16px;
      page-break-inside: avoid;
    }}
    .card-head {{ display: flex; justify-content: space-between; align-items: center; gap: 8px; margin-bottom: 8px; }}
    .rank-pill {{ background: #0f172a; color: #fff; font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 999px; }}
    .card h3 {{ margin: 0 0 4px 0; font-size: 15px; }}
    .meta-line {{ font-size: 12px; color: var(--muted); margin-bottom: 12px; }}
    .card-kpis {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; border-top: 1px solid #e2e8f0; border-bottom: 1px solid #e2e8f0; padding: 10px 0; margin-bottom: 10px; }}
    .card-kpis .lbl {{ display: block; font-size: 10.5px; text-transform: uppercase; color: var(--muted); font-weight: 700; }}
    .card-kpis strong {{ display: block; font-size: 14px; color: var(--navy); margin-top: 2px; }}
    .card-kpis small {{ display: block; font-size: 10.5px; color: var(--muted); margin-top: 2px; }}
    .badge-row {{ display: flex; flex-wrap: wrap; gap: 6px; }}
    .badge {{ display: inline-block; font-size: 11px; font-weight: 700; padding: 3px 8px; border-radius: 6px; }}
    .badge-green {{ background: var(--emerald-soft); color: #065f46; border: 1px solid #a7f3d0; }}
    .badge-amber {{ background: var(--amber-soft); color: #92400e; border: 1px solid #fde68a; }}
    .badge-red {{ background: var(--red-soft); color: #991b1b; border: 1px solid #fecaca; }}
    .badge-slate {{ background: #f1f5f9; color: #334155; border: 1px solid #cbd5e1; }}
    .chart-box {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 10px;
      padding: 14px;
      margin-bottom: 16px;
      page-break-inside: avoid;
    }}
    table {{
      width: 100%;
      border-collapse: collapse;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 8px;
      overflow: hidden;
      margin-bottom: 18px;
      font-size: 12.5px;
    }}
    th, td {{
      border: 1px solid #e2e8f0;
      padding: 9px 11px;
      text-align: left;
      vertical-align: top;
      word-break: break-word;
    }}
    thead th {{ background: #0f172a; color: #ffffff; font-weight: 700; font-size: 12px; }}
    tbody th {{ background: #f8fafc; color: #1e293b; width: 210px; font-weight: 700; }}
    tr.section-row td {{ background: #e6f4f1; color: #065f46; font-weight: 800; font-size: 12px; text-transform: uppercase; letter-spacing: 0.04em; }}
    .muted {{ color: var(--muted); font-style: italic; }}
    .chk-grid {{ display: flex; flex-wrap: wrap; gap: 5px; }}
    .chk {{ font-size: 11px; padding: 2px 7px; border-radius: 5px; font-weight: 600; }}
    .chk-pass {{ background: var(--emerald-soft); color: #065f46; }}
    .chk-fail {{ background: var(--red-soft); color: #991b1b; }}
    .risk-list {{ margin: 0; padding-left: 16px; }}
    .risk-list li {{ margin-bottom: 4px; }}
    a {{ color: #0f6b58; text-decoration: none; font-weight: 600; }}
    a:hover {{ text-decoration: underline; }}
    .footer {{
      margin-top: 26px;
      padding-top: 14px;
      border-top: 1px solid var(--border);
      font-size: 11.5px;
      color: var(--muted);
    }}
    @media print {{
      body {{ background: #ffffff; padding: 0; font-size: 11.5px; }}
      .masthead {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
      .section-row td, thead th, .badge, .chk {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }}
      .page-break {{ page-break-before: always; }}
    }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="masthead">
      <div class="masthead-top">
        <img class="brand-logo" src="{active_brand["logo_uri"]}" alt="{html.escape(active_brand["org_name"])} Logo" />
        <div>
          <div class="eyebrow">{html.escape(active_brand["org_name"])} &middot; Institutional Decision Dossier</div>
          <h1>Executive Comparative Decision Analysis ({len(profiles)} Selected Jurisdictions)</h1>
          <p class="sub">{html.escape(active_brand["subtitle"])}{f" &middot; Prepared for {html.escape(active_brand['prepared_for'])}" if active_brand["prepared_for"] else ""}</p>
        </div>
      </div>
      <div class="meta-strip">
        <span><strong>Generated:</strong> {generated_utc}</span>
        <span><strong>Scoring Model:</strong> {html.escape(weight_summary)}</span>
        <span><strong>Latest Dataset Verification:</strong> {_e(latest_verified_date)}</span>
        <span><strong>Macro Reference (BLS):</strong> {html.escape(latest_macro_txt)}</span>
        <span><strong>Top Ranked:</strong> {_e(top_rec["jurisdiction"])} ({top_opp_str})</span>
      </div>
    </header>

    <div class="attestation">
      <strong>Bank-Level Data Scrutiny &amp; Zero-Interpolation Attestation:</strong> Every quantitative score, capital figure, legal risk tier, and evaluation metric in this dossier is computed deterministically from verified institutional records (official municipal/state portals, U.S. Census ACS 5-Year, U.S. BLS LNS14000000 &amp; CUSR0000SA0, LegiScan LLC CC BY 4.0, Stanford Basic Income Lab, UPenn CGIR, NBER, and published RCT reports). Undisclosed vendors, missing payment cadences, and unmeasured metrics are explicitly flagged as <em>Not Disclosed</em> or <em>Not calculable</em>&mdash;never interpolated or estimated.
    </div>

    <section class="kpi-grid">
      <div class="kpi"><div class="k-lbl">Jurisdictions Compared</div><div class="k-val">{len(profiles)}</div><div class="k-sub">Deterministic side-by-side cohort</div></div>
      <div class="kpi"><div class="k-lbl">Combined Verified Cohort</div><div class="k-val">{total_cohort:,}</div><div class="k-sub">Direct recipient households / individuals</div></div>
      <div class="kpi"><div class="k-lbl">Implied Direct Cash Outlay</div><div class="k-val">{html.escape(total_outlay_str)}</div><div class="k-sub">{len(calc_outlays)} of {len(profiles)} calculable from disclosed terms</div></div>
      <div class="kpi"><div class="k-lbl">Avg Decision Score</div><div class="k-val">{html.escape(avg_opp_str)}</div><div class="k-sub">{html.escape(weight_summary)}</div></div>
      <div class="kpi"><div class="k-lbl">Avg Provenance Completeness</div><div class="k-val">{avg_prov_pct}%</div><div class="k-sub">6-point institutional audit rubric</div></div>
    </section>

    <h2>1. Executive Decision Scorecards (Ranked by Composite Opportunity &amp; Provenance)</h2>
    <div class="cards">
      {"".join(cards_html)}
    </div>

    <h2>2. Quantitative Visual Benchmarking</h2>
    <div class="chart-box">{svg_scores}</div>
    <div class="chart-box">{svg_capital}</div>

    <h2 class="page-break">3. Full Institutional Comparison Matrix (5 Audit Dimensions)</h2>
    <table>
      <thead>
        <tr>
          <th>Evaluation Dimension</th>
          {col_headers}
        </tr>
      </thead>
      <tbody>
        {"".join(matrix_rows_html)}
      </tbody>
    </table>

    <h2 class="page-break">4. Bank-Level Data Scrutiny, Audit Checklist &amp; Risk Register</h2>
    <table>
      <thead>
        <tr>
          <th style="width: 22%;">Jurisdiction &amp; Confidence Tier</th>
          <th style="width: 38%;">6-Point Provenance &amp; Disclosure Audit</th>
          <th style="width: 40%;">Material Risk Flags &amp; Underwriting Caveats</th>
        </tr>
      </thead>
      <tbody>
        {"".join(scrutiny_rows_html)}
      </tbody>
    </table>

    <h2>5. Primary Source Ledger &amp; Audit Citations</h2>
    <table>
      <thead>
        <tr>
          <th style="width: 22%;">Jurisdiction</th>
          <th style="width: 16%;">Last Verified</th>
          <th style="width: 31%;">Primary Institutional Source</th>
          <th style="width: 31%;">Official Evaluation / Research Report</th>
        </tr>
      </thead>
      <tbody>
        {"".join(citation_rows_html)}
      </tbody>
    </table>

    <footer class="footer">
      <strong>Governance &amp; Attribution:</strong> Generated by the GBI Strategic Partnership &amp; Evaluation Engine (<code>redaxelnos/gbi</code>). Federal &amp; public data attributions: U.S. Census Bureau ACS 5-Year API; U.S. Bureau of Labor Statistics (LNS14000000 &amp; CUSR0000SA0); HUD ArcGIS FeatureServers (QCT/OZ) &amp; HUD User FMR/IL API; CDC PLACES (2025); State legislative tracking powered by LegiScan LLC under Creative Commons Attribution 4.0 International (CC BY 4.0). Treasury ARPA SLFRF expenditure authority expired December 31, 2026; 2027 public replication requires TANF NRST, state appropriations, permanent local general funds, or private philanthropy.
    </footer>
  </div>
</body>
</html>
"""


def build_blueprint_html(
    bp: dict,
    legal_risk_data: dict,
    brand: dict[str, str] | None = None,
) -> str:
    """Serialize a Tab 4 Prospective County Blueprint into a bank-grade standalone HTML dossier."""
    generated_utc = datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%d %H:%M UTC")
    active_brand = brand or build_brand_profile()

    def _e(val: object, fallback: str = "Not reported") -> str:
        if val is None or (isinstance(val, str) and not val.strip()):
            return html.escape(fallback)
        return html.escape(str(val).strip())

    sev_cls = {"CRITICAL": "badge-red", "ELEVATED": "badge-amber", "LOW": "badge-green"}.get(
        str(bp.get("legal_severity", "LOW")), "badge-slate"
    )
    crow = bp.get("county_row")
    baseline_rows = ""
    if isinstance(crow, dict):
        baseline_specs = [
            ("County FIPS", crow.get("FIPS"), "U.S. Census Bureau"),
            (
                "Population",
                f"{int(crow['Population']):,}" if pd.notna(crow.get("Population")) else None,
                "U.S. Census ACS 5-Year",
            ),
            (
                "Median Household Income",
                f"${float(crow['Median_Household_Income']):,.0f}"
                if pd.notna(crow.get("Median_Household_Income"))
                else None,
                "U.S. Census ACS 5-Year",
            ),
            (
                "Median Gross Rent",
                f"${float(crow['Median_Gross_Rent']):,.0f}/mo"
                if pd.notna(crow.get("Median_Gross_Rent"))
                else None,
                "U.S. Census ACS 5-Year",
            ),
            (
                "Child Poverty Rate (<18)",
                f"{float(crow['Child_Poverty_Rate_Pct']):.1f}%"
                if pd.notna(crow.get("Child_Poverty_Rate_Pct"))
                else None,
                "U.S. Census ACS S1701",
            ),
            (
                "Severe Rent Burden (>=50%)",
                f"{float(crow['Severe_Rent_Burden_50Plus_Pct']):.1f}%"
                if pd.notna(crow.get("Severe_Rent_Burden_50Plus_Pct"))
                else None,
                "U.S. Census ACS B25070",
            ),
            (
                "HUD QCT / Opportunity Zones",
                f"{int(crow['QCT_Tract_Count'])} QCT / {int(crow['OZ_Tract_Count'])} OZ"
                if pd.notna(crow.get("QCT_Tract_Count"))
                else None,
                "HUD ArcGIS FeatureServer",
            ),
            (
                "HUD 2-Bedroom Fair Market Rent",
                f"${float(crow['HUD_FMR_2BR']):,.0f}/mo"
                if pd.notna(crow.get("HUD_FMR_2BR"))
                else None,
                "HUD User FMR API",
            ),
            (
                "HUD 50% AMI Limit (4-Person)",
                f"${float(crow['HUD_IL50_4Person']):,.0f}"
                if pd.notna(crow.get("HUD_IL50_4Person"))
                else None,
                "HUD User Income Limits API",
            ),
            (
                "CDC Adults Uninsured (18-64)",
                f"{float(crow['CDC_Uninsured_18_64_Pct']):.1f}%"
                if pd.notna(crow.get("CDC_Uninsured_18_64_Pct"))
                else None,
                "CDC PLACES 2025",
            ),
            (
                "CDC Frequent Mental Distress",
                f"{float(crow['CDC_Mental_Distress_Pct']):.1f}%"
                if pd.notna(crow.get("CDC_Mental_Distress_Pct"))
                else None,
                "CDC PLACES 2025",
            ),
        ]
        baseline_rows = "".join(
            f"<tr><th>{html.escape(lbl)}</th><td>{_e(val)}</td><td>{html.escape(src)}</td></tr>"
            for lbl, val, src in baseline_specs
        )

    baseline_section = ""
    if baseline_rows:
        baseline_section = (
            "<h2>1. Verified Federal &amp; Health Baseline</h2>"
            "<table><thead><tr><th>Indicator</th><th>Value</th><th>Source</th></tr></thead>"
            f"<tbody>{baseline_rows}</tbody></table>"
        )

    prec_rows = []
    for p in bp.get("precedents", []):
        rep_u = p.get("eval_link") or p.get("source_url")
        rep_html = (
            f'<a href="{html.escape(str(rep_u), quote=True)}" target="_blank" '
            f'rel="noopener noreferrer">{html.escape(str(rep_u))}</a>'
            if _is_safe_http_url(rep_u)
            else "Not linked"
        )
        cohort_disp = f"{p['cohort_size']:,}" if p["cohort_size"] is not None else "N/A"
        prec_rows.append(
            f"<tr><td><strong>{_e(p['jurisdiction'])}</strong><br>"
            f"<small>Match: {p['match_score']:.0f}/100</small></td>"
            f"<td>{_e(p['status'])} &middot; {_e(p['funding_category'])}<br>"
            f"Cohort: {cohort_disp} @ {_e(p['disbursement_monthly'])}</td>"
            f"<td>Intake: {_e(p['intake_partner'])}<br>Rail: {_e(p['disbursement_partner'])}</td>"
            f"<td>{_e(p.get('eval_summary'), 'Not yet evaluated')}<br>"
            f"<small>{rep_html}</small></td></tr>"
        )

    waivers_html = "".join(f"<li>{html.escape(w)}</li>" for w in bp.get("waiver_checklist", []))
    bills_html = ""
    if bp.get("active_bills"):
        b_items = []
        for bill in bp["active_bills"][:8]:
            b_u = bill.get("url")
            b_num = _e(bill.get("bill_number"), "Bill")
            b_link = (
                f'<a href="{html.escape(str(b_u), quote=True)}" target="_blank" '
                f'rel="noopener noreferrer">{b_num}</a>'
                if _is_safe_http_url(b_u)
                else b_num
            )
            b_items.append(
                f"<li><strong>{b_link}:</strong> {_e(bill.get('title'), '')} "
                f"<em>({_e(bill.get('last_action'), '')}, {_e(bill.get('last_action_date'), '')})</em></li>"
            )
        bills_html = f"<h3>Tracked State Legislation (LegiScan LLC, CC BY 4.0)</h3><ul>{''.join(b_items)}</ul>"

    attr = (legal_risk_data or {}).get("attribution") or {}
    provider = _e(attr.get("provider"), "LegiScan LLC")
    license_name = _e(attr.get("license"), "CC BY 4.0")

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>GBI Program Architecture Blueprint: {_e(bp["target_name"])}</title>
  <style>
    body {{ margin: 0; padding: 28px; background: #f8fafc; color: #0f172a; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; font-size: 13.5px; line-height: 1.5; }}
    .wrap {{ max-width: 1060px; margin: 0 auto; }}
    .masthead {{ background: {active_brand["gradient"]}; color: #fff; padding: 26px 30px; border-radius: 12px; margin-bottom: 20px; }}
    .masthead-top {{ display: flex; align-items: center; gap: 16px; }}
    .brand-logo {{ width: 54px; height: 54px; object-fit: contain; border-radius: 10px; background: rgba(255,255,255,0.96); padding: 4px; flex-shrink: 0; }}
    .masthead h1 {{ margin: 0 0 4px 0; font-size: 22px; }}
    .kpi-grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(195px, 1fr)); gap: 12px; margin-bottom: 20px; }}
    .kpi {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px; }}
    .kpi .lbl {{ font-size: 11px; text-transform: uppercase; color: #64748b; font-weight: 700; }}
    .kpi .val {{ font-size: 20px; font-weight: 800; margin-top: 4px; }}
    h2 {{ font-size: 16px; border-bottom: 2px solid #0f6b58; padding-bottom: 5px; margin: 22px 0 12px 0; }}
    table {{ width: 100%; border-collapse: collapse; background: #fff; border: 1px solid #cbd5e1; margin-bottom: 18px; font-size: 12.5px; }}
    th, td {{ border: 1px solid #e2e8f0; padding: 8px 10px; text-align: left; vertical-align: top; }}
    thead th {{ background: #0f172a; color: #fff; }}
    tbody th {{ background: #f8fafc; width: 250px; }}
    .badge {{ display: inline-block; padding: 3px 8px; border-radius: 6px; font-size: 11px; font-weight: 700; }}
    .badge-green {{ background: #ecfdf5; color: #065f46; }}
    .badge-amber {{ background: #fffbeb; color: #92400e; }}
    .badge-red {{ background: #fef2f2; color: #991b1b; }}
    .badge-slate {{ background: #f1f5f9; color: #334155; }}
    .box {{ background: #fff; border: 1px solid #cbd5e1; border-radius: 10px; padding: 14px 18px; margin-bottom: 16px; }}
    a {{ color: #0f6b58; font-weight: 600; text-decoration: none; }}
    @media print {{ body {{ background: #fff; padding: 0; }} .masthead, thead th, .badge {{ -webkit-print-color-adjust: exact; print-color-adjust: exact; }} }}
  </style>
</head>
<body>
  <div class="wrap">
    <header class="masthead">
      <div class="masthead-top">
        <img class="brand-logo" src="{active_brand["logo_uri"]}" alt="{html.escape(active_brand["org_name"])} Logo" />
        <div>
          <div style="font-size:11px;text-transform:uppercase;letter-spacing:.08em;color:{active_brand["eyebrow"]};font-weight:700;">{html.escape(active_brand["org_name"])} &middot; 2027 Post-ARPA Program Blueprint</div>
          <h1>{_e(bp["target_name"])}</h1>
          <div style="color:#e2e8f0;font-size:13px;">Generated: {generated_utc} &middot; Target Cohort: {_e(bp["target_demographic"])} &middot; Pathway: {_e(bp["desired_funding"])}{f" &middot; Prepared for {html.escape(active_brand['prepared_for'])}" if active_brand["prepared_for"] else ""}</div>
        </div>
      </div>
    </header>
    <div class="kpi-grid">
      <div class="kpi"><div class="lbl">Direct Cash (100%)</div><div class="val">${bp["direct_transfer_usd"]:,}</div><div>{bp["cohort_size"]:,} recipients &times; ${bp["monthly_payment"]:,}/mo &times; {bp["duration_months"]}m</div></div>
      <div class="kpi"><div class="lbl">Est. Admin &amp; Tech (10&ndash;15%)</div><div class="val">${bp["admin_low_usd"]:,} &ndash; ${bp["admin_high_usd"]:,}</div><div>Compliance SaaS, rails &amp; eval</div></div>
      <div class="kpi"><div class="lbl">Total Capital Required</div><div class="val">${bp["total_low_usd"]:,} &ndash; ${bp["total_high_usd"]:,}</div><div>Deterministic capital envelope</div></div>
      <div class="kpi"><div class="lbl">State Legal Climate ({_e(bp["state_abbr"])})</div><div class="val"><span class="badge {sev_cls}">{_e(bp["legal_severity"])}</span></div><div>{_e(bp["legal_status"])}</div></div>
    </div>
    {baseline_section}
    <h2>2. Legal Wrapper, Technology Stack &amp; Waiver Guardrails</h2>
    <div class="box">
      <p><strong>Statutory Assessment:</strong> {_e(bp["legal_note"])}</p>
      <p><strong>Recommended Funding Wrapper:</strong> {_e(bp["recommended_wrapper"])}</p>
      <p><strong>Intake &amp; Compliance Layer:</strong> {_e(bp["intake_arch"])}</p>
      <p><strong>Disbursement Rail:</strong> {_e(bp["disbursement_arch"])}</p>
      {bills_html}
      <h3>Pre-Launch Benefits-Cliff &amp; Public Waiver Checklist</h3>
      <ul>{waivers_html}</ul>
    </div>
    <h2>3. Closest Verified Precedent Pilots</h2>
    <table>
      <thead><tr><th>Jurisdiction</th><th>Parameters</th><th>Verified Stack</th><th>Evaluation &amp; Source</th></tr></thead>
      <tbody>{"".join(prec_rows)}</tbody>
    </table>
    <div style="font-size:11.5px;color:#64748b;border-top:1px solid #cbd5e1;padding-top:12px;">
      Data Attribution: U.S. Census Bureau ACS 5-Year API; U.S. BLS; HUD ArcGIS (QCT/OZ) &amp; HUD User FMR/IL API; CDC PLACES (2025); Legislative tracking via {provider} under {license_name}.
    </div>
  </div>
</body>
</html>
"""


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
        # Log-clamped scaling keeps modern 100-5,000 cohorts legible even with mega-scale records
        capped_cohort = map_df["Cohort_Size"].fillna(50).clip(lower=25, upper=10_000)
        map_df["Visual_Size"] = np.log1p(capped_cohort)
        size_col = "Visual_Size"
        color_col = "Cohort_Size"
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 28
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
    matrix_df["Bubble_Size"] = np.log1p(
        matrix_df["Cohort_Size"].fillna(100).clip(lower=25, upper=10_000)
    )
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


def build_economic_context_figure(
    economic_context: dict | None,
    x_start: str = "2018-01-01",
    x_end: str = "2027-12-31",
) -> go.Figure:
    """Build a dedicated, x-axis-aligned BLS Unemployment & CPI-U Inflation chart."""
    econ_series = economic_context.get("series", []) if isinstance(economic_context, dict) else []
    policy_markers = (
        economic_context.get("policy_markers", []) if isinstance(economic_context, dict) else []
    )
    if not econ_series:
        return build_empty_figure(
            "U.S. Macroeconomic Context (BLS)",
            message="No BLS series available in data/economic_context.json.",
        )

    dates = [pt["date"] for pt in econ_series]
    quarters = [pt.get("quarter", pt["date"]) for pt in econ_series]
    unemployment_vals = [pt["unemployment_rate"] for pt in econ_series]
    cpi_vals = [pt["cpi_yoy_inflation"] for pt in econ_series]

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            name="U.S. Unemployment Rate (%)",
            mode="lines+markers",
            x=dates,
            y=unemployment_vals,
            text=quarters,
            line={"color": ACCESSIBLE_CHART_PALETTE[0], "width": 2.75, "dash": "solid"},
            marker={"color": ACCESSIBLE_CHART_PALETTE[0], "symbol": "circle", "size": 6},
            hovertemplate=(
                "<b>U.S. Unemployment Rate</b><br>"
                "Quarter: %{text}<br>"
                "Rate: %{y:.1f}%<br>"
                "Source: BLS LNS14000000<extra></extra>"
            ),
        )
    )
    fig.add_trace(
        go.Scatter(
            name="CPI-U Inflation YoY (%)",
            mode="lines+markers",
            x=dates,
            y=cpi_vals,
            text=quarters,
            line={"color": ACCESSIBLE_CHART_PALETTE[1], "width": 2.75, "dash": "dash"},
            marker={"color": ACCESSIBLE_CHART_PALETTE[1], "symbol": "square", "size": 6},
            hovertemplate=(
                "<b>CPI-U Inflation (YoY)</b><br>"
                "Quarter: %{text}<br>"
                "Rate: %{y:.1f}%<br>"
                "Source: BLS CUSR0000SA0<extra></extra>"
            ),
        )
    )

    markers_to_plot = list(policy_markers)
    if not any("2026-12" in str(m.get("date", "")) for m in markers_to_plot):
        markers_to_plot.append(
            {
                "date": "2026-12-31",
                "label": "ARPA Expenditure Cutoff",
                "short_label": "ARPA Cutoff (Dec 2026)",
            }
        )

    for idx, marker in enumerate(markers_to_plot):
        m_date = marker["date"]
        m_label = marker.get("short_label") or marker["label"]
        fig.add_shape(
            type="line",
            x0=m_date,
            x1=m_date,
            y0=0,
            y1=1,
            xref="x",
            yref="paper",
            line={"color": ACCESSIBLE_CHART_PALETTE[6], "width": 1.5, "dash": "dot"},
        )
        fig.add_annotation(
            x=m_date,
            y=1.02,
            xref="x",
            yref="paper",
            text=m_label,
            showarrow=False,
            yanchor="bottom",
            xanchor="right" if idx in (0, len(markers_to_plot) - 1) else "left",
            xshift=-4 if idx in (0, len(markers_to_plot) - 1) else 4,
            font={"size": 10, "color": ACCESSIBLE_CHART_PALETTE[6]},
            bgcolor="rgba(255,255,255,0.92)",
            borderpad=2,
        )

    fig.update_layout(
        title={
            "text": "U.S. Macroeconomic Context: BLS Unemployment (LNS14000000) & CPI-U Inflation (CUSR0000SA0)",
            "font": {"size": 13.5, "color": UI_COLORS["dark"]},
            "y": 0.96,
        },
        height=290,
        margin={"r": 20, "t": 58, "l": 20, "b": 42},
        xaxis={
            "type": "date",
            "range": [x_start, x_end],
            "dtick": "M12",
            "tickformat": "%Y",
            "gridcolor": "#dee2e6",
            "automargin": True,
        },
        yaxis={
            "title": "Rate (%)",
            "ticksuffix": "%",
            "rangemode": "tozero",
            "gridcolor": "#dee2e6",
            "automargin": True,
        },
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.18,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return fig


def build_comparison_scores_figure(profiles: list[dict[str, object]]) -> go.Figure:
    """Interactive grouped bar chart for the Executive Side-by-Side Comparison modal."""
    if not profiles:
        return build_empty_figure("Executive Score Comparison")
    fig = go.Figure()
    names = [str(p["jurisdiction"]) for p in profiles]
    series_defs = [
        ("Structural Need", "need_index", ACCESSIBLE_CHART_PALETTE[0]),
        ("Launch Viability", "viability_score", ACCESSIBLE_CHART_PALETTE[2]),
        ("Opportunity Score", "opportunity_score", ACCESSIBLE_CHART_PALETTE[4]),
        ("Effectiveness Score", "effectiveness_score", ACCESSIBLE_CHART_PALETTE[1]),
    ]
    for lbl, key, color in series_defs:
        vals = [p[key] if p[key] is not None else 0 for p in profiles]
        texts = [_format_score(p[key]) if p[key] is not None else "N/A" for p in profiles]
        fig.add_trace(
            go.Bar(
                name=lbl,
                x=names,
                y=vals,
                text=texts,
                textposition="outside",
                marker_color=color,
            )
        )
    fig.update_layout(
        barmode="group",
        height=310,
        title={
            "text": "Multi-Dimension Executive Score Benchmark (0\u2013100)",
            "font": {"size": 13.5},
        },
        yaxis={"range": [0, 112], "title": "Score"},
        margin={"r": 16, "t": 44, "l": 16, "b": 48},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    return fig


def build_pilot_timeline_figure(
    filtered_df: pd.DataFrame,
    show_economic_context: bool = False,
    economic_context: dict | None = None,
) -> go.Figure:
    if filtered_df is None or filtered_df.empty:
        return build_empty_figure("Pilot Timelines (2018\u20132027)")

    ordered_df = filtered_df.copy()
    ordered_df["_sort_start"] = pd.to_datetime(ordered_df["Timeline_Start"], errors="coerce")
    valid_years = ordered_df["Launch_Year"].dropna()
    min_yr = int(valid_years.min()) if not valid_years.empty else 2018
    tl_x_start = f"{min(2018, min_yr)}-01-01"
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
                "range": [tl_x_start, "2027-12-31"],
                "dtick": "M12",
                "tickformat": "%Y",
                "gridcolor": "#dee2e6",
                "showticklabels": False,
            },
            xaxis2={
                "type": "date",
                "range": [tl_x_start, "2027-12-31"],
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
            "range": [tl_x_start, "2027-12-31"],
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


def build_partner_bar_chart(
    filtered_df: pd.DataFrame,
    layer: str,
    software_only: bool = False,
) -> tuple[go.Figure, pd.DataFrame, int]:
    cfg = PARTNER_LAYER_CONFIG[layer]
    base_valid = filtered_df[
        filtered_df[layer].notna()
        & (~filtered_df[layer].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    undisclosed_count = len(filtered_df) - len(base_valid)
    valid_df = base_valid
    if software_only and layer == "Intake_Partner" and "Vendor_Type_Intake" in valid_df.columns:
        valid_df = valid_df[valid_df["Vendor_Type_Intake"] == "Software / Transfer Platform"]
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
        return (
            build_empty_figure(cfg["title"], empty_msg),
            pd.DataFrame(columns=[layer, "Program Count"]),
            undisclosed_count,
        )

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
    return (
        fig,
        partner_counts.sort_values(by=["Program Count", layer], ascending=[False, True]),
        undisclosed_count,
    )


def _extract_selected_jurisdiction(event, allowed: set[str]) -> str | None:
    """Safely extract a Jurisdiction string from a Streamlit Plotly selection event."""
    if not event:
        return None
    selection = getattr(event, "selection", None)
    if selection is None and isinstance(event, dict):
        selection = event.get("selection")
    if not selection:
        return None
    points = (
        selection.get("points", [])
        if isinstance(selection, dict)
        else getattr(selection, "points", [])
    )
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
# 2B. Live County Screener, Blueprint Engine & Reanalysis Helpers
# ---------------------------------------------------------
def load_county_candidates(csv_path: str = COUNTY_CANDIDATES_FILENAME) -> pd.DataFrame:
    """Load automated nationwide county candidate scores from CSV (safe empty fallback)."""
    if not csv_path or not os.path.exists(csv_path):
        return pd.DataFrame()
    try:
        cdf = pd.read_csv(csv_path, dtype={"FIPS": str, "State_FIPS": str})
    except (OSError, pd.errors.EmptyDataError, ValueError):
        return pd.DataFrame()

    if cdf.empty or "FIPS" not in cdf.columns:
        return pd.DataFrame()

    cdf["FIPS"] = cdf["FIPS"].astype(str).str.strip().str.zfill(5)
    numeric_cols = [
        "Population",
        "Median_Household_Income",
        "Median_Gross_Rent",
        "Poverty_Rate_Pct",
        "Child_Poverty_Rate_Pct",
        "Rent_Burden_30Plus_Pct",
        "Severe_Rent_Burden_50Plus_Pct",
        "Annual_Rent_To_Income_Pct",
        "Unemployment_Rate_Pct",
        "QCT_Tract_Count",
        "OZ_Tract_Count",
        "Distressed_Tract_Density_Per_100k",
        "CDC_Uninsured_18_64_Pct",
        "CDC_Mental_Distress_Pct",
        "CDC_Depression_Pct",
        "HUD_FMR_1BR",
        "HUD_FMR_2BR",
        "HUD_AMI_Median",
        "HUD_IL50_4Person",
        "HUD_IL30_4Person",
        "Computed_Need_Index",
        "Computed_Viability_Score",
        "Computed_Opportunity_Score",
        "State_Active_GBI_Bills",
        "ACS_Vintage",
    ]
    for col in numeric_cols:
        if col in cdf.columns:
            cdf[col] = pd.to_numeric(cdf[col], errors="coerce")
        else:
            cdf[col] = np.nan

    for str_col, default_val in (
        ("County_Name", "Unknown County"),
        ("State_Abbr", ""),
        ("State_Legal_Status", "Neutral / No Known Ban"),
        (
            "Recommended_Funding_Wrapper",
            "Public Municipal / County General Fund or Public-Private Mix",
        ),
    ):
        if str_col not in cdf.columns:
            cdf[str_col] = default_val
        else:
            cdf[str_col] = cdf[str_col].fillna(default_val).astype(str)

    return cdf


def load_state_legal_risk(json_path: str = STATE_LEGAL_RISK_FILENAME) -> dict:
    """Load state legal/preemption risk JSON (falls back to verified statutory baseline)."""
    fallback = {
        "last_refreshed_utc": None,
        "legiscan_enabled": False,
        "legiscan_status": "fallback",
        "attribution": {
            "provider": "LegiScan LLC",
            "license": "Creative Commons Attribution 4.0 International (CC BY 4.0)",
            "url": "https://legiscan.com/",
        },
        "states": BASELINE_STATE_LEGAL_RISK,
    }
    if not json_path or not os.path.exists(json_path):
        return fallback
    try:
        with open(json_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        if isinstance(payload, dict) and isinstance(payload.get("states"), dict):
            return payload
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        pass
    return fallback


def load_pilot_sync_report(json_path: str = PILOT_SYNC_REPORT_FILENAME) -> dict:
    """Load monthly Stanford BIL upstream watch & pilot lifecycle audit report."""
    if not json_path or not os.path.exists(json_path):
        return {}
    try:
        with open(json_path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return {}


def load_pilot_evaluations(json_path: str = PILOT_EVALUATIONS_FILENAME) -> list[dict]:
    """Load normalized structured pilot evaluation evidence records."""
    if not json_path or not os.path.exists(json_path):
        return []
    try:
        with open(json_path, encoding="utf-8") as fh:
            payload = json.load(fh)
        evals = payload.get("evaluations", []) if isinstance(payload, dict) else []
        return [e for e in evals if isinstance(e, dict) and e.get("jurisdiction")]
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return []


def apply_optional_cdc_health_weighting(
    county_df: pd.DataFrame,
    include_cdc_in_need: bool = False,
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
) -> pd.DataFrame:
    """Return county DataFrame with active Need & Opportunity scores (optional 15% CDC PLACES blend)."""
    if county_df.empty:
        return county_df.copy()

    out = county_df.copy()
    has_cdc = (
        out["CDC_Uninsured_18_64_Pct"].notna().any() or out["CDC_Mental_Distress_Pct"].notna().any()
    )
    if include_cdc_in_need and has_cdc:
        unins_pct = out["CDC_Uninsured_18_64_Pct"].rank(pct=True, na_option="bottom") * 100.0
        mhlth_pct = out["CDC_Mental_Distress_Pct"].rank(pct=True, na_option="bottom") * 100.0
        cdc_composite = (unins_pct * 0.5) + (mhlth_pct * 0.5)
        out["Active_Need_Index"] = (
            (out["Computed_Need_Index"].fillna(50.0) * 0.85) + (cdc_composite * 0.15)
        ).round(1)
    else:
        out["Active_Need_Index"] = out["Computed_Need_Index"].round(1)

    v_w = max(0, min(100, int(viability_weight_pct))) / 100.0
    n_w = 1.0 - v_w
    out["Active_Opportunity_Score"] = (
        (out["Computed_Viability_Score"].fillna(0.0) * v_w)
        + (out["Active_Need_Index"].fillna(0.0) * n_w)
    ).round(1)
    return out


def build_existing_pilot_county_tokens(programs_df: pd.DataFrame) -> set[tuple[str, str]]:
    """Extract (normalized_name_fragment, state_abbr) pairs from existing verified pilots."""
    tokens: set[tuple[str, str]] = set()
    for raw in programs_df["Jurisdiction"].dropna().astype(str):
        m = re.match(r"^([^,(]+),\s*([A-Z]{2})\b", raw.strip())
        if m:
            loc = m.group(1).strip().lower()
            st_abbr = m.group(2).strip().upper()
            loc_clean = re.sub(r"\s+county$", "", loc).strip()
            tokens.add((loc_clean, st_abbr))
    return tokens


def flag_existing_pilot_overlap(county_df: pd.DataFrame, programs_df: pd.DataFrame) -> pd.Series:
    """Flag counties that match a verified pilot's county/city name in the same state."""
    if county_df.empty:
        return pd.Series(dtype=bool)
    tokens = build_existing_pilot_county_tokens(programs_df)
    city_to_county = {
        ("seattle", "WA"): "king",
        ("tacoma", "WA"): "pierce",
        ("chicago", "IL"): "cook",
        ("evanston", "IL"): "cook",
        ("stockton", "CA"): "san joaquin",
        ("oakland", "CA"): "alameda",
        ("compton", "CA"): "los angeles",
        ("san diego", "CA"): "san diego",
        ("san francisco", "CA"): "san francisco",
        ("flint", "MI"): "genesee",
        ("ann arbor", "MI"): "washtenaw",
        ("new york city", "NY"): "new york",
        ("rochester", "NY"): "monroe",
        ("hudson", "NY"): "columbia",
        ("saint paul", "MN"): "ramsey",
        ("minneapolis", "MN"): "hennepin",
        ("cambridge", "MA"): "middlesex",
        ("chelsea", "MA"): "suffolk",
        ("jackson", "MS"): "hinds",
        ("atlanta", "GA"): "fulton",
        ("birmingham", "AL"): "jefferson",
        ("new orleans", "LA"): "orleans",
        ("columbia", "SC"): "richland",
        ("gainesville", "FL"): "alachua",
        ("austin", "TX"): "travis",
        ("durham", "NC"): "durham",
        ("richmond", "VA"): "richmond",
        ("providence", "RI"): "providence",
        ("baltimore", "MD"): "baltimore",
        ("alexandria", "VA"): "alexandria",
        ("st. louis", "MO"): "st. louis",
        ("philadelphia", "PA"): "philadelphia",
        ("denver", "CO"): "denver",
    }
    expanded_tokens = set(tokens)
    for (city, st_abbr), county in city_to_county.items():
        if (city, st_abbr) in tokens:
            expanded_tokens.add((county, st_abbr))

    def _matches(row) -> bool:
        st_abbr = str(row.get("State_Abbr", "")).strip().upper()
        c_raw = str(row.get("County_Name", "")).split(",")[0].strip().lower()
        c_clean = re.sub(r"\s+(county|parish|borough|city|municipality)$", "", c_raw).strip()
        return (c_clean, st_abbr) in expanded_tokens

    return county_df.apply(_matches, axis=1)


def build_county_screener_scatter(screened_df: pd.DataFrame, max_points: int = 250) -> go.Figure:
    """Plot top screened U.S. counties by Need Index vs. Launch Viability, colored by State Legal Status."""
    if screened_df.empty:
        return build_empty_figure("Prospective County Screener: Need vs. Launch Viability")

    plot_df = screened_df.head(max_points).copy()
    plot_df["Pop_Bubble"] = np.sqrt(plot_df["Population"].fillna(10_000).clip(lower=1_000))

    fig = px.scatter(
        plot_df,
        x="Active_Need_Index",
        y="Computed_Viability_Score",
        color="State_Legal_Status",
        size="Pop_Bubble",
        hover_name="County_Name",
        custom_data=[
            "FIPS",
            "Population",
            "Child_Poverty_Rate_Pct",
            "Severe_Rent_Burden_50Plus_Pct",
            "QCT_Tract_Count",
            "OZ_Tract_Count",
            "CDC_Uninsured_18_64_Pct",
            "CDC_Mental_Distress_Pct",
            "Active_Opportunity_Score",
        ],
        title=f"Top {len(plot_df)} Prospective Counties: Structural Need vs. Launch Viability",
        labels={
            "Active_Need_Index": "Structural Need Index (0-100)",
            "Computed_Viability_Score": "Launch Viability Score (0-100)",
            "State_Legal_Status": "State Legal Climate",
        },
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_traces(
        marker={"line": {"color": "#1f2937", "width": 1}, "opacity": 0.85},
        hovertemplate=(
            "<b>%{hovertext}</b> (FIPS %{customdata[0]})<br>"
            "Population: %{customdata[1]:,.0f}<br>"
            "Opportunity Score: %{customdata[8]} / 100<br>"
            "Child Poverty: %{customdata[2]}% | Severe Rent Burden (≥50%): %{customdata[3]}%<br>"
            "HUD QCT / OZ Tracts: %{customdata[4]:.0f} / %{customdata[5]:.0f}<br>"
            "CDC Uninsured (18-64): %{customdata[6]}% | Mental Distress: %{customdata[7]}%<extra></extra>"
        ),
    )
    fig.update_layout(
        height=440,
        margin={"r": 20, "t": 48, "l": 20, "b": 60},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    return fig


def match_precedent_pilots(
    programs_df: pd.DataFrame,
    target_demographic: str,
    desired_funding: str,
    monthly_payment: int,
    state_deduction: float,
    top_n: int = 3,
) -> pd.DataFrame:
    """Deterministically rank the closest verified precedent pilots (zero guessing)."""
    candidates = programs_df[programs_df["Status"].isin(["Completed", "Active Pilot"])].copy()
    if candidates.empty:
        return candidates

    def _score_row(r) -> float:
        pts = 0.0
        if str(r.get("Demographic", "")).strip() == target_demographic:
            pts += 40.0
        elif target_demographic in ("Families / Parents", "Families / ALICE") and "Families" in str(
            r.get("Demographic", "")
        ):
            pts += 25.0

        fund_cat = str(r.get("Funding_Category", ""))
        if desired_funding == "Private Philanthropy" and "Private Philanthropy" in fund_cat:
            pts += 20.0
        elif desired_funding == "Public / Private Mix" and "Mix" in fund_cat:
            pts += 20.0
        elif desired_funding in {
            "TANF NRST (Maternal / Family Hardship)",
            "Dedicated State Appropriation",
            "Permanent County / Municipal General Fund",
            "Public Municipal / County",
        } and ("Public Municipal" in fund_cat or "Mix" in fund_cat):
            pts += 20.0
        elif state_deduction >= 15 and "Private Philanthropy" in fund_cat:
            pts += 15.0

        if pd.notna(r.get("Effectiveness_Score")):
            pts += 20.0
        elif str(r.get("Status", "")) == "Active Pilot":
            pts += 8.0

        min_amt = r.get("Monthly_Amount_Min")
        max_amt = r.get("Monthly_Amount_Max")
        if pd.notna(min_amt) and pd.notna(max_amt):
            mid = (float(min_amt) + float(max_amt)) / 2.0
            diff = abs(mid - float(monthly_payment))
            if diff <= 100:
                pts += 10.0
            elif diff <= 250:
                pts += 5.0

        viab = float(r.get("Viability_Score", 85))
        if state_deduction >= 15 and viab <= 78:
            pts += 10.0
        elif state_deduction < 15 and viab >= 85:
            pts += 10.0

        return round(pts, 1)

    candidates["Precedent_Match_Score"] = candidates.apply(_score_row, axis=1)
    return (
        candidates.sort_values(
            by=["Precedent_Match_Score", "Effectiveness_Score", "Cohort_Size"],
            ascending=[False, False, False],
            na_position="last",
        )
        .head(top_n)
        .reset_index(drop=True)
    )


def recommend_program_architecture(
    target_name: str,
    state_abbr: str,
    target_demographic: str,
    desired_funding: str,
    cohort_size: int,
    monthly_payment: int,
    duration_months: int,
    legal_risk_data: dict,
    programs_df: pd.DataFrame,
    evaluations_list: list[dict],
    county_row: pd.Series | None = None,
) -> dict:
    """Build a deterministic, citation-backed GBI program architecture blueprint."""
    states_map = legal_risk_data.get("states", {})
    st_info = states_map.get(
        state_abbr,
        {
            "status": "Neutral / No Known Ban",
            "deduction": 0,
            "note": "No statewide statutory ban recorded.",
            "active_bills": [],
        },
    )
    deduction = float(st_info.get("deduction", 0))
    legal_status = str(st_info.get("status", "Neutral / No Known Ban"))
    legal_note = str(st_info.get("note", ""))
    active_bills = st_info.get("active_bills") or []

    if deduction >= 80:
        legal_severity = "CRITICAL"
        recommended_wrapper = (
            "100% Private Philanthropy via Independent 501(c)(3) Intermediary (or Legal Hold). "
            "Public municipal/county funds face statutory bans or active gift-clause injunctions."
        )
        effective_funding_for_stack = "Private Philanthropy"
    elif deduction >= 15:
        legal_severity = "ELEVATED"
        recommended_wrapper = (
            "Private Philanthropy or Nonprofit Fiscal Sponsor Preferred to insulate operations "
            "from state-level preemption bills; public funding requires municipal counsel sign-off."
        )
        effective_funding_for_stack = desired_funding
    else:
        legal_severity = "LOW"
        recommended_wrapper = (
            f"{desired_funding} is legally viable subject to standard state public-benefit "
            "(TANF, SNAP, Medicaid, childcare) income-disregard waiver coordination."
        )
        effective_funding_for_stack = desired_funding

    if target_demographic == "Maternal Health":
        intake_arch = "Clinical / Hospital Prenatal Referral Integration + Enterprise SaaS or National Direct-Transfer Intermediary (Precedents: Flint Rx Kids / GiveDirectly; SF Abundant Birth)"
        disbursement_arch = "Automated prenatal lump-sum + monthly ACH or prepaid debit rail (Usio, MoCaFi, or GiveDirectly)"
    elif target_demographic == "Formerly Incarcerated":
        intake_arch = "Community-Based Organization (CBO) Trust-Based Platform divorced from law-enforcement databases (Precedent: Gainesville Just Income GNV / UpTogether)"
        disbursement_arch = (
            "Low-barrier prepaid debit card or direct deposit with no-fee unbanked access"
        )
    elif effective_funding_for_stack == "Private Philanthropy":
        intake_arch = "Low-friction, privacy-preserving social capital platform or local CBO intake (e.g., UpTogether, GiveDirectly, or local foundation partner) minimizing government data exposure"
        disbursement_arch = "Direct ACH, local credit union partnership (e.g., Magnolia FCU model), or commercial prepaid fintech card (Usio / MoCaFi)"
    else:
        intake_arch = "Enterprise Compliance & Deduplication SaaS (e.g., AidKit or FORWARD) providing audit trails, identity verification, fraud screening, and statutory tax/waiver documentation"
        disbursement_arch = "Commercial Fintech Disbursement Layer (Usio or MoCaFi) with physical/virtual cards, unbanked onboarding, and real-time disbursement ledgers"

    direct_transfer_usd = int(cohort_size) * int(monthly_payment) * int(duration_months)
    admin_low_usd = round(direct_transfer_usd * 0.10)
    admin_high_usd = round(direct_transfer_usd * 0.15)
    total_low_usd = direct_transfer_usd + admin_low_usd
    total_high_usd = direct_transfer_usd + admin_high_usd

    precedents_df = match_precedent_pilots(
        programs_df=programs_df,
        target_demographic=target_demographic,
        desired_funding=effective_funding_for_stack,
        monthly_payment=monthly_payment,
        state_deduction=deduction,
        top_n=3,
    )

    eval_lookup = {e["jurisdiction"]: e for e in evaluations_list}
    precedents_records = []
    for _, p in precedents_df.iterrows():
        j = str(p["Jurisdiction"])
        precedents_records.append(
            {
                "jurisdiction": j,
                "match_score": float(p["Precedent_Match_Score"]),
                "status": str(p.get("Status", "")),
                "demographic": str(p.get("Demographic", "")),
                "funding_category": str(p.get("Funding_Category", "")),
                "cohort_size": int(p["Cohort_Size"]) if pd.notna(p.get("Cohort_Size")) else None,
                "disbursement_monthly": str(p.get("Disbursement_Monthly", "N/A")),
                "intake_partner": str(p.get("Intake_Partner", "N/A")),
                "disbursement_partner": str(p.get("Disbursement_Partner", "N/A")),
                "effectiveness_score": p.get("Effectiveness_Score"),
                "eval_summary": p.get("Eval_Summary"),
                "eval_link": p.get("Eval_Link"),
                "source_url": p.get("Source_URL"),
                "structured_eval": eval_lookup.get(j),
            }
        )

    waiver_checklist = [
        "SNAP (Food Assistance): Confirm state SNAP agency treatment of recurring private vs. public unconditional cash transfers.",
        "Medicaid / CHIP: Verify MAGI vs. non-MAGI income disregard rules (especially for Maternal Health & Families cohorts).",
        "TANF & Subsidized Housing (HUD / Public Housing Authorities): Request written income-exclusion waiver prior to first disbursement.",
        "Childcare Subsidies (CCDF) & Benefits-Cliff Counseling: Pair onboarding with individualized benefits counseling to prevent net household income drops.",
    ]

    return {
        "target_name": target_name,
        "state_abbr": state_abbr,
        "target_demographic": target_demographic,
        "desired_funding": desired_funding,
        "cohort_size": cohort_size,
        "monthly_payment": monthly_payment,
        "duration_months": duration_months,
        "direct_transfer_usd": direct_transfer_usd,
        "admin_low_usd": admin_low_usd,
        "admin_high_usd": admin_high_usd,
        "total_low_usd": total_low_usd,
        "total_high_usd": total_high_usd,
        "legal_severity": legal_severity,
        "legal_status": legal_status,
        "legal_deduction": deduction,
        "legal_note": legal_note,
        "active_bills": active_bills,
        "recommended_wrapper": recommended_wrapper,
        "intake_arch": intake_arch,
        "disbursement_arch": disbursement_arch,
        "waiver_checklist": waiver_checklist,
        "precedents": precedents_records,
        "county_row": county_row.to_dict() if county_row is not None else None,
    }


def build_blueprint_markdown(bp: dict, legal_risk_data: dict) -> str:
    """Serialize a deterministic program blueprint into a cited Markdown policy memo."""
    lines = [
        f"# Guaranteed Basic Income (GBI) Program Architecture Blueprint: {bp['target_name']}",
        "",
        f"**Generated:** {datetime.date.today().isoformat()} | **State:** {bp['state_abbr']} | **Target Cohort:** {bp['target_demographic']}",
        "",
        "## 1. Program Parameters & Deterministic Budget Model",
        "",
        "| Parameter | Value |",
        "| --- | --- |",
        f"| Target Jurisdiction | {bp['target_name']} |",
        f"| Target Demographic | {bp['target_demographic']} |",
        f"| Cohort Size | {bp['cohort_size']:,} participants |",
        f"| Monthly Transfer | ${bp['monthly_payment']:,} / month |",
        f"| Program Duration | {bp['duration_months']} months |",
        f"| Direct Cash Transfers (100% to recipients) | ${bp['direct_transfer_usd']:,} |",
        f"| Estimated Admin / Tech / Evaluation Overhead (10%\u201315% benchmark) | ${bp['admin_low_usd']:,} \u2013 ${bp['admin_high_usd']:,} |",
        f"| **Estimated Total Program Capital** | **${bp['total_low_usd']:,} \u2013 ${bp['total_high_usd']:,}** |",
        "",
    ]

    crow = bp.get("county_row")
    if isinstance(crow, dict):
        acs_v = int(crow["ACS_Vintage"]) if pd.notna(crow.get("ACS_Vintage")) else ""
        pop_row = (
            f"| Population | {int(crow['Population']):,} | U.S. Census ACS {acs_v} 5-Year |"
            if pd.notna(crow.get("Population"))
            else "| Population | Not reported | U.S. Census ACS 5-Year |"
        )
        lines.extend(
            [
                "## 2. Live Government & Health Baseline (Census ACS, HUD QCT/OZ, CDC PLACES)",
                "",
                "| Indicator | Value | Source |",
                "| --- | --- | --- |",
                f"| County FIPS | `{crow.get('FIPS', 'N/A')}` | U.S. Census Bureau |",
                pop_row,
            ]
        )
        for lbl, key, fmt, src_lbl in (
            (
                "Median Household Income",
                "Median_Household_Income",
                "${:,.0f}",
                "U.S. Census ACS 5-Year",
            ),
            ("Median Gross Rent", "Median_Gross_Rent", "${:,.0f}/mo", "U.S. Census ACS 5-Year"),
            ("Overall Poverty Rate", "Poverty_Rate_Pct", "{:.1f}%", "U.S. Census ACS 5-Year"),
            (
                "Child Poverty Rate (<18)",
                "Child_Poverty_Rate_Pct",
                "{:.1f}%",
                "U.S. Census ACS S1701",
            ),
            (
                "Severe Rent Burden (≥50% of income)",
                "Severe_Rent_Burden_50Plus_Pct",
                "{:.1f}%",
                "U.S. Census ACS B25070",
            ),
            (
                "Qualified Census Tracts (QCT)",
                "QCT_Tract_Count",
                "{:.0f} tracts",
                "HUD ArcGIS FeatureServer",
            ),
            (
                "Opportunity Zones (OZ)",
                "OZ_Tract_Count",
                "{:.0f} tracts",
                "HUD ArcGIS FeatureServer",
            ),
            ("HUD 2-Bedroom Fair Market Rent", "HUD_FMR_2BR", "${:,.0f}/mo", "HUD User FMR API"),
            (
                "HUD Area Median Income (AMI)",
                "HUD_AMI_Median",
                "${:,.0f}",
                "HUD User Income Limits API",
            ),
            (
                "HUD Very Low-Income Limit (50% AMI, 4-Person)",
                "HUD_IL50_4Person",
                "${:,.0f}",
                "HUD User Income Limits API",
            ),
            (
                "Adults Uninsured (18\u201364)",
                "CDC_Uninsured_18_64_Pct",
                "{:.1f}%",
                "CDC PLACES 2025",
            ),
            (
                "Frequent Mental Distress (Adults)",
                "CDC_Mental_Distress_Pct",
                "{:.1f}%",
                "CDC PLACES 2025",
            ),
            (
                "Computed Need / Viability / Opportunity",
                "Active_Opportunity_Score",
                "{:.1f} / 100",
                "GBI Deterministic Model",
            ),
        ):
            val = crow.get(key)
            val_str = fmt.format(float(val)) if pd.notna(val) else "Not reported"
            if key == "Active_Opportunity_Score":
                n_v = crow.get("Active_Need_Index", crow.get("Computed_Need_Index"))
                v_v = crow.get("Computed_Viability_Score")
                val_str = f"Need {n_v} / Viability {v_v} / Opportunity {val_str}"
            lines.append(f"| {lbl} | {val_str} | {src_lbl} |")
        lines.append("")

    lines.extend(
        [
            "## 3. Legal Viability & Funding Wrapper",
            "",
            f"- **State Legal Status ({bp['state_abbr']}):** {bp['legal_status']} (Risk Severity: `{bp['legal_severity']}`)",
            f"- **Statutory Note:** {bp['legal_note']}",
            f"- **Recommended Funding Wrapper:** {bp['recommended_wrapper']}",
            "",
        ]
    )

    if bp["active_bills"]:
        lines.append("### Tracked State Legislation (Attribution: LegiScan LLC, CC BY 4.0)")
        lines.append("")
        for bill in bp["active_bills"][:8]:
            b_num = bill.get("bill_number") or "Bill"
            b_title = bill.get("title") or ""
            b_act = bill.get("last_action") or ""
            b_dt = bill.get("last_action_date") or ""
            b_url = bill.get("url") or ""
            link_part = f" ([LegiScan]({b_url}))" if _is_safe_http_url(b_url) else ""
            lines.append(f"- **{b_num}:** {b_title} — *{b_act} ({b_dt})*{link_part}")
        lines.append("")

    lines.extend(
        [
            "## 4. Recommended Administrative & Technology Architecture",
            "",
            f"- **Intake & Compliance Layer:** {bp['intake_arch']}",
            f"- **Disbursement Rail:** {bp['disbursement_arch']}",
            "",
            "## 5. Benefits-Cliff & Public Waiver Pre-Launch Checklist",
            "",
            *[f"- [ ] {item}" for item in bp["waiver_checklist"]],
            "",
            "## 6. Closest Verified Precedent Pilots",
            "",
        ]
    )

    for p in bp["precedents"]:
        cohort_txt = f"{p['cohort_size']:,}" if p["cohort_size"] is not None else "N/A"
        lines.append(f"### {p['jurisdiction']} (Match Score: {p['match_score']:.0f}/100)")
        lines.append(
            f"- **Parameters:** {p['status']} | {p['demographic']} | {p['funding_category']} | "
            f"Cohort: {cohort_txt} | Monthly: {p['disbursement_monthly']}"
        )
        lines.append(
            f"- **Tech Stack:** Intake `{p['intake_partner']}` → Disbursement `{p['disbursement_partner']}`"
        )
        if _is_populated(p.get("eval_summary")):
            score_tag = (
                f" (Effectiveness: {_format_score(p['effectiveness_score'])}/100)"
                if _is_populated(p.get("effectiveness_score"))
                else ""
            )
            lines.append(f"- **Verified Outcomes{score_tag}:** {p['eval_summary']}")
        if _is_safe_http_url(p.get("eval_link")):
            lines.append(f"- **Official Evaluation Report:** {p['eval_link']}")
        elif _is_safe_http_url(p.get("source_url")):
            lines.append(f"- **Primary Program Source:** {p['source_url']}")
        lines.append("")

    attr = legal_risk_data.get("attribution") or {}
    lines.extend(
        [
            "---",
            f"*Data Attribution: U.S. Census Bureau ACS 5-Year API; U.S. Bureau of Labor Statistics (BLS); "
            f"HUD ArcGIS (QCT/OZ); CDC PLACES (2025); Legislative tracking via {attr.get('provider', 'LegiScan LLC')} "
            f"under {attr.get('license', 'CC BY 4.0')} ({attr.get('url', 'https://legiscan.com/')}).*",
        ]
    )
    return "\n".join(lines).strip() + "\n"


def build_reanalysis_table(programs_df: pd.DataFrame, evaluations_list: list[dict]) -> pd.DataFrame:
    """Join normalized evaluation evidence with program metadata for deterministic historical reanalysis."""
    if not evaluations_list:
        return pd.DataFrame()

    prog_map = {str(r["Jurisdiction"]): r for _, r in programs_df.iterrows()}
    rows = []
    for ev in evaluations_list:
        j = str(ev.get("jurisdiction", ""))
        prog = prog_map.get(j)
        metrics = ev.get("metrics") or {}
        cohort = ev.get("cohort_treatment")
        dur = ev.get("duration_months")
        m_min = ev.get("monthly_usd_min")
        m_max = ev.get("monthly_usd_max")
        lump = ev.get("lump_sum_usd") or 0
        avg_mo = (
            ((float(m_min) + float(m_max)) / 2.0)
            if (m_min is not None and m_max is not None)
            else None
        )
        est_outlay = (
            round(int(cohort) * ((avg_mo * int(dur)) + float(lump)))
            if (cohort is not None and dur is not None and avg_mo is not None)
            else None
        )

        verified_deltas = []
        if metrics.get("full_time_employment_delta_pp") is not None:
            verified_deltas.append(
                f"Full-time employment: +{metrics['full_time_employment_delta_pp']:.1f} pp"
            )
        if metrics.get("housing_stability_pct") is not None:
            verified_deltas.append(f"Housing stability: {metrics['housing_stability_pct']:.0f}%")
        if metrics.get("food_insecurity_delta_pp") is not None:
            verified_deltas.append(
                f"Food insecurity: {metrics['food_insecurity_delta_pp']:+.1f} pp"
            )
        if metrics.get("income_volatility_cushion_pct") is not None:
            verified_deltas.append(
                f"Volatility cushion: +{metrics['income_volatility_cushion_pct']:.0f}%"
            )
        if metrics.get("recidivism_rate_pct") is not None:
            verified_deltas.append(f"Recidivism: {metrics['recidivism_rate_pct']:.1f}%")
        if metrics.get("food_spending_share_pct") is not None:
            verified_deltas.append(f"Food spend share: {metrics['food_spending_share_pct']:.0f}%")

        rows.append(
            {
                "Jurisdiction": j,
                "Study Design": ev.get("study_design") or "N/A",
                "Evaluator": ev.get("evaluator") or "N/A",
                "Funding": str(prog["Funding_Category"]) if prog is not None else "N/A",
                "Cohort (T)": cohort,
                "Duration (Mo)": dur,
                "Payment Structure": ev.get("payment_structure") or "N/A",
                "Est. Direct Outlay ($)": est_outlay,
                "Verified Quantitative Metrics": "; ".join(verified_deltas)
                if verified_deltas
                else "Qualitative / pending PDF audit",
                "Report URL": ev.get("report_url") or "",
            }
        )
    return pd.DataFrame(rows)


# ---------------------------------------------------------
# 3. Cached Data & Streamlit State Management
# ---------------------------------------------------------
@st.cache_data
def get_cached_data() -> tuple[pd.DataFrame, dict, dict, pd.DataFrame, dict, list[dict], dict]:
    dataframe = load_dataset(CSV_FILENAME, PROGRAMS_JSON_FILENAME, MASTER_EXPANSION_FILENAME)
    econ = load_economic_context(ECONOMIC_CONTEXT_FILENAME)
    freshness = compute_freshness_summary(dataframe)
    counties = load_county_candidates(COUNTY_CANDIDATES_FILENAME)
    legal_risk = load_state_legal_risk(STATE_LEGAL_RISK_FILENAME)
    evaluations = load_pilot_evaluations(PILOT_EVALUATIONS_FILENAME)
    sync_report = load_pilot_sync_report(PILOT_SYNC_REPORT_FILENAME)
    return dataframe, econ, freshness, counties, legal_risk, evaluations, sync_report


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
    st.session_state["metric_toggle"] = metric_qp if metric_qp in METRIC_OPTIONS else DEFAULT_METRIC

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
    econ_qp = str(qp.get("econ", "0")).strip().lower()
    econ_enabled = econ_qp in {"1", "true", "yes"}
    st.session_state["_econ_overlay_enabled"] = econ_enabled
    st.session_state["econ_overlay_mode"] = (
        "Show BLS Overlay (2018-2026)" if econ_enabled else "Timelines Only"
    )
    st.session_state["_intake_scope_saved"] = "Software & Transfer Platforms Only"
    st.session_state["intake_scope_mode"] = "Software & Transfer Platforms Only"
    st.session_state["modern_only"] = True
    try:
        w_viab_qp = int(qp.get("w_viab", DEFAULT_VIABILITY_WEIGHT_PCT))
    except (TypeError, ValueError):
        w_viab_qp = DEFAULT_VIABILITY_WEIGHT_PCT
    clamped_viab = max(0, min(100, w_viab_qp))
    st.session_state["_weight_viability_pct"] = clamped_viab
    st.session_state["sb_viab_weight_widget"] = clamped_viab
    try:
        w_audit_qp = int(qp.get("w_audit", DEFAULT_AUDIT_WEIGHT_PCT))
    except (TypeError, ValueError):
        w_audit_qp = DEFAULT_AUDIT_WEIGHT_PCT
    clamped_audit = max(0, min(30, w_audit_qp))
    st.session_state["_weight_audit_pct"] = clamped_audit
    st.session_state["sb_audit_weight_widget"] = clamped_audit
    st.session_state["_brand_org_name"] = DEFAULT_BRAND_ORG
    st.session_state["sb_brand_org_widget"] = DEFAULT_BRAND_ORG
    st.session_state["_brand_subtitle"] = DEFAULT_BRAND_SUBTITLE
    st.session_state["sb_brand_sub_widget"] = DEFAULT_BRAND_SUBTITLE
    st.session_state["_brand_prepared_for"] = ""
    st.session_state["sb_brand_prep_widget"] = ""
    st.session_state["_brand_theme_name"] = "Institutional Emerald"
    st.session_state["sb_brand_theme_widget"] = "Institutional Emerald"
    st.session_state["_brand_logo_data_uri"] = None
    st.session_state["screener_exclude_existing"] = True
    st.session_state["screener_cdc_weight"] = False
    st.session_state["directory_search_term"] = ""
    st.session_state["directory_sort_col"] = DIRECTORY_SORT_DEFAULT
    st.session_state["directory_sort_dir"] = "Descending"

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
    if st.session_state.get("_econ_overlay_enabled"):
        target["econ"] = "1"
    if (
        st.session_state.get("_weight_viability_pct", DEFAULT_VIABILITY_WEIGHT_PCT)
        != DEFAULT_VIABILITY_WEIGHT_PCT
    ):
        target["w_viab"] = str(st.session_state["_weight_viability_pct"])
    if (
        st.session_state.get("_weight_audit_pct", DEFAULT_AUDIT_WEIGHT_PCT)
        != DEFAULT_AUDIT_WEIGHT_PCT
    ):
        target["w_audit"] = str(st.session_state["_weight_audit_pct"])
    if st.session_state.get("pinned_pilots"):
        target["compare"] = st.session_state["pinned_pilots"]

    current = {k: st.query_params.get_all(k) for k in st.query_params}
    normalized_target = {k: (v if isinstance(v, list) else [v]) for k, v in target.items()}
    if current != normalized_target:
        if hasattr(st.query_params, "from_dict"):
            st.query_params.from_dict(target)
        else:
            st.query_params.clear()
            for k, v in target.items():
                st.query_params[k] = v


def build_active_filter_parts(
    all_statuses: list[str], all_demos: list[str], all_funding: list[str]
) -> list[tuple[str, str]]:
    parts: list[tuple[str, str]] = []
    if set(st.session_state["status_filter"]) != set(all_statuses):
        txt = ", ".join(st.session_state["status_filter"]) or "None selected"
        parts.append(("Status", txt))
    if st.session_state["demo_filter"] and set(st.session_state["demo_filter"]) != set(all_demos):
        parts.append(("Demographic", ", ".join(st.session_state["demo_filter"])))
    if st.session_state["funding_filter"] and set(st.session_state["funding_filter"]) != set(
        all_funding
    ):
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


def render_comparison_dialog(
    base_df: pd.DataFrame,
    latest_verified_date: str,
    legal_risk_data: dict | None = None,
    evaluations_list: list[dict] | None = None,
    economic_context: dict | None = None,
    brand: dict[str, str] | None = None,
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
    audit_weight_pct: int = DEFAULT_AUDIT_WEIGHT_PCT,
) -> None:
    @st.dialog("Executive Comparative Decision Analysis", width="large")
    def _show_modal():
        pinned = st.session_state.get("pinned_pilots", [])
        pinned_df = get_pinned_dataframe(base_df, pinned)
        if len(pinned_df) < 2:
            st.info("Pin at least 2 pilots to compare them side by side.")
            return

        base_brand = brand or build_brand_profile()
        theme_keys = list(INSTITUTIONAL_THEMES.keys())
        st.session_state.setdefault("modal_viab_weight_slider", int(viability_weight_pct))
        st.session_state.setdefault("modal_audit_weight_slider", int(audit_weight_pct))
        st.session_state.setdefault("modal_brand_org", base_brand["org_name"])
        st.session_state.setdefault("modal_brand_prep", base_brand["prepared_for"])
        if st.session_state.get("modal_brand_theme") not in theme_keys:
            st.session_state["modal_brand_theme"] = base_brand["theme_name"]

        with st.expander("Weighting Sliders & Institutional Dossier Branding", expanded=False):
            w_c1, w_c2 = st.columns(2)
            with w_c1:
                modal_viab_pct = st.slider(
                    "Launch Viability Weight (%) — Need auto-balances to 100%",
                    min_value=0,
                    max_value=100,
                    step=5,
                    key="modal_viab_weight_slider",
                )
                st.caption(
                    f"Active Base Split: **{modal_viab_pct}% Launch Viability** / "
                    f"**{100 - modal_viab_pct}% Structural Need**"
                )
            with w_c2:
                modal_audit_pct = st.slider(
                    "Provenance / Audit-Rigor Weight (%)",
                    min_value=0,
                    max_value=30,
                    step=5,
                    key="modal_audit_weight_slider",
                    help="Blends each pilot's 6-point Provenance Completeness score into the Executive Decision Score.",
                )
                st.caption(
                    "0% = pure Opportunity Score; >0% penalizes undisclosed vendors or unverified pilots."
                )

            b_c1, b_c2, b_c3 = st.columns(3)
            with b_c1:
                modal_org = st.text_input(
                    "Institution / Organization Name",
                    key="modal_brand_org",
                )
            with b_c2:
                modal_prep = st.text_input(
                    "Prepared For (Board / Committee)",
                    placeholder="e.g., Investment Committee",
                    key="modal_brand_prep",
                )
            with b_c3:
                modal_theme = st.selectbox(
                    "Executive Theme",
                    options=theme_keys,
                    key="modal_brand_theme",
                )
            modal_logo_file = st.file_uploader(
                "Upload Custom Institutional Logo for HTML Dossier (PNG, JPG, SVG)",
                type=["png", "jpg", "jpeg", "svg"],
                key="modal_brand_logo",
            )
            modal_logo_uri = _encode_uploaded_logo(modal_logo_file) or (
                base_brand["logo_uri"] if base_brand.get("has_custom_logo") == "1" else None
            )
            active_brand = build_brand_profile(
                org_name=modal_org,
                subtitle=base_brand["subtitle"],
                prepared_for=modal_prep,
                theme_name=modal_theme,
                logo_data_uri=modal_logo_uri,
            )

        eval_lookup = {
            str(e["jurisdiction"]): e
            for e in (evaluations_list or [])
            if isinstance(e, dict) and e.get("jurisdiction")
        }
        profiles = [
            compute_pilot_audit_profile(
                row,
                legal_risk_data=legal_risk_data,
                evaluations_lookup=eval_lookup,
                economic_context=economic_context,
                viability_weight_pct=modal_viab_pct,
                audit_weight_pct=modal_audit_pct,
            )
            for _, row in pinned_df.iterrows()
        ]

        st.markdown("#### 1. Executive Decision Scorecard & Provenance Audit")
        sc_cols = st.columns(len(profiles))
        for idx, prof in enumerate(profiles):
            with sc_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{prof['jurisdiction']}**")
                    opp_txt = (
                        f"{_format_score(prof['decision_score'])} / 100"
                        if prof["decision_score"] is not None
                        else "N/A"
                    )
                    outlay_txt = (
                        _format_compact_usd(float(prof["implied_direct_usd"]))
                        if prof["implied_direct_usd"] is not None
                        else "Variable/Open"
                    )
                    score_lbl = "Decision Score" if modal_audit_pct > 0 else "Weighted Opportunity"
                    st.metric(
                        score_lbl,
                        opp_txt,
                        f"Audit: {prof['completeness_pct']}% ({prof['checks_passed']}/{prof['checks_total']})",
                        delta_color="off",
                    )
                    st.caption(
                        f"**Tier:** {prof['confidence_tier']}  \n"
                        f"**Implied Direct Cash:** {outlay_txt}  \n"
                        f"**Legal ({prof['state_abbr']}):** {prof['legal_severity']} ({prof['legal_status']})  \n"
                        f"**2027 Track:** {prof['replicability_2027']}"
                    )

        st.plotly_chart(
            build_comparison_scores_figure(profiles),
            width="stretch",
            key="exec_comp_scores_chart",
        )

        st.markdown("#### 2. Bank-Level Data Scrutiny & Underwriting Risks")
        audit_rows = []
        for prof in profiles:
            macro = prof["macro_launch"]
            macro_txt = (
                f"{macro['quarter']} (Unemp {macro['unemployment_rate']}% / CPI {macro['cpi_yoy_inflation']}%)"
                if isinstance(macro, dict) and macro.get("unemployment_rate") is not None
                else str(macro.get("quarter") if isinstance(macro, dict) else "N/A")
            )
            audit_rows.append(
                {
                    "Jurisdiction": prof["jurisdiction"],
                    "Provenance Tier": f"{prof['confidence_tier']} ({prof['completeness_pct']}%)",
                    "2027 Replicability": prof["replicability_2027"],
                    "Launch Macro (BLS)": macro_txt,
                    "Material Gaps / Risk Flags": " | ".join(prof["risk_flags"]),
                }
            )
        st.dataframe(pd.DataFrame(audit_rows), width="stretch", hide_index=True)

        st.markdown("#### 3. Side-by-Side Institutional Matrix")
        field_specs = [
            ("Status", lambda p: p["status"]),
            ("Demographic", lambda p: p["demographic"]),
            (
                "Cohort Size",
                lambda p: f"{p['cohort_size']:,}" if p["cohort_size"] is not None else "N/A",
            ),
            ("Monthly Disbursement", lambda p: p["disbursement_monthly"]),
            (
                "Parsed Duration",
                lambda p: (
                    f"{p['duration_months']} months" if p["duration_months"] else "Milestone / Open"
                ),
            ),
            (
                "Implied Direct Outlay",
                lambda p: (
                    f"${p['implied_direct_usd']:,}"
                    if p["implied_direct_usd"] is not None
                    else "Not calculable"
                ),
            ),
            ("2027 Funding Track", lambda p: p["replicability_2027"]),
            (
                "State Legal Risk",
                lambda p: f"{p['state_abbr']}: {p['legal_status']} ({p['legal_severity']})",
            ),
            ("Intake Partner", lambda p: f"{p['intake_partner']} ({p['vendor_type_intake']})"),
            ("Disbursement Rail", lambda p: p["disbursement_partner"]),
            (
                "Need / Viability / Opp.",
                lambda p: (
                    (
                        f"{_format_score(p['need_index'])} / {_format_score(p['viability_score'])} / "
                        f"{_format_score(p['opportunity_score'])}"
                    )
                    if (
                        p["need_index"] is not None
                        and p["viability_score"] is not None
                        and p["opportunity_score"] is not None
                    )
                    else "N/A"
                ),
            ),
            (
                "Effectiveness Score",
                lambda p: (
                    f"{_format_score(p['effectiveness_score'])} / 100"
                    if p["effectiveness_score"] is not None
                    else "Not yet evaluated"
                ),
            ),
            ("Evaluation Summary", lambda p: p["eval_summary"] or "Not yet evaluated"),
            ("Last Verified Date", lambda p: p["last_verified_date"]),
        ]
        comp_dict = {"Metric": [label for label, _ in field_specs]}
        for prof in profiles:
            comp_dict[str(prof["jurisdiction"])] = [fmt(prof) for _, fmt in field_specs]
        st.dataframe(pd.DataFrame(comp_dict), width="stretch", hide_index=True, height=440)

        rm_cols = st.columns(len(profiles))
        for idx, prof in enumerate(profiles):
            j_name = str(prof["jurisdiction"])
            with rm_cols[idx]:
                if st.button(f"Remove {j_name}", key=f"modal_rm_{j_name}", width="stretch"):
                    unpin_pilot(j_name)
                    st.rerun()

        st.divider()
        e1, e2, e3, e4 = st.columns([2.4, 1.8, 1.8, 1.1])
        html_dossier = build_executive_comparison_html(
            base_df,
            pinned,
            latest_verified_date,
            legal_risk_data=legal_risk_data,
            evaluations_list=evaluations_list,
            economic_context=economic_context,
            brand=active_brand,
            viability_weight_pct=modal_viab_pct,
            audit_weight_pct=modal_audit_pct,
        )
        md_text = build_cited_comparison_markdown(base_df, pinned, latest_verified_date)
        csv_text = build_cited_comparison_csv(base_df, pinned)
        with e1:
            st.download_button(
                "Executive Dossier (HTML)",
                data=html_dossier.encode("utf-8"),
                file_name="gbi_executive_decision_dossier.html",
                mime="text/html",
                type="primary",
                width="stretch",
            )
        with e2:
            st.download_button(
                "Cited Brief (MD)",
                data=md_text.encode("utf-8"),
                file_name="gbi_cited_comparison_brief.md",
                mime="text/markdown",
                width="stretch",
            )
        with e3:
            st.download_button(
                f"Cited CSV ({len(FULL_EXPORT_COLUMNS)} cols)",
                data=csv_text.encode("utf-8"),
                file_name="gbi_cited_comparison.csv",
                mime="text/csv",
                width="stretch",
            )
        with e4:
            if st.button("Clear All", key="modal_clear_all", width="stretch"):
                clear_all_pins()
                st.rerun()

    _show_modal()


def render_program_details(
    base_df: pd.DataFrame,
    loc_name: str,
    key_prefix: str = "main",
    viability_weight_pct: int = DEFAULT_VIABILITY_WEIGHT_PCT,
) -> None:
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
        disb_str = (
            row["Disbursement_Monthly"] if _is_populated(row["Disbursement_Monthly"]) else "N/A"
        )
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
            viab_math = (
                str(row["Viability_Math"]) if _is_populated(row.get("Viability_Math")) else "N/A"
            )
            v_dec = viability_weight_pct / 100.0
            n_dec = (100 - viability_weight_pct) / 100.0
            opp_math = (
                f"Viability ({_format_score(row['Viability_Score'])} \u00d7 {v_dec:.2f}) + "
                f"Need ({_format_score(row['Need_Index'])} \u00d7 {n_dec:.2f}) = "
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

    # Distinct interactive tab buttons & readable metric cards (prevents desktop/mobile "..." clipping)
    st.markdown(
        """
        <style>
        .stTabs [data-baseweb="tab-list"] {
            gap: 8px;
            background-color: #eef2f5;
            padding: 6px;
            border-radius: 10px;
            border: 1px solid #d0d7de;
            flex-wrap: wrap;
        }
        .stTabs [data-baseweb="tab"] {
            background-color: #ffffff;
            border: 1px solid #cbd5e1;
            border-radius: 8px;
            padding: 8px 16px;
            font-weight: 600;
            color: #1e293b;
            cursor: pointer;
            transition: all 0.15s ease;
        }
        .stTabs [data-baseweb="tab"]:hover {
            background-color: #e6f4f1;
            border-color: #0f6b58;
            color: #0f6b58;
        }
        .stTabs [aria-selected="true"] {
            background-color: #0f6b58 !important;
            border-color: #0f6b58 !important;
            color: #ffffff !important;
            box-shadow: 0 2px 6px rgba(15, 107, 88, 0.25);
        }
        .stTabs [data-baseweb="tab-highlight"] {
            display: none;
        }
        [data-testid="stMetricValue"] {
            font-size: clamp(1.25rem, 2.0vw, 1.85rem) !important;
            white-space: nowrap;
        }
        [data-testid="stMetricLabel"] p {
            white-space: normal !important;
            line-height: 1.25 !important;
        }
        .st-key-directory_table [data-testid="stElementToolbarButton"] button[aria-label="Download as CSV"],
        .st-key-directory_table [data-testid="stElementToolbar"] button[aria-label="Download as CSV"] {
            display: none;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    (
        df,
        economic_context,
        freshness_summary,
        county_df,
        legal_risk_data,
        evaluations_list,
        sync_report,
    ) = get_cached_data()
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
        st.session_state["modern_only"] = True
        st.session_state["_weight_viability_pct"] = DEFAULT_VIABILITY_WEIGHT_PCT
        st.session_state["sb_viab_weight_widget"] = DEFAULT_VIABILITY_WEIGHT_PCT
        st.session_state["_weight_audit_pct"] = DEFAULT_AUDIT_WEIGHT_PCT
        st.session_state["sb_audit_weight_widget"] = DEFAULT_AUDIT_WEIGHT_PCT
        st.session_state["directory_search_term"] = ""
        st.session_state["directory_sort_col"] = DIRECTORY_SORT_DEFAULT
        st.session_state["directory_sort_dir"] = "Descending"

    # ---------------------------------------------------------
    # SIDEBAR: EVALUATION FILTERS
    # ---------------------------------------------------------
    with st.sidebar:
        st.header("Evaluation Filters")
        st.toggle(
            "Modern Pilots Only (2018+)",
            key="modern_only",
            help=(
                "Excludes multi-decade or mega-scale historical benchmarks "
                "(e.g., 1982 Alaska PFD & 1970s Seattle-Denver SIME/DIME) so "
                "timelines and cohort bubbles stay cohesive."
            ),
        )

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
            "5. Monthly Payment ($200 \u2013 $1,500)",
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
            "6. Cohort Size (25 \u2013 5,000)",
            min_value=COHORT_RANGE_MIN,
            max_value=COHORT_RANGE_MAX,
            step=25,
            key="cohort_range",
        )
        st.slider(
            "7. Launch Year (2018 \u2013 2027)",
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
        with st.expander("Institutional Branding & Model Weights"):
            theme_names = list(INSTITUTIONAL_THEMES.keys())
            st.session_state.setdefault(
                "sb_viab_weight_widget",
                int(st.session_state.get("_weight_viability_pct", DEFAULT_VIABILITY_WEIGHT_PCT)),
            )
            st.session_state.setdefault(
                "sb_audit_weight_widget",
                int(st.session_state.get("_weight_audit_pct", DEFAULT_AUDIT_WEIGHT_PCT)),
            )
            st.session_state.setdefault(
                "sb_brand_org_widget",
                str(st.session_state.get("_brand_org_name", DEFAULT_BRAND_ORG)),
            )
            st.session_state.setdefault(
                "sb_brand_sub_widget",
                str(st.session_state.get("_brand_subtitle", DEFAULT_BRAND_SUBTITLE)),
            )
            st.session_state.setdefault(
                "sb_brand_prep_widget",
                str(st.session_state.get("_brand_prepared_for", "")),
            )
            if st.session_state.get("sb_brand_theme_widget") not in theme_names:
                st.session_state["sb_brand_theme_widget"] = str(
                    st.session_state.get("_brand_theme_name", "Institutional Emerald")
                )

            sb_viab_pct = st.slider(
                "Launch Viability Weight (%)",
                min_value=0,
                max_value=100,
                step=5,
                key="sb_viab_weight_widget",
                help="Adjusts the Opportunity Score split live across all charts, tables, and HTML dossiers (Need auto-balances to 100%).",
            )
            st.session_state["_weight_viability_pct"] = int(sb_viab_pct)
            st.caption(
                f"Active Formula: **{sb_viab_pct}% Viability** + **{100 - sb_viab_pct}% Need**"
            )
            sb_audit_pct = st.slider(
                "Executive Audit-Rigor Blend (%)",
                min_value=0,
                max_value=30,
                step=5,
                key="sb_audit_weight_widget",
                help="Blends 6-point provenance completeness into Executive Comparison rankings and HTML dossiers.",
            )
            st.session_state["_weight_audit_pct"] = int(sb_audit_pct)

            sb_org = st.text_input(
                "Organization / Header Title",
                key="sb_brand_org_widget",
            )
            st.session_state["_brand_org_name"] = sb_org
            sb_sub = st.text_input(
                "Institutional Subtitle",
                key="sb_brand_sub_widget",
            )
            st.session_state["_brand_subtitle"] = sb_sub
            sb_prep = st.text_input(
                "Prepared For (Optional)",
                placeholder="e.g., Executive Investment Committee",
                key="sb_brand_prep_widget",
            )
            st.session_state["_brand_prepared_for"] = sb_prep
            sb_theme = st.selectbox(
                "Institutional Palette",
                options=theme_names,
                key="sb_brand_theme_widget",
            )
            st.session_state["_brand_theme_name"] = sb_theme
            sb_logo = st.file_uploader(
                "Custom Logo (PNG, JPG, SVG)",
                type=["png", "jpg", "jpeg", "svg"],
                key="sb_brand_logo_widget",
            )
            encoded_logo = _encode_uploaded_logo(sb_logo)
            if encoded_logo is not None:
                st.session_state["_brand_logo_data_uri"] = encoded_logo
            elif sb_logo is None:
                st.session_state["_brand_logo_data_uri"] = None

        st.divider()
        with st.expander("Policy Terms & Acronym Glossary"):
            for term, definition in POLICY_GLOSSARY:
                st.markdown(f"**{term}:** {definition}")

    active_viab_pct = int(
        st.session_state.get("_weight_viability_pct", DEFAULT_VIABILITY_WEIGHT_PCT)
    )
    active_audit_pct = int(st.session_state.get("_weight_audit_pct", DEFAULT_AUDIT_WEIGHT_PCT))
    brand_profile = build_brand_profile(
        org_name=str(st.session_state.get("_brand_org_name", DEFAULT_BRAND_ORG)),
        subtitle=str(st.session_state.get("_brand_subtitle", DEFAULT_BRAND_SUBTITLE)),
        prepared_for=str(st.session_state.get("_brand_prepared_for", "")),
        theme_name=str(st.session_state.get("_brand_theme_name", "Institutional Emerald")),
        logo_data_uri=st.session_state.get("_brand_logo_data_uri"),
    )
    df = apply_custom_opportunity_weights(df, viability_weight_pct=active_viab_pct)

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
        modern_only=st.session_state["modern_only"],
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
    # GLOBAL INSTITUTIONAL MASTHEAD & FRESHNESS BADGES
    # ---------------------------------------------------------
    stale_cnt = freshness_summary["stale_count"]
    latest_dt = freshness_summary["latest_date"]
    threshold = freshness_summary["stale_threshold_days"]
    fresh_pill = (
        f"Data Verified: {latest_dt} &middot; All {freshness_summary['total_count']} records current (&le;{threshold}d)"
        if stale_cnt == 0
        else f"Data Verified: {latest_dt} &middot; {stale_cnt} of {freshness_summary['total_count']} stale (&gt;{threshold}d)"
    )
    weight_pill = f"Model Weights: {active_viab_pct}% Viability / {100 - active_viab_pct}% Need" + (
        f" &middot; {active_audit_pct}% Audit Blend" if active_audit_pct > 0 else ""
    )
    prep_pill = (
        f" &middot; Prepared for {html.escape(brand_profile['prepared_for'])}"
        if brand_profile["prepared_for"]
        else ""
    )
    st.markdown(
        f"""
        <div style="background:{brand_profile["gradient"]};color:#ffffff;padding:20px 24px;border-radius:12px;margin-bottom:14px;box-shadow:0 4px 12px rgba(15,23,42,0.12);">
          <div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:14px;">
            <div style="display:flex;align-items:center;gap:16px;min-width:260px;flex:1;">
              <img src="{brand_profile["logo_uri"]}" alt="{html.escape(brand_profile["org_name"])} Logo"
                   style="width:54px;height:54px;object-fit:contain;border-radius:10px;background:rgba(255,255,255,0.96);padding:4px;flex-shrink:0;" />
              <div>
                <div style="font-size:11px;font-weight:700;text-transform:uppercase;letter-spacing:0.08em;color:{brand_profile["eyebrow"]};">
                  Guaranteed Basic Income &middot; Institutional Intelligence Suite{prep_pill}
                </div>
                <div style="font-size:clamp(1.25rem, 2.2vw, 1.75rem);font-weight:800;line-height:1.2;margin-top:2px;">
                  {html.escape(brand_profile["org_name"])}
                </div>
                <div style="font-size:13px;color:#e2e8f0;margin-top:3px;">
                  {html.escape(brand_profile["subtitle"])}
                </div>
              </div>
            </div>
            <div style="display:flex;flex-direction:column;align-items:flex-end;gap:6px;">
              <span style="background:rgba(255,255,255,0.14);border:1px solid rgba(255,255,255,0.28);color:#ffffff;padding:5px 11px;border-radius:999px;font-size:11.5px;font-weight:600;">
                {fresh_pill}
              </span>
              <span style="background:rgba(255,255,255,0.10);border:1px solid rgba(255,255,255,0.20);color:{brand_profile["eyebrow"]};padding:4px 10px;border-radius:999px;font-size:11px;font-weight:600;">
                {weight_pill}
              </span>
            </div>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ---------------------------------------------------------
    # GLOBAL DYNAMIC 5-CARD KPI STRIP
    # ---------------------------------------------------------
    kpis = compute_kpis(filtered_df)
    k1, k2, k3, k4, k5 = st.columns(5)
    k1.metric(
        "Matching Pilots",
        f"{kpis['pilot_count']:,}",
        f"of {total_programs} total pilots",
        delta_color="off",
    )
    k2.metric(
        "Total Cohort Size", f"{kpis['total_cohort']:,}", "verified participants", delta_color="off"
    )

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
    k3.metric("Avg Monthly Payment", disb_val, disb_sub, delta_color="off")

    opp_val = (
        f"{kpis['avg_opportunity_score']:.1f} / 100"
        if kpis["avg_opportunity_score"] is not None
        else "N/A"
    )
    k4.metric(
        "Avg Opportunity Score",
        opp_val,
        f"{active_viab_pct}% viab / {100 - active_viab_pct}% need",
        delta_color="off",
    )

    eff_val = (
        f"{kpis['avg_effectiveness_score']:.1f} / 100"
        if kpis["avg_effectiveness_score"] is not None
        else "N/A"
    )
    eval_noun = "pilot" if kpis["evaluated_count"] == 1 else "pilots"
    k5.metric(
        "Avg Effectiveness Score",
        eff_val,
        f"{kpis['evaluated_count']} evaluated {eval_noun}",
        delta_color="off",
    )

    # ---------------------------------------------------------
    # PERSISTENT PINNED COMPARISON TRAY
    # ---------------------------------------------------------
    pinned_pilots = st.session_state.get("pinned_pilots", [])
    with st.container(border=True):
        tray_left, tray_actions = st.columns([5.0, 7.0])
        with tray_left:
            st.markdown(f"**📌 Compare Tray (`{len(pinned_pilots)} / {MAX_PINNED_PILOTS}`)**")
            if not pinned_pilots:
                st.caption(
                    "Inspect any pilot below and click **Pin for Comparison** to compare 2 to 4 pilots side by side."
                )
            else:
                chip_cols = st.columns(len(pinned_pilots))
                for idx, p_name in enumerate(pinned_pilots):
                    with chip_cols[idx]:
                        if st.button(f"✕ {p_name}", key=f"tray_unpin_{p_name}", width="stretch"):
                            unpin_pilot(p_name)
                            st.rerun()

        with tray_actions:
            b1, b2, b3, b4 = st.columns([1.8, 2.1, 1.6, 1.5])
            can_compare = len(pinned_pilots) >= 2
            with b1:
                if st.button(
                    f"Compare ({len(pinned_pilots)})",
                    type="primary",
                    disabled=not can_compare,
                    width="stretch",
                ):
                    render_comparison_dialog(
                        df,
                        freshness_summary["latest_date"],
                        legal_risk_data=legal_risk_data,
                        evaluations_list=evaluations_list,
                        economic_context=economic_context,
                        brand=brand_profile,
                        viability_weight_pct=active_viab_pct,
                        audit_weight_pct=active_audit_pct,
                    )
            with b2:
                exec_html = (
                    build_executive_comparison_html(
                        df,
                        pinned_pilots,
                        freshness_summary["latest_date"],
                        legal_risk_data=legal_risk_data,
                        evaluations_list=evaluations_list,
                        economic_context=economic_context,
                        brand=brand_profile,
                        viability_weight_pct=active_viab_pct,
                        audit_weight_pct=active_audit_pct,
                    )
                    if can_compare
                    else ""
                )
                st.download_button(
                    "Executive HTML",
                    data=exec_html.encode("utf-8"),
                    file_name="gbi_executive_decision_dossier.html",
                    mime="text/html",
                    disabled=not can_compare,
                    width="stretch",
                )
            with b3:
                md_brief = (
                    build_cited_comparison_markdown(
                        df, pinned_pilots, freshness_summary["latest_date"]
                    )
                    if can_compare
                    else ""
                )
                st.download_button(
                    "Brief (MD)",
                    data=md_brief.encode("utf-8"),
                    file_name="gbi_cited_comparison_brief.md",
                    mime="text/markdown",
                    disabled=not can_compare,
                    width="stretch",
                )
            with b4:
                if st.button("Clear", disabled=len(pinned_pilots) == 0, width="stretch"):
                    clear_all_pins()
                    st.rerun()

    # Active Filter Summary String
    active_parts = build_active_filter_parts(all_statuses, all_demos, all_funding)
    if not active_parts:
        filter_banner_text = (
            f"All **{len(filtered_df)} / {total_programs}** programs · No active filters"
        )
    else:
        detail = " · ".join(f"**{lbl}:** {val}" for lbl, val in active_parts)
        f_word = "filter" if len(active_parts) == 1 else "filters"
        filter_banner_text = f"**{len(active_parts)} active {f_word}** ({detail}) · **{len(filtered_df)} / {total_programs}** programs"

    # ---------------------------------------------------------
    # 4 MAIN DASHBOARD TABS
    # ---------------------------------------------------------
    tab1, tab2, tab3, tab4 = st.tabs(
        [
            "🗺️ Forecast Matrix",
            "⚙️ Software & Funding",
            "📋 National Directory",
            "🎯 Screener & Blueprints",
        ]
    )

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
            st.caption(
                "Click any pilot marker, timeline bar, or outcome score bar to inspect full provenance & evaluation details."
            )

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
                    st.write(
                        f"Map showing {len(filtered_df)} guaranteed income programs colored by {metric_lbl}."
                    )
                    st.dataframe(
                        filtered_df[["Jurisdiction", "Status", selected_metric]],
                        width="stretch",
                        hide_index=True,
                    )

        elif selected_view == "Pilot Timelines":
            if "econ_overlay_mode" not in st.session_state:
                st.session_state["econ_overlay_mode"] = (
                    "Show BLS Overlay (2018-2026)"
                    if st.session_state.get("_econ_overlay_enabled", False)
                    else "Timelines Only"
                )

            def _sync_econ_mode() -> None:
                st.session_state["_econ_overlay_enabled"] = (
                    st.session_state.get("econ_overlay_mode") == "Show BLS Overlay (2018-2026)"
                )

            st.radio(
                "BLS Economic Context Overlay (LNS14000000 Unemployment & CUSR0000SA0 CPI-U)",
                options=["Timelines Only", "Show BLS Overlay (2018-2026)"],
                horizontal=True,
                key="econ_overlay_mode",
                on_change=_sync_econ_mode,
            )
            show_econ = st.session_state["econ_overlay_mode"] == "Show BLS Overlay (2018-2026)"
            st.session_state["_econ_overlay_enabled"] = show_econ

            valid_tl_years = filtered_df["Launch_Year"].dropna()
            tl_min_yr = int(valid_tl_years.min()) if not valid_tl_years.empty else 2018
            aligned_x_start = f"{min(2018, tl_min_yr)}-01-01"

            if show_econ:
                econ_series = (
                    economic_context.get("series", []) if isinstance(economic_context, dict) else []
                )
                if not econ_series:
                    st.warning(
                        "BLS macroeconomic data (`data/economic_context.json`) is empty or unavailable. "
                        "Run the Live Government Data Refresh workflow to repopulate quarterly BLS series."
                    )
                else:
                    peak_u = max(econ_series, key=lambda pt: pt["unemployment_rate"])
                    peak_cpi = max(econ_series, key=lambda pt: pt["cpi_yoy_inflation"])
                    latest_pt = econ_series[-1]
                    em1, em2, em3 = st.columns(3)
                    em1.metric(
                        "Peak U.S. Unemployment",
                        f"{peak_u['unemployment_rate']:.1f}%",
                        f"{peak_u['quarter']} (BLS LNS14000000)",
                        delta_color="off",
                    )
                    em2.metric(
                        "Peak CPI-U Inflation (YoY)",
                        f"{peak_cpi['cpi_yoy_inflation']:.1f}%",
                        f"{peak_cpi['quarter']} (BLS CUSR0000SA0)",
                        delta_color="off",
                    )
                    em3.metric(
                        f"Latest Macro ({latest_pt['quarter']})",
                        f"{latest_pt['unemployment_rate']:.1f}% Unemp",
                        f"CPI-U YoY: {latest_pt['cpi_yoy_inflation']:.1f}%",
                        delta_color="off",
                    )
                    fig_econ = build_economic_context_figure(
                        economic_context,
                        x_start=aligned_x_start,
                        x_end="2027-12-31",
                    )
                    st.plotly_chart(fig_econ, width="stretch", key="bls_economic_context_panel")

            fig_timeline = build_pilot_timeline_figure(
                filtered_df,
                show_economic_context=False,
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
                st.write(
                    f"Pilot timelines across 2018\u20132027 covering {len(filtered_df)} programs ({breakdown})."
                )
                st.dataframe(
                    filtered_df[
                        [
                            "Jurisdiction",
                            "Status",
                            "Timeline",
                            "Timeline_Category",
                            "Disbursement_Monthly",
                            "Cohort_Size",
                        ]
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

                st.markdown(
                    f"#### Published Evaluation Findings & Reports ({len(evaluated_df)} Evaluated Pilots)"
                )
                eval_display = (
                    evaluated_df.sort_values(
                        by=["Effectiveness_Score", "Jurisdiction"], ascending=[False, True]
                    )
                    .assign(
                        Outcome_Themes_Text=lambda d: d["Outcome_Themes"].apply(
                            lambda ts: ", ".join(ts) if ts else "—"
                        )
                    )[
                        [
                            "Jurisdiction",
                            "Effectiveness_Score",
                            "Outcome_Themes_Text",
                            "Eval_Summary",
                            "Eval_Link",
                        ]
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
                        "Report URL": st.column_config.LinkColumn(
                            "Report", display_text="Open Report"
                        ),
                    },
                )

        # Comparative Analytics Row (Funding Donut + Need vs Viability Matrix)
        c_donut, c_matrix = st.columns([4, 8])
        with c_donut:
            fig_donut = build_donut_figure(filtered_df)
            st.plotly_chart(fig_donut, width="stretch", key="funding_donut_chart")
            with st.expander("Funding Distribution Table"):
                f_counts = (
                    filtered_df.groupby("Funding_Category").size().reset_index(name="Programs")
                )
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
                    filtered_df[
                        ["Jurisdiction", "Status", "Need_Index", "Viability_Score", "Cohort_Size"]
                    ],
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
            if (
                clicked_jurisdiction
                or st.session_state.get("tab1_detail_selector") not in matching_jurisdictions
            ):
                st.session_state["tab1_detail_selector"] = current_active
            chosen_loc = st.selectbox(
                "Inspect jurisdiction (synced with map, timeline, matrix, and outcome clicks):",
                options=matching_jurisdictions,
                key="tab1_detail_selector",
            )
            st.session_state["active_jurisdiction"] = chosen_loc
            render_program_details(
                df, chosen_loc, key_prefix="tab1", viability_weight_pct=active_viab_pct
            )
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
            if layer == "Intake_Partner":
                if "intake_scope_mode" not in st.session_state:
                    st.session_state["intake_scope_mode"] = st.session_state.get(
                        "_intake_scope_saved", "Software & Transfer Platforms Only"
                    )

                def _sync_intake_scope() -> None:
                    st.session_state["_intake_scope_saved"] = st.session_state["intake_scope_mode"]

                st.radio(
                    "Intake Partner Scope",
                    options=[
                        "Software & Transfer Platforms Only",
                        "All Disclosed Partners (incl. Gov & CBOs)",
                    ],
                    horizontal=True,
                    key="intake_scope_mode",
                    on_change=_sync_intake_scope,
                )
                software_only_toggle = (
                    st.session_state["intake_scope_mode"] == "Software & Transfer Platforms Only"
                )
            else:
                software_only_toggle = False
            cfg = PARTNER_LAYER_CONFIG[layer]
            st.subheader(cfg["header"])
            st.caption(cfg["subtitle"])

            fig_partner, partner_table, undisclosed_cnt = build_partner_bar_chart(
                filtered_df,
                layer,
                software_only=software_only_toggle,
            )
            disclosed_shown = (
                int(partner_table["Program Count"].sum()) if not partner_table.empty else 0
            )
            st.caption(
                f"**Sample Coverage Notice:** Showing **{disclosed_shown}** pilots with publicly "
                f"disclosed partners out of **{len(filtered_df)}** filtered records "
                f"(~150+ U.S. pilots nationwide); **{undisclosed_cnt}** undisclosed or pending-RFP "
                f"records are excluded from share counts."
            )
            st.plotly_chart(fig_partner, width="stretch", key="partner_bar_chart")

            with st.expander(f"{cfg['partner_label']} Disclosed Sample Table"):
                st.dataframe(partner_table, width="stretch", hide_index=True)

        with v_right:
            with st.container(border=True):
                st.markdown("#### 2027 Post-ARPA Funding & Procurement Reality")
                st.warning(
                    "**ARPA SLFRF Expired (Dec 31, 2026):** Federal pandemic recovery funds are "
                    "historical only and can no longer finance new 2027 pilots."
                )
                st.markdown("**1. TANF NRST & State Appropriations (2027 Public Standard)**")
                st.markdown(
                    "- **How it works:** States pair TANF Non-Recurrent Short-Term (NRST) "
                    "flexibility (e.g., Michigan Rx Kids) or dedicated state budgets "
                    "(e.g., California CDSS $35M) with Enterprise Compliance SaaS "
                    "(AidKit / FORWARD) for statutory audit trails and waiver tracking."
                )
                st.divider()
                st.markdown("**2. Permanent County & Municipal General Funds**")
                st.markdown(
                    "- **How it works:** Ongoing county/city budget lines (e.g., LA County "
                    "Breathe Foster Youth expansion) sustain post-ARPA operations using "
                    "caseworker referrals or compliance SaaS + commercial fintech rails."
                )
                st.divider()
                st.markdown("**3. Private Philanthropy & Health-System Co-Funding**")
                st.markdown(
                    "- **How it works:** Independent 501(c)(3) capital (e.g., UpTogether, "
                    "GiveDirectly, Magnolia Mother's Trust) prioritizes low-friction intake "
                    "and legally insulates pilots in states with preemption bans or gift-clause suits."
                )

    # =========================================================
    # TAB 3: NATIONAL BASIC INCOME DIRECTORY
    # =========================================================
    with tab3:
        st.subheader("National Guaranteed Basic Income (GBI / UBI) Directory")
        if sync_report:
            sbil_upd = sync_report.get("sbil_data_last_updated") or "Pending check"
            untracked = sync_report.get("sbil_untracked_pilot_slugs") or []
            exp_flags = sync_report.get("expired_active_pilot_flags") or []
            with st.expander(
                f"Monthly Automated Sync Watch · Stanford BIL Updated: {sbil_upd} · "
                f"{len(untracked)} newly spotted upstream pilots"
            ):
                st.caption(
                    f"Last automated check: `{sync_report.get('last_checked_utc', 'N/A')}` · "
                    f"ARPA expenditure cutoff: `{sync_report.get('arpa_expenditure_deadline', '2026-12-31')}`"
                )
                if untracked:
                    st.markdown(
                        "**Untracked Stanford BIL slugs spotted for next review wave:** "
                        + ", ".join(f"`{s}`" for s in untracked[:20])
                    )
                if exp_flags:
                    st.warning(
                        f"{len(exp_flags)} active pilot(s) passed their scheduled end year and "
                        "should be audited for Completed status."
                    )
        st.caption(
            "Search, sort, and export comprehensive program parameters, timelines, and administrators. "
            "Select any row to inspect full program intelligence below. Use Download Full Cited CSV "
            "to export the exact visible rows and sort order with all citation and evaluation fields."
        )

        st.session_state.setdefault("directory_search_term", "")
        st.session_state.setdefault("directory_sort_col", DIRECTORY_SORT_DEFAULT)
        st.session_state.setdefault("directory_sort_dir", "Descending")

        c_search, c_sort, c_order = st.columns([5, 3, 2])
        with c_search:
            search_term = st.text_input(
                "Search directory",
                key="directory_search_term",
                placeholder="Filter by jurisdiction, status, intake/disbursement partner, or demographic...",
                label_visibility="collapsed",
            )
        with c_sort:
            sort_col = st.selectbox(
                "Sort directory by",
                options=[DIRECTORY_SORT_DEFAULT, *TABLE_COLUMNS],
                format_func=lambda col: (
                    col if col == DIRECTORY_SORT_DEFAULT else f"Sort: {col.replace('_', ' ')}"
                ),
                key="directory_sort_col",
                label_visibility="collapsed",
            )
        with c_order:
            sort_dir = st.selectbox(
                "Sort direction",
                options=["Descending", "Ascending"],
                key="directory_sort_dir",
                disabled=(sort_col == DIRECTORY_SORT_DEFAULT),
                label_visibility="collapsed",
            )

        active_sort_col = None if sort_col == DIRECTORY_SORT_DEFAULT else sort_col
        sort_ascending = sort_dir == "Ascending"

        directory_full_df = prepare_directory_dataframe(
            filtered_df,
            search_term=search_term,
            sort_by=active_sort_col,
            sort_ascending=sort_ascending,
        )
        dir_badge = build_directory_filter_badge(
            visible_count=len(directory_full_df),
            total_count=total_programs,
            search_term=search_term,
            sort_by=active_sort_col,
            sort_ascending=sort_ascending,
            sidebar_filtered=(len(filtered_df) < total_programs),
        )
        badge_styles = {
            "green": ("#ecfdf5", "#065f46", "#a7f3d0"),
            "amber": ("#fffbeb", "#92400e", "#fde68a"),
            "red": ("#fef2f2", "#991b1b", "#fecaca"),
        }
        badge_bg, badge_fg, badge_border = badge_styles[dir_badge["tone"]]

        b_col, r_col, dl_col = st.columns([6, 3, 3])
        with b_col:
            st.markdown(
                f"""
                <div data-testid="directory-filter-badge"
                     style="display:flex;align-items:center;gap:8px;flex-wrap:wrap;
                            min-height:38px;padding:6px 12px;border-radius:8px;
                            background:{badge_bg};color:{badge_fg};border:1px solid {badge_border};
                            font-size:13px;font-weight:600;">
                  <span>{html.escape(dir_badge["count_label"])}</span>
                  <span style="opacity:0.6;">&middot;</span>
                  <span style="font-weight:500;">{html.escape(dir_badge["status_label"])}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r_col:
            st.button(
                "Reset Directory Filters",
                key="tab3_reset_btn",
                on_click=_reset_all_filters,
                width="stretch",
            )
        with dl_col:
            full_csv_bytes = _dataframe_to_csv_string(
                directory_full_df, FULL_EXPORT_COLUMNS
            ).encode("utf-8")
            st.download_button(
                f"Download Full Cited CSV ({len(FULL_EXPORT_COLUMNS)} cols)",
                data=full_csv_bytes,
                file_name=f"gbi_full_cited_directory_{len(FULL_EXPORT_COLUMNS)}cols.csv",
                mime="text/csv",
                type="primary",
                width="stretch",
            )

        df_dir = directory_full_df[TABLE_COLUMNS].copy()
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
            selected_rows = (
                sel.get("rows", []) if isinstance(sel, dict) else getattr(sel, "rows", [])
            )

        if selected_rows and 0 <= selected_rows[0] < len(df_dir):
            row_jurisdiction = str(df_dir.iloc[selected_rows[0]]["Jurisdiction"])
            st.session_state["active_jurisdiction"] = row_jurisdiction
            st.divider()
            render_program_details(
                df, row_jurisdiction, key_prefix="tab3", viability_weight_pct=active_viab_pct
            )

    # =========================================================
    # TAB 4: PROSPECTIVE COUNTY SCREENER & BLUEPRINT GENERATOR
    # =========================================================
    with tab4:
        st.subheader(
            "Prospective County Screener, Program Blueprint Generator & Historical Reanalysis"
        )
        st.caption(
            "Combines live U.S. Census ACS 5-Year, HUD Qualified Census Tracts & Opportunity Zones, "
            f"CDC PLACES 2025 health indicators, and LegiScan state legislative risk with {total_programs} verified GBI precedents."
        )

        # -----------------------------------------------------
        # 4A. NATIONWIDE PROSPECTIVE COUNTY SCREENER
        # -----------------------------------------------------
        st.markdown("### 1. Nationwide Prospective County Screener")

        if county_df.empty:
            st.info(
                "**Live county screening file (`data/county_candidates.csv`) has not been generated yet.** "
                "Upload `scripts/refresh_live_data.py` and `.github/workflows/live-data-refresh.yml`, add your "
                "`CENSUS_API_KEY`, `BLS_API_KEY`, and `LEGISCAN_API_KEY` GitHub Secrets, then click "
                "**Actions → Live Government Data Refresh → Run workflow** and merge the Pull Request. "
                "Once merged, all ~3,200+ U.S. counties will populate here automatically. "
                "You can still use the **Program Blueprint Generator** and **Historical Reanalysis** tools below right now."
            )
            screened_counties = pd.DataFrame()
        else:
            with st.container(border=True):
                sc1, sc2, sc3, sc4 = st.columns([3, 3, 3, 3])
                all_states = sorted(
                    s for s in county_df["State_Abbr"].dropna().unique().tolist() if s
                )
                with sc1:
                    selected_states = st.multiselect(
                        "Filter by State",
                        options=all_states,
                        placeholder="All U.S. states & territories",
                        key="screener_states",
                    )
                with sc2:
                    min_pop = st.selectbox(
                        "Minimum County Population",
                        options=[0, 25_000, 50_000, 100_000, 250_000, 500_000],
                        index=2,
                        format_func=lambda n: (
                            "All counties (no min)" if n == 0 else f"≥ {n:,} residents"
                        ),
                        key="screener_min_pop",
                    )
                with sc3:
                    legal_filter = st.selectbox(
                        "State Legal Climate",
                        options=[
                            "Exclude Statutory Bans & Injunctions",
                            "Neutral / Low Risk Only",
                            "Show All Legal Climates",
                        ],
                        index=0,
                        key="screener_legal_filter",
                    )
                with sc4:
                    st.session_state.setdefault("screener_exclude_existing", True)
                    st.session_state.setdefault("screener_cdc_weight", False)
                    exclude_existing = st.checkbox(
                        "Exclude counties with existing tracked pilots",
                        key="screener_exclude_existing",
                    )
                    include_cdc_weight = st.checkbox(
                        "Blend CDC PLACES health context (15%) into Need Index",
                        help="Off = CDC PLACES uninsured & mental distress shown strictly as context; On = 85% Census/HUD Need + 15% CDC PLACES percentile.",
                        key="screener_cdc_weight",
                    )

            weighted_counties = apply_optional_cdc_health_weighting(
                county_df,
                include_cdc_in_need=include_cdc_weight,
                viability_weight_pct=active_viab_pct,
            )
            weighted_counties["Has_Tracked_Pilot"] = flag_existing_pilot_overlap(
                weighted_counties, df
            )

            mask = weighted_counties["Population"].fillna(0) >= min_pop
            if selected_states:
                mask &= weighted_counties["State_Abbr"].isin(selected_states)
            if legal_filter == "Exclude Statutory Bans & Injunctions":
                mask &= weighted_counties["Computed_Viability_Score"] >= 50.0
            elif legal_filter == "Neutral / Low Risk Only":
                mask &= weighted_counties["Computed_Viability_Score"] >= 80.0
            if exclude_existing:
                mask &= ~weighted_counties["Has_Tracked_Pilot"]

            screened_counties = (
                weighted_counties[mask]
                .sort_values(
                    by=["Active_Opportunity_Score", "Active_Need_Index"], ascending=[False, False]
                )
                .reset_index(drop=True)
            )

            sk1, sk2, sk3, sk4 = st.columns(4)
            sk1.metric(
                "Candidate Counties",
                f"{len(screened_counties):,}",
                f"of {len(county_df):,} total",
                delta_color="off",
            )
            sk2.metric(
                "Median Need Index",
                f"{screened_counties['Active_Need_Index'].median():.1f}"
                if not screened_counties.empty
                else "N/A",
                "15% CDC weighted" if include_cdc_weight else "Census ACS + HUD QCT/OZ",
                delta_color="off",
            )
            sk3.metric(
                "Median Viability",
                f"{screened_counties['Computed_Viability_Score'].median():.1f}"
                if not screened_counties.empty
                else "N/A",
                "State legal & waiver baseline",
                delta_color="off",
            )
            cdc_mhlth_med = screened_counties["CDC_Mental_Distress_Pct"].dropna()
            sk4.metric(
                "Median CDC Mental Distress",
                f"{cdc_mhlth_med.median():.1f}%" if not cdc_mhlth_med.empty else "N/A",
                "CDC PLACES 2025 (context)",
                delta_color="off",
            )

            fig_screener = build_county_screener_scatter(screened_counties, max_points=250)
            st.plotly_chart(fig_screener, width="stretch", key="county_screener_scatter")

            display_cols = [
                "FIPS",
                "County_Name",
                "State_Abbr",
                "Population",
                "Active_Opportunity_Score",
                "Active_Need_Index",
                "Computed_Viability_Score",
                "Child_Poverty_Rate_Pct",
                "Severe_Rent_Burden_50Plus_Pct",
                "QCT_Tract_Count",
                "OZ_Tract_Count",
                "HUD_FMR_2BR",
                "HUD_IL50_4Person",
                "CDC_Uninsured_18_64_Pct",
                "CDC_Mental_Distress_Pct",
                "State_Legal_Status",
                "Recommended_Funding_Wrapper",
            ]
            st.dataframe(
                screened_counties[[c for c in display_cols if c in screened_counties.columns]].head(
                    200
                ),
                width="stretch",
                hide_index=True,
            )
            st.download_button(
                "Download Screened Counties (CSV)",
                data=screened_counties.to_csv(index=False).encode("utf-8"),
                file_name="gbi_prospective_county_candidates.csv",
                mime="text/csv",
            )

        st.divider()

        # -----------------------------------------------------
        # 4B. PROGRAM ARCHITECTURE & BLUEPRINT GENERATOR
        # -----------------------------------------------------
        st.markdown("### 2. Program Architecture & Blueprint Generator")
        st.caption(
            "Select a prospective county (or state) and design parameters to generate a deterministic, "
            "legally vetted program architecture grounded in live federal baselines and verified GBI precedents."
        )

        with st.container(border=True):
            bp_c1, bp_c2, bp_c3 = st.columns(3)
            selected_county_row = None

            with bp_c1:
                if not screened_counties.empty:
                    county_choices = screened_counties["County_Name"].tolist()
                    chosen_county_name = st.selectbox(
                        "Target Prospective County",
                        options=county_choices,
                        index=0,
                        key="bp_county_select",
                    )
                    selected_county_row = screened_counties[
                        screened_counties["County_Name"] == chosen_county_name
                    ].iloc[0]
                    bp_target_name = str(selected_county_row["County_Name"])
                    bp_state_abbr = str(selected_county_row["State_Abbr"])
                else:
                    avail_states = sorted(
                        (legal_risk_data.get("states") or BASELINE_STATE_LEGAL_RISK).keys()
                    )
                    default_st_idx = avail_states.index("PA") if "PA" in avail_states else 0
                    bp_state_abbr = st.selectbox(
                        "Target State (Preview Mode)",
                        options=avail_states,
                        index=default_st_idx,
                        key="bp_state_fallback",
                    )
                    custom_loc = st.text_input(
                        "Target County / Municipality Name",
                        value=f"Prospective County, {bp_state_abbr}",
                        key="bp_custom_loc",
                    )
                    bp_target_name = custom_loc.strip() or f"Prospective Area, {bp_state_abbr}"

                bp_demo = st.selectbox(
                    "Target Demographic",
                    options=sorted(all_demos),
                    index=0,
                    key="bp_demo_select",
                )

            with bp_c2:
                bp_funding = st.selectbox(
                    "2027 Funding Pathway (Post-ARPA)",
                    options=[
                        "TANF NRST (Maternal / Family Hardship)",
                        "Dedicated State Appropriation",
                        "Permanent County / Municipal General Fund",
                        "Public / Private Mix",
                        "Private Philanthropy",
                    ],
                    index=3,
                    key="bp_funding_select",
                )
                bp_cohort = st.number_input(
                    "Target Cohort Size (Recipients)",
                    min_value=25,
                    max_value=10_000,
                    value=250,
                    step=25,
                    key="bp_cohort_input",
                )

            with bp_c3:
                bp_monthly = st.slider(
                    "Monthly Transfer ($/mo)",
                    min_value=350,
                    max_value=1000,
                    value=500,
                    step=50,
                    format="$%d",
                    key="bp_monthly_slider",
                )
                bp_duration = st.selectbox(
                    "Program Duration (Months)",
                    options=[12, 18, 24, 36],
                    index=1,
                    key="bp_duration_select",
                )

        blueprint = recommend_program_architecture(
            target_name=bp_target_name,
            state_abbr=bp_state_abbr,
            target_demographic=bp_demo,
            desired_funding=bp_funding,
            cohort_size=int(bp_cohort),
            monthly_payment=int(bp_monthly),
            duration_months=int(bp_duration),
            legal_risk_data=legal_risk_data,
            programs_df=df,
            evaluations_list=evaluations_list,
            county_row=selected_county_row,
        )

        bm1, bm2, bm3, bm4 = st.columns(4)
        bm1.metric(
            "Direct Cash (100%)",
            _format_compact_usd(blueprint["direct_transfer_usd"]),
            f"Exact: ${blueprint['direct_transfer_usd']:,}",
            delta_color="off",
        )
        bm2.metric(
            "Est. Admin (10\u201315%)",
            _format_compact_usd_range(blueprint["admin_low_usd"], blueprint["admin_high_usd"]),
            f"${blueprint['admin_low_usd']:,}\u2013${blueprint['admin_high_usd']:,}",
            delta_color="off",
        )
        bm3.metric(
            "Total Capital",
            _format_compact_usd_range(blueprint["total_low_usd"], blueprint["total_high_usd"]),
            f"${blueprint['total_low_usd']:,}\u2013${blueprint['total_high_usd']:,}",
            delta_color="off",
        )
        legal_short = {
            "CRITICAL": "Blocked / Suit",
            "ELEVATED": "Elevated Risk",
            "LOW": "Viable (Low)",
        }.get(blueprint["legal_severity"], blueprint["legal_severity"])
        bm4.metric(
            "State Legal Risk",
            legal_short,
            blueprint["legal_status"],
            delta_color="off",
        )

        if blueprint["legal_severity"] == "CRITICAL":
            st.error(
                f"**Legal & Preemption Guardrail ({blueprint['state_abbr']}):** {blueprint['legal_note']} "
                f"**Recommended Wrapper:** {blueprint['recommended_wrapper']}"
            )
        elif blueprint["legal_severity"] == "ELEVATED":
            st.warning(
                f"**Elevated Legal Scrutiny ({blueprint['state_abbr']}):** {blueprint['legal_note']} "
                f"**Recommended Wrapper:** {blueprint['recommended_wrapper']}"
            )
        else:
            st.success(
                f"**Legal Viability ({blueprint['state_abbr']}):** {blueprint['legal_note']} "
                f"**Recommended Wrapper:** {blueprint['recommended_wrapper']}"
            )

        arch_left, arch_right = st.columns(2)
        with arch_left:
            with st.container(border=True):
                st.markdown("#### Recommended Tech & Disbursement Stack")
                st.markdown(f"- **Intake & Compliance:** {blueprint['intake_arch']}")
                st.markdown(f"- **Disbursement Rail:** {blueprint['disbursement_arch']}")
                if blueprint["active_bills"]:
                    st.markdown("#### Tracked State Bills (LegiScan LLC, CC BY 4.0)")
                    for bill in blueprint["active_bills"][:5]:
                        b_num = bill.get("bill_number") or "Bill"
                        b_title = bill.get("title") or ""
                        b_act = bill.get("last_action") or ""
                        b_url = bill.get("url") or ""
                        if _is_safe_http_url(b_url):
                            st.markdown(
                                f"- **[{b_num}]({b_url})**: {b_title} *(Last action: {b_act})*"
                            )
                        else:
                            st.markdown(f"- **{b_num}**: {b_title} *(Last action: {b_act})*")

        with arch_right:
            with st.container(border=True):
                st.markdown("#### Pre-Launch Benefits-Cliff & Waiver Checklist")
                for item in blueprint["waiver_checklist"]:
                    st.markdown(f"- {item}")

        st.markdown("#### Closest Verified Precedent Pilots")
        prec_cols = st.columns(max(1, len(blueprint["precedents"])))
        for idx, prec in enumerate(blueprint["precedents"]):
            with prec_cols[idx]:
                with st.container(border=True):
                    st.markdown(f"**{prec['jurisdiction']}**")
                    st.caption(
                        f"Match: {prec['match_score']:.0f}/100 · {prec['status']} · {prec['funding_category']}"
                    )
                    cohort_disp = (
                        f"{prec['cohort_size']:,}" if prec["cohort_size"] is not None else "N/A"
                    )
                    st.markdown(
                        f"- **Demographic:** {prec['demographic']}\n"
                        f"- **Scale:** {cohort_disp} @ {prec['disbursement_monthly']}\n"
                        f"- **Stack:** `{prec['intake_partner']}` → `{prec['disbursement_partner']}`"
                    )
                    if _is_populated(prec.get("eval_summary")):
                        st.success(str(prec["eval_summary"]))
                    if _is_safe_http_url(prec.get("eval_link")):
                        st.markdown(f"[Official Evaluation Report]({prec['eval_link']})")
                    elif _is_safe_http_url(prec.get("source_url")):
                        st.markdown(f"[Program Source]({prec['source_url']})")

        bp_md = build_blueprint_markdown(blueprint, legal_risk_data)
        bp_html = build_blueprint_html(blueprint, legal_risk_data, brand=brand_profile)
        slug = re.sub(r"[^a-z0-9]+", "_", bp_target_name.lower()).strip("_") or "blueprint"
        dl_html_col, dl_md_col = st.columns(2)
        with dl_html_col:
            st.download_button(
                "Download Executive Blueprint Dossier (HTML)",
                data=bp_html.encode("utf-8"),
                file_name=f"gbi_blueprint_{slug}.html",
                mime="text/html",
                type="primary",
                width="stretch",
            )
        with dl_md_col:
            st.download_button(
                "Download Cited Blueprint Memo (Markdown)",
                data=bp_md.encode("utf-8"),
                file_name=f"gbi_blueprint_{slug}.md",
                mime="text/markdown",
                width="stretch",
            )

        st.divider()

        # -----------------------------------------------------
        # 4C. HISTORICAL REANALYSIS & EVIDENCE REGISTRY
        # -----------------------------------------------------
        st.markdown("### 3. Historical Program Reanalysis & Evidence Registry")

        r_left, r_right = st.columns([7, 5])
        with r_left:
            reanalysis_df = build_reanalysis_table(df, evaluations_list)
            if reanalysis_df.empty:
                st.info(
                    "Upload `data/pilot_evaluations.json` (and run `scripts/extract_eval_pdf.py` on new reports) "
                    "to populate the normalized quantitative evaluation registry."
                )
            else:
                st.dataframe(
                    reanalysis_df,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "Est. Direct Outlay ($)": st.column_config.NumberColumn(format="$%d"),
                        "Report URL": st.column_config.LinkColumn("Report", display_text="Open"),
                    },
                )

        with r_right:
            mode_counts = (
                df.groupby(["Funding_Category", "Status"]).size().reset_index(name="Programs")
            )
            fig_modes = px.bar(
                mode_counts,
                x="Funding_Category",
                y="Programs",
                color="Status",
                barmode="stack",
                title="Historical Outcomes by Funding Mechanism",
                color_discrete_map=STATUS_COLOR_MAP,
                labels={"Funding_Category": "Funding Source", "Programs": "Verified Pilots"},
            )
            fig_modes.update_layout(
                height=360,
                margin={"r": 12, "t": 44, "l": 12, "b": 60},
                paper_bgcolor="rgba(0,0,0,0)",
                plot_bgcolor="rgba(0,0,0,0)",
                legend={
                    "orientation": "h",
                    "yanchor": "top",
                    "y": -0.28,
                    "xanchor": "center",
                    "x": 0.5,
                },
            )
            st.plotly_chart(fig_modes, width="stretch", key="reanalysis_funding_status_chart")

        # Mandatory Attribution Footer (CC BY 4.0 LegiScan + Federal Open Data)
        st.caption(
            "Data Attribution: U.S. Census Bureau ACS 5-Year API; U.S. Bureau of Labor Statistics (BLS); "
            "HUD ArcGIS FeatureServers (Qualified Census Tracts & Opportunity Zones); "
            "CDC PLACES County Data (2025 Release); State legislative tracking powered by "
            "[LegiScan LLC](https://legiscan.com/) under Creative Commons Attribution 4.0 (CC BY 4.0)."
        )

    # Sync non-default URL query parameters at end of rerun
    sync_query_params(all_statuses)


if __name__ == "__main__":
    main()
