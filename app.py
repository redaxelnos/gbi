import contextlib
import csv
import datetime
import io
import json
import os
import re
from collections.abc import Sequence
from urllib.parse import parse_qs, urlencode, urlparse

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import ALL, ClientsideFunction, Input, Output, State, ctx, dash_table, dcc, html
from dash.exceptions import PreventUpdate
from plotly.subplots import make_subplots

from a11y_helpers import (
    accessible_graph_region,
    acronym_badge,
    decorative_icon,
    live_region,
    render_accessible_table,
    render_summary_text,
    semantic_heading,
)
from benefits_cliff import (
    DEFAULT_EARNED_INCOME as CLIFF_DEFAULT_EARNED_INCOME,
)
from benefits_cliff import (
    DEFAULT_HOUSEHOLD_SIZE as CLIFF_DEFAULT_HOUSEHOLD_SIZE,
)
from benefits_cliff import (
    DEFAULT_RULE_MODE as CLIFF_DEFAULT_RULE_MODE,
)
from benefits_cliff import (
    DEFAULT_STATE as CLIFF_DEFAULT_STATE,
)
from benefits_cliff import (
    DEFAULT_STIPEND as CLIFF_DEFAULT_STIPEND,
)
from benefits_cliff import (
    EARNED_INCOME_STEP as CLIFF_EARNED_INCOME_STEP,
)
from benefits_cliff import (
    HOUSEHOLD_SIZE_OPTIONS as CLIFF_HOUSEHOLD_SIZE_OPTIONS,
)
from benefits_cliff import (
    MAX_EARNED_INCOME as CLIFF_MAX_EARNED_INCOME,
)
from benefits_cliff import (
    MAX_STIPEND as CLIFF_MAX_STIPEND,
)
from benefits_cliff import (
    MIN_EARNED_INCOME as CLIFF_MIN_EARNED_INCOME,
)
from benefits_cliff import (
    MIN_STIPEND as CLIFF_MIN_STIPEND,
)
from benefits_cliff import (
    build_benefits_cliff_breakdown_table,
    build_benefits_cliff_curve_df,
    build_benefits_cliff_figure,
    build_benefits_cliff_summary_text,
    calculate_household_snapshot,
    extract_pilot_stipend,
    extract_state_from_jurisdiction,
    get_state_options,
    infer_household_size,
    load_benefit_rules,
    normalize_earned_income,
    normalize_household_size,
    normalize_rule_mode,
    normalize_state_code,
    normalize_stipend,
    simulate_income_curve,
)
from theme_tokens import (
    ACCESSIBLE_CHART_PALETTE,
    ACCESSIBLE_PLASMA_SCALE,
    ACCESSIBLE_REDS_SCALE,
    ACCESSIBLE_VIRIDIS_SCALE,
    MAP_HALO_COLOR,
    MAP_HALO_OPACITY,
    MAP_HALO_SIZE_DELTA,
    MAP_MARKER_OPACITY,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, "gbi_master_database.csv")
ECONOMIC_CONTEXT_FILENAME = os.path.join(BASE_DIR, "data", "economic_context.json")
STALE_THRESHOLD_DAYS = 180

REQUIRED_COLUMNS = (
    "Jurisdiction",
    "State",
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
    "Preemption_Risk",
    "Preemption_Penalty",
    "Waiver_Exposure",
    "Waiver_Penalty",
    "Rationale",
    "Eval_Link",
    "Last_Verified_Date",
    "Source_URL",
)

FULL_EXPORT_COLUMNS: tuple[str, ...] = (
    "Jurisdiction",
    "State",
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
    "Preemption_Risk",
    "Preemption_Penalty",
    "Waiver_Exposure",
    "Waiver_Penalty",
    "Rationale",
    "Deployment_Playbook",
    "Effectiveness_Score",
    "Eval_Summary",
    "Eval_Link",
    "Eval_Link_Status",
    "Last_Verified_Date",
    "Source_URL",
    "Source_Link_Status",
    "Opportunity_Score",
)

TIMELINE_PRESENT_END_DATE = datetime.date(2026, 12, 31)
PAYMENT_RANGE_MIN = 350
PAYMENT_RANGE_MAX = 1000
DEFAULT_PAYMENT_RANGE = [PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX]
COHORT_RANGE_MIN = 25
COHORT_RANGE_MAX = 5000
DEFAULT_COHORT_RANGE = [COHORT_RANGE_MIN, COHORT_RANGE_MAX]
LAUNCH_YEAR_MIN = 2018
LAUNCH_YEAR_MAX = 2027
DEFAULT_LAUNCH_YEAR_RANGE = [LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX]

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
    """Parse a dataset Timeline string into structured dates, launch year, category, and milestone flag."""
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

    # Fallback: extract any 4-digit year so no record is dropped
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


DEFAULT_ESTIMATOR_COHORT = 100
DEFAULT_ESTIMATOR_PAYMENT = 500
DEFAULT_ESTIMATOR_DURATION = 24
DEFAULT_ESTIMATOR_OVERHEAD = 12


def format_compact_currency(amount: float) -> str:
    """Format a USD dollar figure compactly for KPI cards and peer chips (e.g., $89.4M, $785K)."""
    abs_val = abs(float(amount))
    sign = "-" if amount < 0 else ""
    if abs_val >= 1_000_000_000:
        return f"{sign}${abs_val / 1_000_000_000:.2f}B"
    if abs_val >= 1_000_000:
        return f"{sign}${abs_val / 1_000_000:.1f}M"
    if abs_val >= 10_000:
        return f"{sign}${abs_val / 1_000:,.0f}K"
    return f"{sign}${abs_val:,.0f}"


def format_currency_range(low: float, high: float, suffix: str = "") -> str:
    """Format a single USD figure or min-to-max range for tiered disbursements."""
    low_int = round(float(low))
    high_int = round(float(high))
    if low_int == high_int:
        return f"${low_int:,}{suffix}"
    return f"${low_int:,}\u2013${high_int:,}{suffix}"


def _extract_monthly_bounds(row) -> tuple[float | None, float | None]:
    """Return numeric (min_monthly, max_monthly) bounds for a pilot row."""
    min_raw = row.get("Monthly_Amount_Min") if hasattr(row, "get") else None
    max_raw = row.get("Monthly_Amount_Max") if hasattr(row, "get") else None

    min_val = float(min_raw) if min_raw is not None and pd.notna(min_raw) else None
    max_val = float(max_raw) if max_raw is not None and pd.notna(max_raw) else None

    if min_val is not None and max_val is not None:
        return (min(min_val, max_val), max(min_val, max_val))
    if min_val is not None:
        return (min_val, min_val)
    if max_val is not None:
        return (max_val, max_val)

    raw_disb = row.get("Disbursement_Monthly") if hasattr(row, "get") else None
    parsed_amt, _ = parse_monthly_disbursement(raw_disb)
    if parsed_amt is not None and parsed_amt > 0:
        return (parsed_amt, parsed_amt)
    return (None, None)


def compute_pilot_fiscal_metrics(
    row,
    reference_date: datetime.date | None = None,
) -> dict:
    """Derive duration, direct cash outlay, annualized run-rate, and per-recipient transfer."""
    raw_timeline = row.get("Timeline") if hasattr(row, "get") else None
    parsed_tl = parse_timeline_entry(raw_timeline, reference_date=reference_date)
    tl_category = parsed_tl["Timeline_Category"]
    tl_start = parsed_tl["Timeline_Start"]
    tl_end = parsed_tl["Timeline_End"]

    raw_cohort = row.get("Cohort_Size") if hasattr(row, "get") else None
    cohort_size = None
    if raw_cohort is not None and pd.notna(raw_cohort):
        try:
            cohort_num = float(raw_cohort)
            if cohort_num > 0:
                cohort_size = cohort_num
        except (TypeError, ValueError):
            cohort_size = None

    min_amt, max_amt = _extract_monthly_bounds(row)
    has_payment = min_amt is not None and max_amt is not None and min_amt > 0 and max_amt > 0
    is_tiered = bool(has_payment and round(min_amt) != round(max_amt))
    mid_amt = ((min_amt + max_amt) / 2.0) if has_payment else None

    duration_months: int | None = None
    if tl_category == "Completed" and tl_start is not None and tl_end is not None:
        months = (tl_end.year - tl_start.year) * 12 + (tl_end.month - tl_start.month) + 1
        duration_months = max(1, int(months))

    direct_min = direct_max = direct_mid = None
    annual_min = annual_max = annual_mid = None
    per_recip_min = per_recip_max = per_recip_mid = None

    if tl_category == "Completed" and duration_months is not None:
        duration_display = f"{duration_months} months"
        outlay_label = "Est. Direct Cash Outlay"
        if has_payment and cohort_size is not None:
            direct_min = cohort_size * min_amt * duration_months
            direct_max = cohort_size * max_amt * duration_months
            direct_mid = cohort_size * mid_amt * duration_months
            per_recip_min = min_amt * duration_months
            per_recip_max = max_amt * duration_months
            per_recip_mid = mid_amt * duration_months
            outlay_display = format_currency_range(direct_min, direct_max)
            per_recipient_display = format_currency_range(per_recip_min, per_recip_max)
            comparison_outlay_display = f"{outlay_display} (Direct Outlay)"
        else:
            outlay_display = "TBD"
            per_recipient_display = "TBD"
            comparison_outlay_display = "TBD"
    elif tl_category == "Ongoing":
        duration_display = "Ongoing"
        outlay_label = "Annualized Run-Rate"
        if has_payment and cohort_size is not None:
            annual_min = cohort_size * min_amt * 12
            annual_max = cohort_size * max_amt * 12
            annual_mid = cohort_size * mid_amt * 12
            per_recip_min = min_amt * 12
            per_recip_max = max_amt * 12
            per_recip_mid = mid_amt * 12
            outlay_display = format_currency_range(annual_min, annual_max, suffix="/yr")
            per_recipient_display = format_currency_range(
                per_recip_min, per_recip_max, suffix="/yr"
            )
            comparison_outlay_display = f"{outlay_display} (Annualized Run-Rate)"
        else:
            outlay_display = "TBD"
            per_recipient_display = "TBD"
            comparison_outlay_display = "TBD"
    elif tl_category == "Halted":
        duration_display = "Halted"
        outlay_label = "Annualized Run-Rate (Halted)"
        if has_payment and cohort_size is not None:
            annual_min = cohort_size * min_amt * 12
            annual_max = cohort_size * max_amt * 12
            annual_mid = cohort_size * mid_amt * 12
            per_recip_min = min_amt * 12
            per_recip_max = max_amt * 12
            per_recip_mid = mid_amt * 12
            outlay_display = format_currency_range(annual_min, annual_max, suffix="/yr")
            per_recipient_display = format_currency_range(
                per_recip_min, per_recip_max, suffix="/yr"
            )
            comparison_outlay_display = f"{outlay_display} (Halted)"
        else:
            outlay_display = "TBD"
            per_recipient_display = "TBD"
            comparison_outlay_display = "TBD"
    elif tl_category == "Proposed":
        duration_display = "Proposed"
        outlay_label = "Est. Direct Cash Outlay"
        outlay_display = "TBD (Model below)"
        per_recipient_display = "TBD (Model below)"
        comparison_outlay_display = "TBD"
    else:
        duration_display = "N/A"
        outlay_label = "Est. Direct Cash Outlay"
        outlay_display = "TBD" if not has_payment else "N/A"
        per_recipient_display = "TBD" if not has_payment else "N/A"
        comparison_outlay_display = outlay_display

    return {
        "Timeline_Category": tl_category,
        "Duration_Months": duration_months,
        "Direct_Cash_Outlay": direct_mid,
        "Direct_Cash_Outlay_Min": direct_min,
        "Direct_Cash_Outlay_Max": direct_max,
        "Annualized_Run_Rate": annual_mid,
        "Annualized_Run_Rate_Min": annual_min,
        "Annualized_Run_Rate_Max": annual_max,
        "Per_Recipient_Transfer": per_recip_mid,
        "Per_Recipient_Transfer_Min": per_recip_min,
        "Per_Recipient_Transfer_Max": per_recip_max,
        "Is_Tiered": is_tiered,
        "Is_TBD": not has_payment,
        "Duration_Display": duration_display,
        "Outlay_Label": outlay_label,
        "Outlay_Display": outlay_display,
        "Comparison_Outlay_Display": comparison_outlay_display,
        "Per_Recipient_Display": per_recipient_display,
    }


def find_closest_peer_pilots(
    target_outlay: float,
    exclude_jurisdiction: str | None = None,
    limit: int = 2,
) -> list[dict]:
    """Return the closest fixed-term Completed peer pilots by estimated direct cash outlay."""
    if target_outlay is None or target_outlay <= 0:
        return []
    candidates: list[dict] = []
    for _, row in df.iterrows():
        jurisdiction = str(row.get("Jurisdiction", "")).strip()
        if not jurisdiction or (exclude_jurisdiction and jurisdiction == exclude_jurisdiction):
            continue
        metrics = compute_pilot_fiscal_metrics(row)
        outlay = metrics["Direct_Cash_Outlay"]
        if metrics["Timeline_Category"] != "Completed" or outlay is None or outlay <= 0:
            continue
        candidates.append(
            {
                "jurisdiction": jurisdiction,
                "outlay": outlay,
                "outlay_compact": format_compact_currency(outlay),
                "outlay_display": metrics["Outlay_Display"],
                "duration_months": metrics["Duration_Months"],
                "cohort_size": round(float(row["Cohort_Size"]))
                if pd.notna(row.get("Cohort_Size"))
                else 0,
                "diff": abs(outlay - target_outlay),
            }
        )
    candidates.sort(key=lambda item: (item["diff"], item["jurisdiction"]))
    return candidates[: max(0, int(limit))]


def get_estimator_defaults_for_pilot(jurisdiction: str | None) -> tuple[int, float, int, float]:
    """Return default (cohort, monthly_payment, duration_months, overhead_pct) for a pilot."""
    if not isinstance(jurisdiction, str) or not jurisdiction.strip():
        return (
            DEFAULT_ESTIMATOR_COHORT,
            DEFAULT_ESTIMATOR_PAYMENT,
            DEFAULT_ESTIMATOR_DURATION,
            DEFAULT_ESTIMATOR_OVERHEAD,
        )
    matches = df[df["Jurisdiction"] == jurisdiction]
    if matches.empty:
        return (
            DEFAULT_ESTIMATOR_COHORT,
            DEFAULT_ESTIMATOR_PAYMENT,
            DEFAULT_ESTIMATOR_DURATION,
            DEFAULT_ESTIMATOR_OVERHEAD,
        )
    row = matches.iloc[0]
    raw_cohort = row.get("Cohort_Size")
    cohort = (
        max(1, round(float(raw_cohort)))
        if raw_cohort is not None and pd.notna(raw_cohort) and float(raw_cohort) > 0
        else DEFAULT_ESTIMATOR_COHORT
    )

    min_amt, max_amt = _extract_monthly_bounds(row)
    if min_amt is not None and max_amt is not None and min_amt > 0:
        monthly_payment = round((min_amt + max_amt) / 2.0)
    else:
        monthly_payment = DEFAULT_ESTIMATOR_PAYMENT

    metrics = compute_pilot_fiscal_metrics(row)
    duration = (
        metrics["Duration_Months"]
        if metrics["Duration_Months"] is not None and metrics["Duration_Months"] > 0
        else DEFAULT_ESTIMATOR_DURATION
    )

    return (cohort, monthly_payment, duration, DEFAULT_ESTIMATOR_OVERHEAD)


def calculate_budget_estimate(
    cohort,
    monthly_payment,
    duration_months,
    overhead_pct,
    jurisdiction: str | None = None,
) -> dict:
    """Compute live pilot budget totals, closest peer pilots, and plain-text summary."""

    def _to_number(val, fallback: float) -> float:
        if val is None or val == "":
            return fallback
        try:
            num = float(val)
            return num if np.isfinite(num) else fallback
        except (TypeError, ValueError):
            return fallback

    cohort_val = max(0, round(_to_number(cohort, 0)))
    payment_val = max(0.0, _to_number(monthly_payment, 0.0))
    duration_val = max(0, round(_to_number(duration_months, 0)))
    overhead_val = min(100.0, max(0.0, _to_number(overhead_pct, 0.0)))

    is_valid = cohort_val > 0 and payment_val > 0 and duration_val > 0
    direct_cash = cohort_val * payment_val * duration_val if is_valid else 0.0
    admin_cost = direct_cash * (overhead_val / 100.0) if is_valid else 0.0
    total_budget = direct_cash + admin_cost if is_valid else 0.0
    per_recipient = payment_val * duration_val if is_valid else 0.0

    peers = (
        find_closest_peer_pilots(direct_cash, exclude_jurisdiction=jurisdiction, limit=2)
        if is_valid
        else []
    )

    pilot_label = (
        jurisdiction.strip()
        if isinstance(jurisdiction, str) and jurisdiction.strip()
        else "Custom Pilot"
    )
    if is_valid:
        peer_text = (
            ", ".join(f"{p['jurisdiction']} ({p['outlay_compact']})" for p in peers)
            if peers
            else "None"
        )
        summary_text = (
            f"Pilot Budget Estimate - {pilot_label}\n"
            f"Inputs: {cohort_val:,} participants | ${payment_val:,.0f}/mo | "
            f"{duration_val} months | {overhead_val:g}% admin overhead\n"
            f"Direct Cash Outlay: ${direct_cash:,.0f}\n"
            f"Admin Overhead ({overhead_val:g}%): ${admin_cost:,.0f}\n"
            f"Total Program Budget: ${total_budget:,.0f}\n"
            f"Per-Recipient Transfer: ${per_recipient:,.0f}\n"
            f"Closest Peer Pilots: {peer_text}"
        )
    else:
        summary_text = ""

    return {
        "is_valid": is_valid,
        "jurisdiction": pilot_label,
        "cohort": cohort_val,
        "monthly_payment": payment_val,
        "duration_months": duration_val,
        "overhead_pct": overhead_val,
        "direct_cash_outlay": direct_cash,
        "admin_cost": admin_cost,
        "total_program_budget": total_budget,
        "per_recipient_transfer": per_recipient,
        "closest_peers": peers,
        "summary_text": summary_text,
    }


def build_budget_estimator_results(estimate: dict) -> html.Div:
    """Render live budget totals and closest peer pilots for the Pilot Budget Estimator."""
    if not estimate.get("is_valid"):
        return html.Div(
            dbc.Alert(
                "Enter positive values for Cohort Size, Monthly Payment, and Duration to calculate a budget estimate.",
                color="warning",
                className="py-2 px-3 mb-0 small",
            )
        )

    direct_str = f"${estimate['direct_cash_outlay']:,.0f}"
    admin_str = f"${estimate['admin_cost']:,.0f}"
    total_str = f"${estimate['total_program_budget']:,.0f}"
    per_recip_str = f"${estimate['per_recipient_transfer']:,.0f}"
    overhead_label = f"Admin Overhead ({estimate['overhead_pct']:g}%)"

    totals_box = html.Div(
        [
            html.Div(
                [
                    html.Span("Direct Cash Outlay", className="text-muted"),
                    html.Span(direct_str, className="fw-semibold text-dark"),
                ],
                className="d-flex justify-content-between align-items-center mb-1",
            ),
            html.Div(
                [
                    html.Span(overhead_label, className="text-muted"),
                    html.Span(admin_str, className="fw-semibold text-dark"),
                ],
                className="d-flex justify-content-between align-items-center mb-1",
            ),
            html.Div(
                [
                    html.Span("Per-Recipient Transfer", className="text-muted"),
                    html.Span(per_recip_str, className="fw-semibold text-dark"),
                ],
                className="d-flex justify-content-between align-items-center mb-2",
            ),
            html.Div(
                [
                    html.Span("Total Program Budget", className="fw-bold text-dark"),
                    html.Span(total_str, className="fw-bold text-success fs-6"),
                ],
                className="d-flex justify-content-between align-items-center pt-2 border-top",
            ),
        ],
        className="bg-light border rounded p-2 small mb-3",
    )

    peers = estimate.get("closest_peers", [])
    peer_cards = [
        dbc.Col(
            html.Div(
                [
                    html.Div(
                        peer["jurisdiction"],
                        className="fw-semibold text-dark text-truncate",
                        title=peer["jurisdiction"],
                    ),
                    html.Div(
                        f"{peer['outlay_compact']} · {peer['duration_months']} mo",
                        className="text-muted",
                        style={"fontSize": "0.75rem"},
                    ),
                ],
                className="bg-light border rounded px-2 py-1 h-100",
            ),
            width=6,
        )
        for peer in peers
    ]

    peers_block = html.Div(
        [
            html.Div(
                "Closest Peer Pilots by Outlay",
                className="text-muted fw-bold text-uppercase mb-1",
                style={"fontSize": "0.72rem", "letterSpacing": "0.04em"},
            ),
            dbc.Row(peer_cards, className="g-2")
            if peer_cards
            else html.Div("No completed peer pilots available.", className="small text-muted"),
        ],
        className="mb-3",
    )

    return html.Div([totals_box, peers_block])


OUTCOME_THEMES: tuple[str, ...] = (
    "Housing Stability",
    "Food Security",
    "Employment",
    "Mental Health and Stress",
    "Debt and Savings",
    "Healthcare and Childcare",
)
ALLOWED_OUTCOME_THEMES = frozenset(OUTCOME_THEMES)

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


def extract_outcome_themes(eval_summary) -> tuple[str, ...]:
    """Deterministically derive standardized outcome themes from ``Eval_Summary`` text."""
    if eval_summary is None:
        return ()
    try:
        if pd.isna(eval_summary):
            return ()
    except (TypeError, ValueError):
        pass
    text = str(eval_summary).strip()
    if not text:
        return ()
    return tuple(
        theme for theme in OUTCOME_THEMES if OUTCOME_THEME_PATTERNS[theme].search(text) is not None
    )


def load_dataset(csv_path: str = CSV_FILENAME) -> pd.DataFrame:
    """Load the GBI dataset read-only from CSV and compute derived fields in memory."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Required GBI dataset file not found: '{csv_path}'. "
            "Ensure gbi_master_database.csv is present before starting the application."
        )

    dataframe = pd.read_csv(
        csv_path,
        keep_default_na=False,
        na_values=["", "NA", "N/A", "#N/A", "NaN", "nan", "null", "NULL"],
    )
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset '{csv_path}' is missing required column(s): {', '.join(missing_columns)}"
        )

    for num_col in (
        "Need_Index",
        "Viability_Score",
        "Preemption_Penalty",
        "Waiver_Penalty",
        "Cohort_Size",
        "Monthly_Amount_Min",
        "Monthly_Amount_Max",
        "Effectiveness_Score",
    ):
        if num_col in dataframe.columns:
            dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors="coerce")

    for str_col in ("State", "Preemption_Risk", "Waiver_Exposure"):
        if str_col in dataframe.columns:
            dataframe[str_col] = dataframe[str_col].fillna("").astype(str).str.strip()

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

    raw_metadata = payload.get("metadata")
    metadata = raw_metadata if isinstance(raw_metadata, dict) else {}

    raw_series = payload.get("series")
    valid_series: list[dict] = []
    if isinstance(raw_series, list):
        for entry in raw_series:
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
                quarter_val = entry.get("quarter")
                valid_series.append(
                    {
                        "date": date_val.strip(),
                        "quarter": quarter_val.strip()
                        if isinstance(quarter_val, str) and quarter_val.strip()
                        else date_val.strip(),
                        "unemployment_rate": float(unemp),
                        "cpi_yoy_inflation": float(cpi),
                    }
                )

    raw_markers = payload.get("policy_markers")
    valid_markers: list[dict] = []
    if isinstance(raw_markers, list):
        for marker in raw_markers:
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
    """Compute latest verification date and count of stale records."""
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
    """Return True if a single record's Last_Verified_Date is invalid or exceeds the staleness threshold."""
    ref_date = today or datetime.date.today()
    text = "" if pd.isna(verified_date_value) else str(verified_date_value).strip()
    try:
        verified_date = datetime.date.fromisoformat(text)
    except ValueError:
        return True
    return (ref_date - verified_date).days > stale_threshold_days


def build_freshness_badges(summary: dict) -> html.Div:
    """Render header badges displaying dataset verification freshness and staleness status."""
    stale_count = summary["stale_count"]
    threshold = summary["stale_threshold_days"]
    latest_date = summary["latest_date"]
    total_count = summary["total_count"]

    badges = [
        dbc.Badge(
            [
                html.I(className="bi bi-patch-check-fill me-1", **{"aria-hidden": "true"}),
                f"Data Verified: {latest_date}",
            ],
            id="freshness-badge",
            color="success" if stale_count == 0 else "warning",
            text_color="white",
            className="me-2 px-3 py-2 fs-6",
        )
    ]

    if stale_count > 0:
        badges.append(
            dbc.Badge(
                [
                    html.I(
                        className="bi bi-exclamation-triangle-fill me-1", **{"aria-hidden": "true"}
                    ),
                    f"{stale_count} of {total_count} Records Stale (>{threshold}d)",
                ],
                id="staleness-badge",
                color="danger",
                className="px-3 py-2 fs-6",
            )
        )
    else:
        badges.append(
            dbc.Badge(
                [
                    html.I(className="bi bi-clock-history me-1", **{"aria-hidden": "true"}),
                    f"All {total_count} Records Current (≤{threshold}d)",
                ],
                id="staleness-badge",
                color="light",
                text_color="dark",
                className="px-3 py-2 fs-6 border",
            )
        )

    return html.Div(badges, className="d-flex flex-wrap align-items-center gap-1 mt-md-4 mb-2")


# ---------------------------------------------------------
# 1. Load Pre-Built Master Directory (Read-Only)
# ---------------------------------------------------------
df = load_dataset(CSV_FILENAME)
ECONOMIC_CONTEXT = load_economic_context(ECONOMIC_CONTEXT_FILENAME)
freshness_summary = compute_freshness_summary(df)

DEFAULT_METRIC = "Opportunity_Score"
ALL_STATUSES = df["Status"].unique().tolist()
ALL_STATES = sorted(v for v in df["State"].dropna().astype(str).str.strip().unique() if v)
ALL_PREEMPTION_RISKS = ["None", "Moderate Scrutiny", "Enjoined / Preempted"]
ALL_WAIVER_EXPOSURES = ["None", "Moderate", "Elevated"]
ALL_DEMOS = df["Demographic"].unique().tolist()
ALL_FUNDING = df["Funding_Category"].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    "Jurisdiction",
    "State",
    "Status",
    "Preemption_Risk",
    "Waiver_Exposure",
    "Timeline",
    "Disbursement_Monthly",
    "Opportunity_Score",
    "Effectiveness_Score",
    "Intake_Partner",
    "Disbursement_Partner",
    "Funding_Category",
    "Demographic",
    "Cohort_Size",
]

df_table = df[TABLE_COLUMNS].copy()

PARTNER_LAYER_CONFIG = {
    "Intake_Partner": {
        "title": "Verified Market Share: Guaranteed Income Intake Providers",
        "partner_label": "Intake Partner",
        "header": "Verified Intake Market Share",
        "subtitle": "Analyzing verified technology platforms managing municipal guaranteed income pilot intake.",
        "color_sequence": ACCESSIBLE_CHART_PALETTE,
        "icon": "bi bi-cpu me-2",
    },
    "Disbursement_Partner": {
        "title": "Verified Market Share: Fintech & Disbursement Partners",
        "partner_label": "Disbursement Partner",
        "header": "Verified Disbursement Partner Share",
        "subtitle": "Comparing verified fintech and disbursement partners executing direct cash transfers.",
        "color_sequence": ACCESSIBLE_CHART_PALETTE,
        "icon": "bi bi-credit-card-2-front me-2",
    },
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

EXCLUDED_PARTNERS = {"Unknown", "Pending RFP"}
MAX_PINNED_PILOTS = 4

ALLOWED_METRICS = frozenset(METRIC_LEGEND_LABELS.keys())
ALLOWED_STATUSES = frozenset(str(v) for v in ALL_STATUSES if pd.notna(v) and str(v).strip() != "")
ALLOWED_DEMOS = frozenset(str(v) for v in ALL_DEMOS if pd.notna(v) and str(v).strip() != "")
ALLOWED_FUNDING = frozenset(str(v) for v in ALL_FUNDING if pd.notna(v) and str(v).strip() != "")
ALLOWED_JURISDICTIONS = frozenset(
    str(v) for v in df["Jurisdiction"].dropna().unique() if str(v).strip() != ""
)
ALLOWED_STATES = frozenset(ALL_STATES)
ALLOWED_PREEMPTION_RISKS = frozenset(ALL_PREEMPTION_RISKS)
ALLOWED_WAIVER_EXPOSURES = frozenset(ALL_WAIVER_EXPOSURES)


def normalize_filter_values(values, allowlist) -> list[str]:
    """Normalize a list-like filter input against a server-side string allowlist.

    Accepts only lists or tuples of strings, intersects against ``allowlist`` while
    preserving order, and falls back to an empty list for ``None``, scalars, or
    non-list payloads.
    """
    if not isinstance(values, (list, tuple)):
        return []
    normalized = []
    seen = set()
    for item in values:
        if isinstance(item, str) and item in allowlist and item not in seen:
            normalized.append(item)
            seen.add(item)
    return normalized


def sanitize_pinned_pilots(pinned_pilots, max_pins: int = MAX_PINNED_PILOTS) -> list[str]:
    """Sanitize ``pinned-pilots-store`` inputs against ``ALLOWED_JURISDICTIONS``.

    Rejects non-list/tuple inputs, retains only unique strings present in
    ``ALLOWED_JURISDICTIONS`` while preserving order, and caps the result to
    ``max_pins`` entries.
    """
    if not isinstance(pinned_pilots, (list, tuple)) or max_pins <= 0:
        return []
    sanitized = []
    seen = set()
    for item in pinned_pilots:
        if isinstance(item, str) and item in ALLOWED_JURISDICTIONS and item not in seen:
            sanitized.append(item)
            seen.add(item)
            if len(sanitized) >= max_pins:
                break
    return sanitized


def normalize_numeric_range(
    raw_range,
    min_bound: int | float,
    max_bound: int | float,
) -> list[int]:
    """Validate and clamp a 2-element numeric slider range against [min_bound, max_bound]."""
    default = [int(min_bound), int(max_bound)]
    if not isinstance(raw_range, (list, tuple)) or len(raw_range) != 2:
        return default
    try:
        raw_low, raw_high = raw_range[0], raw_range[1]
        if isinstance(raw_low, bool) or isinstance(raw_high, bool):
            return default
        low = round(float(raw_low))
        high = round(float(raw_high))
    except (TypeError, ValueError):
        return default
    low = max(int(min_bound), min(int(max_bound), low))
    high = max(int(min_bound), min(int(max_bound), high))
    if low > high:
        low, high = high, low
    return [low, high]


def normalize_bool_flag(raw_value, default: bool = True) -> bool:
    """Safely normalize a boolean checkbox value."""
    if isinstance(raw_value, bool):
        return raw_value
    return default


def validate_metric(selected_metric, default: str = DEFAULT_METRIC) -> str:
    """Validate ``selected_metric`` against ``ALLOWED_METRICS``, falling back to ``default``."""
    if isinstance(selected_metric, str) and selected_metric in ALLOWED_METRICS:
        return selected_metric
    return default


DEFAULT_TAB = "tab-1"
ALLOWED_TABS = frozenset({"tab-1", "tab-market", "tab-2"})
DEFAULT_PRIMARY_VIEW = "map"
ALLOWED_PRIMARY_VIEWS = frozenset({"map", "timeline", "outcomes", "cliff"})
DEFAULT_PARTNER_LAYER = "Intake_Partner"
ALLOWED_PARTNER_LAYERS = frozenset({"Intake_Partner", "Disbursement_Partner"})
BENEFIT_RULES = load_benefit_rules()
CLIFF_STATE_OPTIONS = get_state_options(BENEFIT_RULES)
CLIFF_CUSTOM_PRESET = "__custom__"
CLIFF_DEFAULT_PILOT = (
    "Flint, MI (Rx Kids)" if "Flint, MI (Rx Kids)" in ALLOWED_JURISDICTIONS else CLIFF_CUSTOM_PRESET
)


def _build_cliff_pilot_preset_options() -> list[dict[str, str]]:
    """Build dropdown options for Benefits Cliff Simulator pilot presets."""
    options = [{"label": "Custom Scenario (Manual Parameters)", "value": CLIFF_CUSTOM_PRESET}]
    for _, row in df.sort_values("Jurisdiction").iterrows():
        jurisdiction = str(row["Jurisdiction"])
        stipend_val, used_default = extract_pilot_stipend(
            row.get("Monthly_Amount_Min"),
            row.get("Monthly_Amount_Max"),
        )
        suffix = f"default ${stipend_val:,}/mo" if used_default else f"${stipend_val:,}/mo"
        options.append({"label": f"{jurisdiction} — {suffix}", "value": jurisdiction})
    return options


CLIFF_PILOT_PRESET_OPTIONS = _build_cliff_pilot_preset_options()
URL_PARAM_ORDER = (
    "tab",
    "view",
    "partner",
    "metric",
    "status",
    "state",
    "preemption",
    "waiver",
    "demo",
    "funding",
    "payment",
    "unspecified",
    "cohort",
    "years",
    "evaluated",
    "theme",
    "donut",
    "pilot",
    "compare",
)
_URL_RANGE_PATTERN = re.compile(r"^\s*([+-]?\d+(?:\.\d+)?)\s*[-,]\s*([+-]?\d+(?:\.\d+)?)\s*$")


def _order_by_reference(values: list[str], reference: list[str]) -> list[str]:
    """Return ``values`` ordered according to ``reference`` for canonical serialization."""
    value_set = set(values)
    return [item for item in reference if item in value_set]


def _parse_url_range(raw_value, min_bound: int, max_bound: int) -> list[int]:
    """Parse a ``low-high`` or ``low,high`` query string range and clamp to bounds."""
    default = [int(min_bound), int(max_bound)]
    if not isinstance(raw_value, str):
        return default
    match = _URL_RANGE_PATTERN.fullmatch(raw_value)
    if not match:
        return default
    return normalize_numeric_range([match.group(1), match.group(2)], min_bound, max_bound)


def _parse_url_bool(raw_value, default: bool = True) -> bool:
    """Parse a query string boolean flag, falling back to ``default`` when unrecognized."""
    if not isinstance(raw_value, str):
        return default
    normalized = raw_value.strip().lower()
    if normalized in {"0", "false", "no", "off"}:
        return False
    if normalized in {"1", "true", "yes", "on"}:
        return True
    return default


def parse_url_state(search: str | None) -> dict:
    """Parse and validate dashboard state from a ``dcc.Location.search`` query string.

    Unknown keys and non-allowlisted values are ignored safely, falling back to
    validated defaults without raising exceptions.
    """
    defaults = {
        "tab": DEFAULT_TAB,
        "metric": DEFAULT_METRIC,
        "statuses": list(ALL_STATUSES),
        "states": [],
        "preemption": [],
        "waiver": [],
        "demos": [],
        "funding": [],
        "evaluated_only": False,
        "themes": [],
        "donut": None,
        "pilot": None,
        "compare": [],
        "payment_range": list(DEFAULT_PAYMENT_RANGE),
        "include_unspecified": True,
        "cohort_range": list(DEFAULT_COHORT_RANGE),
        "launch_year_range": list(DEFAULT_LAUNCH_YEAR_RANGE),
        "primary_view": DEFAULT_PRIMARY_VIEW,
        "partner_layer": DEFAULT_PARTNER_LAYER,
    }
    if not isinstance(search, str) or not search.strip():
        return defaults

    raw_query = search.lstrip("?")
    if not raw_query:
        return defaults

    params = parse_qs(raw_query, keep_blank_values=True)

    raw_tab = params.get("tab", [None])[0]
    tab = raw_tab if isinstance(raw_tab, str) and raw_tab in ALLOWED_TABS else DEFAULT_TAB

    raw_view = params.get("view", [None])[0]
    primary_view = (
        raw_view
        if isinstance(raw_view, str) and raw_view in ALLOWED_PRIMARY_VIEWS
        else DEFAULT_PRIMARY_VIEW
    )

    raw_partner = params.get("partner", [None])[0]
    partner_layer = (
        raw_partner
        if isinstance(raw_partner, str) and raw_partner in ALLOWED_PARTNER_LAYERS
        else DEFAULT_PARTNER_LAYER
    )

    raw_metric = params.get("metric", [None])[0]
    metric = validate_metric(raw_metric, default=DEFAULT_METRIC)

    if "status" in params:
        raw_statuses = params["status"]
        if raw_statuses == [""]:
            statuses = []
        else:
            valid_statuses = normalize_filter_values(raw_statuses, ALLOWED_STATUSES)
            statuses = (
                _order_by_reference(valid_statuses, ALL_STATUSES)
                if valid_statuses
                else list(ALL_STATUSES)
            )
    else:
        statuses = list(ALL_STATUSES)

    states = _order_by_reference(
        normalize_filter_values(params.get("state", []), ALLOWED_STATES),
        ALL_STATES,
    )
    preemption = _order_by_reference(
        normalize_filter_values(params.get("preemption", []), ALLOWED_PREEMPTION_RISKS),
        ALL_PREEMPTION_RISKS,
    )
    waiver = _order_by_reference(
        normalize_filter_values(params.get("waiver", []), ALLOWED_WAIVER_EXPOSURES),
        ALL_WAIVER_EXPOSURES,
    )
    demos = _order_by_reference(
        normalize_filter_values(params.get("demo", []), ALLOWED_DEMOS),
        ALL_DEMOS,
    )
    funding = _order_by_reference(
        normalize_filter_values(params.get("funding", []), ALLOWED_FUNDING),
        ALL_FUNDING,
    )

    payment_range = _parse_url_range(
        params.get("payment", [None])[0],
        PAYMENT_RANGE_MIN,
        PAYMENT_RANGE_MAX,
    )
    include_unspecified = _parse_url_bool(
        params.get("unspecified", [None])[0],
        default=True,
    )
    cohort_range = _parse_url_range(
        params.get("cohort", [None])[0],
        COHORT_RANGE_MIN,
        COHORT_RANGE_MAX,
    )
    launch_year_range = _parse_url_range(
        params.get("years", [None])[0],
        LAUNCH_YEAR_MIN,
        LAUNCH_YEAR_MAX,
    )

    raw_evaluated = params.get("evaluated", [None])[0]
    evaluated_only = isinstance(raw_evaluated, str) and raw_evaluated.strip().lower() in {
        "1",
        "true",
        "yes",
    }
    themes = _order_by_reference(
        normalize_filter_values(params.get("theme", []), ALLOWED_OUTCOME_THEMES),
        list(OUTCOME_THEMES),
    )

    raw_donut = params.get("donut", [None])[0]
    donut = raw_donut if isinstance(raw_donut, str) and raw_donut in ALLOWED_FUNDING else None

    raw_pilot = params.get("pilot", [None])[0]
    pilot = raw_pilot if isinstance(raw_pilot, str) and raw_pilot in ALLOWED_JURISDICTIONS else None

    compare = sanitize_pinned_pilots(params.get("compare", []), max_pins=MAX_PINNED_PILOTS)

    return {
        "tab": tab,
        "metric": metric,
        "statuses": statuses,
        "states": states,
        "preemption": preemption,
        "waiver": waiver,
        "demos": demos,
        "funding": funding,
        "evaluated_only": evaluated_only,
        "themes": themes,
        "donut": donut,
        "pilot": pilot,
        "compare": compare,
        "payment_range": payment_range,
        "include_unspecified": include_unspecified,
        "cohort_range": cohort_range,
        "launch_year_range": launch_year_range,
        "primary_view": primary_view,
        "partner_layer": partner_layer,
    }


def serialize_url_state(
    tab: str | None = DEFAULT_TAB,
    metric: str | None = DEFAULT_METRIC,
    statuses=None,
    demos=None,
    funding=None,
    donut: str | None = None,
    pilot: str | None = None,
    compare=None,
    evaluated_only: bool = False,
    themes=None,
    payment_range=None,
    include_unspecified: bool | None = True,
    cohort_range=None,
    launch_year_range=None,
    primary_view: str | None = DEFAULT_PRIMARY_VIEW,
    partner_layer: str | None = DEFAULT_PARTNER_LAYER,
    states=None,
    preemption=None,
    waiver=None,
) -> str:
    """Serialize non-default dashboard state into a canonical ``?key=value`` query string.

    Omits values that match defaults (``tab-1``, ``map``, ``Intake_Partner``,
    ``DEFAULT_METRIC``, all statuses selected, empty demographic/funding/theme filters,
    default numeric ranges, ``include_unspecified=True``, ``evaluated_only=False``,
    no donut slice, no open pilot, and no pinned pilots).
    """
    valid_tab = tab if isinstance(tab, str) and tab in ALLOWED_TABS else DEFAULT_TAB
    valid_primary_view = (
        primary_view
        if isinstance(primary_view, str) and primary_view in ALLOWED_PRIMARY_VIEWS
        else DEFAULT_PRIMARY_VIEW
    )
    valid_partner_layer = (
        partner_layer
        if isinstance(partner_layer, str) and partner_layer in ALLOWED_PARTNER_LAYERS
        else DEFAULT_PARTNER_LAYER
    )
    valid_metric = validate_metric(metric, default=DEFAULT_METRIC)

    if statuses is None:
        valid_statuses = list(ALL_STATUSES)
    else:
        valid_statuses = _order_by_reference(
            normalize_filter_values(statuses, ALLOWED_STATUSES),
            ALL_STATUSES,
        )

    valid_states = _order_by_reference(
        normalize_filter_values(states, ALLOWED_STATES),
        ALL_STATES,
    )
    if set(valid_states) == ALLOWED_STATES:
        valid_states = []
    valid_preemption = _order_by_reference(
        normalize_filter_values(preemption, ALLOWED_PREEMPTION_RISKS),
        ALL_PREEMPTION_RISKS,
    )
    if set(valid_preemption) == ALLOWED_PREEMPTION_RISKS:
        valid_preemption = []
    valid_waiver = _order_by_reference(
        normalize_filter_values(waiver, ALLOWED_WAIVER_EXPOSURES),
        ALL_WAIVER_EXPOSURES,
    )
    if set(valid_waiver) == ALLOWED_WAIVER_EXPOSURES:
        valid_waiver = []
    valid_demos = _order_by_reference(
        normalize_filter_values(demos, ALLOWED_DEMOS),
        ALL_DEMOS,
    )
    valid_funding = _order_by_reference(
        normalize_filter_values(funding, ALLOWED_FUNDING),
        ALL_FUNDING,
    )
    valid_payment_range = normalize_numeric_range(
        payment_range,
        PAYMENT_RANGE_MIN,
        PAYMENT_RANGE_MAX,
    )
    valid_include_unspecified = normalize_bool_flag(include_unspecified, default=True)
    valid_cohort_range = normalize_numeric_range(
        cohort_range,
        COHORT_RANGE_MIN,
        COHORT_RANGE_MAX,
    )
    valid_launch_year_range = normalize_numeric_range(
        launch_year_range,
        LAUNCH_YEAR_MIN,
        LAUNCH_YEAR_MAX,
    )
    valid_evaluated = normalize_bool_flag(evaluated_only, default=False)
    valid_themes = _order_by_reference(
        normalize_filter_values(themes, ALLOWED_OUTCOME_THEMES),
        list(OUTCOME_THEMES),
    )
    valid_donut = donut if isinstance(donut, str) and donut in ALLOWED_FUNDING else None
    valid_pilot = pilot if isinstance(pilot, str) and pilot in ALLOWED_JURISDICTIONS else None
    valid_compare = sanitize_pinned_pilots(compare, max_pins=MAX_PINNED_PILOTS)

    pairs: list[tuple[str, str | list[str]]] = []
    if valid_tab != DEFAULT_TAB:
        pairs.append(("tab", valid_tab))
    if valid_primary_view != DEFAULT_PRIMARY_VIEW:
        pairs.append(("view", valid_primary_view))
    if valid_partner_layer != DEFAULT_PARTNER_LAYER:
        pairs.append(("partner", valid_partner_layer))
    if valid_metric != DEFAULT_METRIC:
        pairs.append(("metric", valid_metric))
    if len(valid_statuses) == 0:
        pairs.append(("status", ""))
    elif set(valid_statuses) != ALLOWED_STATUSES:
        pairs.append(("status", valid_statuses))
    if valid_states:
        pairs.append(("state", valid_states))
    if valid_preemption:
        pairs.append(("preemption", valid_preemption))
    if valid_waiver:
        pairs.append(("waiver", valid_waiver))
    if valid_demos:
        pairs.append(("demo", valid_demos))
    if valid_funding:
        pairs.append(("funding", valid_funding))
    if valid_payment_range != DEFAULT_PAYMENT_RANGE:
        pairs.append(("payment", f"{valid_payment_range[0]}-{valid_payment_range[1]}"))
    if not valid_include_unspecified:
        pairs.append(("unspecified", "0"))
    if valid_cohort_range != DEFAULT_COHORT_RANGE:
        pairs.append(("cohort", f"{valid_cohort_range[0]}-{valid_cohort_range[1]}"))
    if valid_launch_year_range != DEFAULT_LAUNCH_YEAR_RANGE:
        pairs.append(("years", f"{valid_launch_year_range[0]}-{valid_launch_year_range[1]}"))
    if valid_evaluated:
        pairs.append(("evaluated", "1"))
    if valid_themes:
        pairs.append(("theme", valid_themes))
    if valid_donut:
        pairs.append(("donut", valid_donut))
    if valid_pilot:
        pairs.append(("pilot", valid_pilot))
    if valid_compare:
        pairs.append(("compare", valid_compare))

    if not pairs:
        return ""
    return f"?{urlencode(pairs, doseq=True)}"


def extract_click_value(
    click_data,
    field: str | None = None,
    customdata_index: int | None = None,
) -> str | None:
    """Safely extract a string field from a Plotly ``clickData`` payload."""
    if not isinstance(click_data, dict):
        return None
    points = click_data.get("points")
    if not isinstance(points, list) or not points:
        return None
    first_point = points[0]
    if not isinstance(first_point, dict):
        return None

    if customdata_index is not None:
        customdata = first_point.get("customdata")
        if (
            not isinstance(customdata, (list, tuple))
            or customdata_index < 0
            or customdata_index >= len(customdata)
        ):
            return None
        value = customdata[customdata_index]
    elif field is not None:
        value = first_point.get(field)
    else:
        return None

    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    return None


def _get_triggered_id() -> str | None:
    """Return the triggered Dash component ID safely from dash.ctx."""
    with contextlib.suppress(dash.exceptions.MissingCallbackContextException, AttributeError):
        return getattr(ctx, "triggered_id", None)
    return None


def _get_triggered_prop_id() -> str | None:
    """Return the full triggered 'component.property' string safely from dash.ctx."""
    with contextlib.suppress(dash.exceptions.MissingCallbackContextException, AttributeError):
        triggered = getattr(ctx, "triggered", None)
        if isinstance(triggered, list) and triggered and isinstance(triggered[0], dict):
            prop_id = triggered[0].get("prop_id")
            if isinstance(prop_id, str) and prop_id:
                return prop_id
    return None


INTAKE_BAR_COLOR = ACCESSIBLE_CHART_PALETTE[0]
DISBURSEMENT_BAR_COLOR = ACCESSIBLE_CHART_PALETTE[2]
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


def _to_float_dollar(num_text: str) -> float:
    return float(num_text.replace(",", ""))


def parse_monthly_disbursement(raw_value) -> tuple[float | None, bool]:
    """Deterministically parse a Disbursement_Monthly string into (monthly_amount, is_non_standard).

    Rules:
    - Empty, None, NaN, or 'TBD'/'N/A' -> (None, True)
    - Compound recurring strings (e.g. '$1,500 prenatal + $500/mo') -> recurring monthly rate, marked non-standard
    - Tiered/range strings (e.g. '$500 - $1,000 tiered') -> midpoint of range, marked non-standard
    - Standard dollar strings (e.g. '$500', '$1,000') -> exact float, marked standard (False)
    - Any other dollar-bearing string -> first dollar amount, marked non-standard
    """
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
        # Plain "$500/mo" is standard; compound strings like "$1,500 prenatal + $500/mo" are non-standard.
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


def compute_tab1_kpis(filtered_df: pd.DataFrame) -> dict:
    """Compute aggregate Tab 1 KPI metrics from the active filtered DataFrame."""
    pilot_count = len(filtered_df)
    if pilot_count == 0:
        return {
            "pilot_count": 0,
            "total_cohort": 0,
            "avg_disbursement": None,
            "valid_disbursement_count": 0,
            "non_standard_disbursement_count": 0,
            "avg_opportunity_score": None,
            "completed_outlay_total": 0.0,
            "completed_outlay_count": 0,
            "ongoing_annualized_total": 0.0,
            "ongoing_annualized_count": 0,
            "halted_annualized_count": 0,
            "tbd_outlay_count": 0,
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

    completed_outlay_total = 0.0
    completed_outlay_count = 0
    ongoing_annualized_total = 0.0
    ongoing_annualized_count = 0
    halted_annualized_count = 0
    tbd_outlay_count = 0

    for _, row in filtered_df.iterrows():
        fiscal = compute_pilot_fiscal_metrics(row)
        if fiscal["Is_TBD"]:
            tbd_outlay_count += 1
        elif (
            fiscal["Timeline_Category"] == "Completed" and fiscal["Direct_Cash_Outlay"] is not None
        ):
            completed_outlay_total += fiscal["Direct_Cash_Outlay"]
            completed_outlay_count += 1
        elif fiscal["Timeline_Category"] == "Ongoing" and fiscal["Annualized_Run_Rate"] is not None:
            ongoing_annualized_total += fiscal["Annualized_Run_Rate"]
            ongoing_annualized_count += 1
        elif fiscal["Timeline_Category"] == "Halted" and fiscal["Annualized_Run_Rate"] is not None:
            halted_annualized_count += 1

    avg_disbursement = (sum(parsed_amounts) / len(parsed_amounts)) if parsed_amounts else None
    opp_series = filtered_df["Opportunity_Score"].dropna()
    avg_opp = float(opp_series.mean()) if not opp_series.empty else None

    return {
        "pilot_count": pilot_count,
        "total_cohort": total_cohort,
        "avg_disbursement": avg_disbursement,
        "valid_disbursement_count": len(parsed_amounts),
        "non_standard_disbursement_count": non_standard_count,
        "avg_opportunity_score": avg_opp,
        "completed_outlay_total": completed_outlay_total,
        "completed_outlay_count": completed_outlay_count,
        "ongoing_annualized_total": ongoing_annualized_total,
        "ongoing_annualized_count": ongoing_annualized_count,
        "halted_annualized_count": halted_annualized_count,
        "tbd_outlay_count": tbd_outlay_count,
    }


def build_jurisdiction_options(filtered_df: pd.DataFrame) -> list[dict]:
    """Return alphabetically sorted dropdown options for the active filtered jurisdictions."""
    if filtered_df is None or filtered_df.empty:
        return []
    jurisdictions = sorted(filtered_df["Jurisdiction"].dropna().unique().tolist())
    return [{"label": name, "value": name} for name in jurisdictions]


def update_pinned_pilots_list(
    pinned_pilots: list[str] | None,
    action: str,
    jurisdiction: str | None = None,
) -> tuple[list[str], str | None]:
    """Pure state transition helper for pinning/unpinning/clearing pilots (max 4)."""
    current = sanitize_pinned_pilots(pinned_pilots)
    if action == "clear":
        return [], None
    if action == "remove" and isinstance(jurisdiction, str) and jurisdiction:
        return [j for j in current if j != jurisdiction], None
    if (
        action == "toggle"
        and isinstance(jurisdiction, str)
        and jurisdiction in ALLOWED_JURISDICTIONS
    ):
        if jurisdiction in current:
            return [j for j in current if j != jurisdiction], None
        if len(current) >= MAX_PINNED_PILOTS:
            return (
                current,
                f"Comparison limit reached ({MAX_PINNED_PILOTS} of {MAX_PINNED_PILOTS} pilots pinned). "
                "Remove a pinned pilot before adding another.",
            )
        return [*current, jurisdiction], None
    return current, None


def build_comparison_tray_chips(pinned_pilots: list[str] | None):
    """Render removable pill chips for pinned pilots in the Tab 1 comparison tray."""
    pinned = sanitize_pinned_pilots(pinned_pilots)
    if not pinned:
        return html.Span(
            "Open any pilot and click Pin to compare 2 to 4 pilots side by side.",
            className="small text-muted",
        )
    return [
        dbc.Badge(
            [
                html.Span(name, className="me-2"),
                html.Button(
                    id={"type": "unpin-chip-btn", "index": name},
                    n_clicks=0,
                    title=f"Remove {name}",
                    **{"aria-label": f"Remove {name} from comparison"},
                    className="btn-close btn-close-white gbi-chip-close",
                ),
            ],
            color="primary",
            pill=True,
            className="d-inline-flex align-items-center py-1 px-2 me-1 mb-1 fw-normal",
        )
        for name in pinned
    ]


def _format_penalty_suffix(penalty) -> str:
    if not _is_populated(penalty):
        return ""
    try:
        val = round(float(penalty))
    except (TypeError, ValueError):
        return ""
    return f" ({val})"


def _preemption_risk_badge(risk, penalty=None, *, class_name: str = "px-2 py-1") -> dbc.Badge:
    text = str(risk).strip() if _is_populated(risk) else "N/A"
    label = f"{text}{_format_penalty_suffix(penalty)}" if text != "N/A" else "N/A"
    if text == "None":
        return dbc.Badge(label, color="success", className=class_name)
    if text == "Moderate Scrutiny":
        return dbc.Badge(label, color="warning", className=class_name)
    if text == "Enjoined / Preempted":
        return dbc.Badge(label, color="danger", className=class_name)
    return dbc.Badge(label, color="secondary", className=class_name)


def _waiver_exposure_badge(exposure, penalty=None, *, class_name: str = "px-2 py-1") -> dbc.Badge:
    text = str(exposure).strip() if _is_populated(exposure) else "N/A"
    label = f"{text}{_format_penalty_suffix(penalty)}" if text != "N/A" else "N/A"
    if text == "None":
        return dbc.Badge(label, color="success", className=class_name)
    if text == "Moderate":
        return dbc.Badge(label, color="warning", className=class_name)
    if text == "Elevated":
        return dbc.Badge(label, color="danger", className=class_name)
    return dbc.Badge(label, color="secondary", className=class_name)


def build_comparison_modal_body(pinned_pilots: list[str] | None):
    """Render the side-by-side comparison table for 2 to 4 pinned pilots."""
    pinned = sanitize_pinned_pilots(pinned_pilots)
    matched_rows = []
    for name in pinned:
        matches = df[df["Jurisdiction"] == name]
        if not matches.empty:
            matched_rows.append(matches.iloc[0])

    if len(matched_rows) < 2:
        return dbc.Alert(
            "Pin at least 2 pilots to compare them side by side.",
            color="info",
            className="mb-0",
        )

    def _status_badge(val):
        text = str(val).strip() if _is_populated(val) else "N/A"
        color = (
            "warning"
            if text == "Target Opportunity"
            else "success"
            if "Active Pilot" in text
            else "secondary"
            if "Completed" in text
            else "danger"
            if text != "N/A"
            else "light"
        )
        return dbc.Badge(text, color=color, className="px-2 py-1")

    def _fmt_text(val, fallback="N/A"):
        return str(val).strip() if _is_populated(val) else fallback

    def _fmt_cohort(val):
        if not _is_populated(val):
            return "N/A"
        return f"{round(float(val)):,}"

    def _fmt_score(val, fallback="N/A"):
        if not _is_populated(val):
            return fallback
        return f"{_format_score(val)} / 100"

    def _fmt_external_link(url, label_text, fallback="N/A", aria_label=None, link_status=None):
        if not _is_safe_http_url(url):
            return fallback
        href = str(url).strip()
        extra_props = {"aria-label": aria_label} if aria_label else {}
        anchor = html.A(
            [
                label_text,
                decorative_icon("bi bi-box-arrow-up-right ms-1"),
            ],
            href=href,
            target="_blank",
            rel="noopener noreferrer",
            className="text-break",
            **extra_props,
        )
        if _is_archived_link(href, link_status):
            return html.Span([anchor, _build_archived_badge(class_name="ms-1")])
        return anchor

    def _fmt_verified_date(row):
        date_text = _fmt_text(row.get("Last_Verified_Date"), fallback="Unknown")
        if _record_has_unverified_link(row):
            return html.Span(
                [
                    date_text,
                    dbc.Badge(
                        "Unverified Link",
                        color="warning",
                        text_color="dark",
                        className="ms-1",
                    ),
                ]
            )
        return date_text

    field_specs = [
        ("State", lambda r: _fmt_text(r.get("State"))),
        ("Status", lambda r: _status_badge(r.get("Status"))),
        (
            "Preemption Risk",
            lambda r: _preemption_risk_badge(r.get("Preemption_Risk"), r.get("Preemption_Penalty")),
        ),
        (
            "Benefits Waiver Exposure",
            lambda r: _waiver_exposure_badge(r.get("Waiver_Exposure"), r.get("Waiver_Penalty")),
        ),
        ("Demographic", lambda r: _fmt_text(r.get("Demographic"))),
        ("Cohort Size", lambda r: _fmt_cohort(r.get("Cohort_Size"))),
        ("Monthly Disbursement", lambda r: _fmt_text(r.get("Disbursement_Monthly"))),
        ("Timeline", lambda r: _fmt_text(r.get("Timeline"))),
        ("Duration (Months)", lambda r: compute_pilot_fiscal_metrics(r)["Duration_Display"]),
        (
            "Est. Direct Cash Outlay / Run-Rate",
            lambda r: compute_pilot_fiscal_metrics(r)["Comparison_Outlay_Display"],
        ),
        (
            "Per-Recipient Transfer",
            lambda r: (
                "TBD"
                if compute_pilot_fiscal_metrics(r)["Is_TBD"]
                else compute_pilot_fiscal_metrics(r)["Per_Recipient_Display"]
            ),
        ),
        ("Funding Category", lambda r: _fmt_text(r.get("Funding_Category"))),
        ("Intake Partner", lambda r: _fmt_text(r.get("Intake_Partner"))),
        ("Disbursement Partner", lambda r: _fmt_text(r.get("Disbursement_Partner"))),
        ("Need Index", lambda r: _fmt_score(r.get("Need_Index"))),
        ("Viability Score", lambda r: _fmt_score(r.get("Viability_Score"))),
        ("Opportunity Score", lambda r: _fmt_score(r.get("Opportunity_Score"))),
        (
            "Effectiveness Score",
            lambda r: _fmt_score(r.get("Effectiveness_Score"), fallback="Not yet evaluated"),
        ),
        (
            "Evaluation Summary",
            lambda r: _fmt_text(r.get("Eval_Summary"), fallback="Not yet evaluated"),
        ),
        (
            "Evaluation Report",
            lambda r: _fmt_external_link(
                r.get("Eval_Link"),
                "View Evaluation Report",
                fallback="Not yet evaluated",
                aria_label=f"View evaluation report for {r.get('Jurisdiction', 'pilot')}",
                link_status=r.get("Eval_Link_Status"),
            ),
        ),
        (
            "Primary Source",
            lambda r: _fmt_external_link(
                r.get("Source_URL"),
                "Open primary source",
                fallback="N/A",
                aria_label=f"Open primary source for {r.get('Jurisdiction', 'pilot')}",
                link_status=r.get("Source_Link_Status"),
            ),
        ),
        (
            "Last Verified Date",
            _fmt_verified_date,
        ),
    ]

    header_cells = [
        html.Th("Metric", scope="col", className="bg-light text-dark", style={"minWidth": "170px"})
    ]
    for row in matched_rows:
        jurisdiction = str(row["Jurisdiction"])
        header_cells.append(
            html.Th(
                html.Div(
                    [
                        html.Div(jurisdiction, className="fw-bold text-primary mb-1"),
                        dbc.Button(
                            [decorative_icon("bi bi-x-circle me-1"), "Remove"],
                            id={"type": "modal-unpin-btn", "index": jurisdiction},
                            color="outline-danger",
                            size="sm",
                            n_clicks=0,
                            className="py-0 px-2",
                        ),
                    ]
                ),
                scope="col",
                className="bg-light align-top",
                style={"minWidth": "180px"},
            )
        )

    body_rows = []
    for label, formatter in field_specs:
        cells = [html.Th(label, scope="row", className="fw-semibold text-dark bg-light")]
        cells.extend(html.Td(formatter(row), className="align-middle") for row in matched_rows)
        body_rows.append(html.Tr(cells))

    return dbc.Table(
        [html.Thead(html.Tr(header_cells)), html.Tbody(body_rows)],
        bordered=True,
        hover=True,
        striped=True,
        responsive=True,
        size="sm",
        className="mb-0 small",
    )


def _get_pinned_dataframe(pinned_pilots: list[str] | None) -> pd.DataFrame:
    """Return a DataFrame of sanitized pinned pilots preserving pin order."""
    pinned = sanitize_pinned_pilots(pinned_pilots)
    if not pinned:
        return df.iloc[0:0].copy()
    matched = []
    for name in pinned:
        rows = df[df["Jurisdiction"] == name]
        if not rows.empty:
            matched.append(rows.iloc[0])
    if not matched:
        return df.iloc[0:0].copy()
    return pd.DataFrame(matched)


def build_cited_comparison_markdown(pinned_pilots: list[str] | None) -> str:
    """Build a cited Markdown policy comparison brief for 2 to 4 pinned pilots."""
    pinned_df = _get_pinned_dataframe(pinned_pilots)
    if pinned_df.empty:
        return ""

    def _cell(val, fallback="N/A"):
        if not _is_populated(val):
            return fallback
        return str(val).strip().replace("|", "\\|").replace("\n", " ")

    lines = [
        "# Guaranteed Basic Income (GBI) Cited Pilot Comparison Brief",
        "",
        f"Pinned Pilots: {len(pinned_df)} · Latest Dataset Verification: {freshness_summary['latest_date']}",
        "",
        "## Side-by-Side Summary",
        "",
        "| Jurisdiction | State | Status | Preemption Risk | Benefits Waiver Exposure | Demographic | Cohort Size | Monthly Disbursement | Timeline | Funding Category | Opportunity Score | Effectiveness Score | Last Verified Date |",
        "| Jurisdiction | Status | Demographic | Cohort Size | Monthly Disbursement | Timeline | Duration (Months) | Est. Direct Cash Outlay / Run-Rate | Per-Recipient Transfer | Funding Category | Opportunity Score | Effectiveness Score | Last Verified Date |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for _, row in pinned_df.iterrows():
        fiscal = compute_pilot_fiscal_metrics(row)
        cohort_str = (
            f"{round(float(row['Cohort_Size'])):,}" if _is_populated(row["Cohort_Size"]) else "N/A"
        )
        per_recipient_str = "TBD" if fiscal["Is_TBD"] else fiscal["Per_Recipient_Display"]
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
        preempt_str = f"{_cell(row.get('Preemption_Risk'))}{_format_penalty_suffix(row.get('Preemption_Penalty'))}"
        waiver_str = f"{_cell(row.get('Waiver_Exposure'))}{_format_penalty_suffix(row.get('Waiver_Penalty'))}"
        lines.append(
            f"| {_cell(row['Jurisdiction'])} | {_cell(row.get('State'))} | {_cell(row['Status'])} "
            f"| {preempt_str} | {waiver_str} | {_cell(row['Demographic'])} "
            f"| {cohort_str} | {_cell(row['Disbursement_Monthly'])} | {_cell(row['Timeline'])} "
            f"| {_cell(fiscal['Duration_Display'])} | {_cell(fiscal['Comparison_Outlay_Display'])} "
            f"| {_cell(per_recipient_str)} "
            f"| {_cell(row['Funding_Category'])} | {opp_str} | {eff_str} "
            f"| {_cell(row['Last_Verified_Date'], fallback='Unknown')} |"
        )

    lines.extend(["", "## Evaluation Findings & Verified Sources", ""])
    for _, row in pinned_df.iterrows():
        jurisdiction = _cell(row["Jurisdiction"])
        eval_summary = _cell(row.get("Eval_Summary"), fallback="Not yet evaluated")
        raw_eval_link = row.get("Eval_Link")
        if _is_safe_http_url(raw_eval_link):
            eval_link = str(raw_eval_link).strip()
            if _is_archived_link(eval_link, row.get("Eval_Link_Status")):
                eval_link = f"{eval_link} (Archived)"
        else:
            eval_link = "Not yet evaluated"
        raw_source_url = row.get("Source_URL")
        if _is_safe_http_url(raw_source_url):
            source_url = str(raw_source_url).strip()
            if _is_archived_link(source_url, row.get("Source_Link_Status")):
                source_url = f"{source_url} (Archived)"
        else:
            source_url = "N/A"
        verified_date = _cell(row.get("Last_Verified_Date"), fallback="Unknown")
        if _record_has_unverified_link(row):
            verified_date = f"{verified_date} (Unverified link)"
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


def _dataframe_to_csv_string(frame: pd.DataFrame, columns: Sequence[str]) -> str:
    """Serialize a DataFrame slice to a UTF-8 CSV string in memory without file writes."""
    export_cols = [c for c in columns if c in frame.columns]
    buffer = io.StringIO()
    writer = csv.writer(buffer, lineterminator="\n")
    writer.writerow(export_cols)
    for _, row in frame[export_cols].iterrows():
        writer.writerow(["" if pd.isna(row[c]) else row[c] for c in export_cols])
    return buffer.getvalue()


def build_cited_comparison_csv(pinned_pilots: list[str] | None) -> str:
    """Build a UTF-8 cited CSV containing all 34 canonical dataset columns for pinned pilots."""
    pinned_df = _get_pinned_dataframe(pinned_pilots)
    if pinned_df.empty:
        return ""
    return _dataframe_to_csv_string(pinned_df, FULL_EXPORT_COLUMNS)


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


def _resolve_multi_filter(selected_values, all_values, allowlist=None):
    """Treat an empty list/tuple or None multi-select value as all categories; validate non-empty inputs."""
    if selected_values is None or (
        isinstance(selected_values, (list, tuple)) and len(selected_values) == 0
    ):
        return list(all_values)
    target_allowlist = allowlist if allowlist is not None else frozenset(all_values)
    return normalize_filter_values(selected_values, target_allowlist)


_acronym_badge = acronym_badge


def build_glossary_list():
    """Render plain-language definitions for all policy acronyms used across the dashboard."""
    return html.Dl(
        [
            item
            for term, definition in POLICY_GLOSSARY
            for item in (
                html.Dt(term, className="small fw-bold text-primary mb-0"),
                html.Dd(definition, className="small text-muted mb-2"),
            )
        ],
        className="mb-0",
    )


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def _is_wayback_url(url) -> bool:
    """Return True if url points to a Wayback Machine archive snapshot."""
    if not _is_safe_http_url(url):
        return False
    parsed = urlparse(str(url).strip())
    return parsed.netloc.lower() == "web.archive.org"


def _normalize_link_status(value) -> str:
    if not _is_populated(value):
        return ""
    return str(value).strip().lower()


def _is_archived_link(url, link_status=None) -> bool:
    """Return True when a citation is marked archived or points to web.archive.org."""
    return _normalize_link_status(link_status) == "archived" or _is_wayback_url(url)


def _record_has_unverified_link(record) -> bool:
    """Return True when a record's Source_Link_Status or populated Eval_Link_Status is unverified."""
    if _normalize_link_status(record.get("Source_Link_Status")) == "unverified":
        return True
    if _is_populated(record.get("Eval_Link")):
        if _normalize_link_status(record.get("Eval_Link_Status")) == "unverified":
            return True
    return False


def _build_archived_badge(class_name: str = "ms-1") -> dbc.Badge:
    return dbc.Badge(
        "Archived",
        color="secondary",
        className=class_name,
        title="Archived snapshot (Wayback Machine)",
    )


def _format_score(value):
    num = float(value)
    return str(int(num)) if num.is_integer() else f"{num:.1f}"


def filter_dataframe(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    statuses = normalize_filter_values(selected_statuses, ALLOWED_STATUSES)
    states = _resolve_multi_filter(selected_states, ALL_STATES, ALLOWED_STATES)
    preemption = _resolve_multi_filter(
        selected_preemption, ALL_PREEMPTION_RISKS, ALLOWED_PREEMPTION_RISKS
    )
    waiver = _resolve_multi_filter(selected_waiver, ALL_WAIVER_EXPOSURES, ALLOWED_WAIVER_EXPOSURES)
    demos = _resolve_multi_filter(selected_demos, ALL_DEMOS, ALLOWED_DEMOS)

    effective_donut = None
    if isinstance(donut_funding, dict):
        candidate = extract_click_value(donut_funding, field="label")
        if candidate in ALLOWED_FUNDING:
            effective_donut = candidate
    elif isinstance(donut_funding, str) and donut_funding in ALLOWED_FUNDING:
        effective_donut = donut_funding

    if effective_donut is not None:
        funding = [effective_donut]
    else:
        funding = _resolve_multi_filter(selected_funding, ALL_FUNDING, ALLOWED_FUNDING)

    pay_low, pay_high = normalize_numeric_range(payment_range, PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX)
    include_blank_payment = normalize_bool_flag(include_unspecified, default=True)
    cohort_low, cohort_high = normalize_numeric_range(
        cohort_range, COHORT_RANGE_MIN, COHORT_RANGE_MAX
    )
    year_low, year_high = normalize_numeric_range(
        launch_year_range, LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX
    )
    only_evaluated = normalize_bool_flag(evaluated_only, default=False)
    themes = normalize_filter_values(selected_themes, ALLOWED_OUTCOME_THEMES)

    has_payment = df["Monthly_Amount_Min"].notna() & df["Monthly_Amount_Max"].notna()
    payment_match = (
        has_payment & (df["Monthly_Amount_Max"] >= pay_low) & (df["Monthly_Amount_Min"] <= pay_high)
    )
    if include_blank_payment:
        payment_mask = payment_match | (~has_payment)
    else:
        payment_mask = payment_match

    cohort_mask = df["Cohort_Size"].between(cohort_low, cohort_high, inclusive="both")
    year_mask = df["Launch_Year"].between(year_low, year_high, inclusive="both")
    eval_mask = (
        df["Effectiveness_Score"].notna() if only_evaluated else pd.Series(True, index=df.index)
    )
    if themes:
        theme_set = set(themes)
        theme_mask = df["Outcome_Themes"].apply(
            lambda row_themes: bool(theme_set.intersection(row_themes))
        )
    else:
        theme_mask = pd.Series(True, index=df.index)

    return df[
        (df["Status"].isin(statuses))
        & (df["State"].isin(states))
        & (df["Preemption_Risk"].isin(preemption))
        & (df["Waiver_Exposure"].isin(waiver))
        & (df["Demographic"].isin(demos))
        & (df["Funding_Category"].isin(funding))
        & payment_mask
        & cohort_mask
        & year_mask
        & eval_mask
        & theme_mask
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict("records")
    for rec in records:
        for key, val in list(rec.items()):
            if pd.isna(val):
                rec[key] = None
            elif key == "Effectiveness_Score":
                num = float(val)
                rec[key] = int(num) if num.is_integer() else round(num, 1)
        rec["id"] = rec["Jurisdiction"]
    return records


def build_empty_figure(
    title,
    message="No programs match the current filters.<br>Adjust filters or click 'Reset All Filters'.",
):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font={"size": 14, "color": "#2c3e50"},
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis={"visible": False},
        yaxis={"visible": False},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna()
        & (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    if valid_df.empty:
        if filtered_df.empty:
            empty_msg = (
                f"No verified {partner_label.lower()} data matches the current filters.<br>"
                "Adjust filters or click 'Reset All Filters'."
            )
        else:
            count = len(filtered_df)
            noun = "program" if count == 1 else "programs"
            empty_msg = (
                f"No verified {partner_label.lower()} data matches the current filters.<br>"
                f"All {count} matching {noun} currently have 'Unknown' or 'Pending RFP' {partner_label.lower()}s.<br>"
                "Adjust filters or click 'Reset All Filters'."
            )
        return build_empty_figure(title, empty_msg)

    partner_counts = valid_df.groupby(column).size().reset_index(name="Program Count")
    partner_counts = partner_counts.sort_values(
        by=["Program Count", column], ascending=[True, False]
    )

    bar_color = (
        color_sequence[0]
        if isinstance(color_sequence, (list, tuple)) and color_sequence
        else INTAKE_BAR_COLOR
    )
    chart_height = max(360, len(partner_counts) * 32 + 110)

    fig = px.bar(
        partner_counts,
        x="Program Count",
        y=column,
        orientation="h",
        title=title,
        labels={column: partner_label, "Program Count": "Number of Verified Pilots"},
        color_discrete_sequence=[bar_color],
    )
    fig.update_layout(
        autosize=True,
        height=chart_height,
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 30},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_kpi_cards(filtered_df):
    """Build the unified 6-card filter-reactive KPI summary strip."""
    kpis = compute_tab1_kpis(filtered_df)
    pilot_count = kpis["pilot_count"]
    total_cohort = kpis["total_cohort"]
    avg_disb = kpis["avg_disbursement"]
    valid_disb_count = kpis["valid_disbursement_count"]
    non_std_count = kpis["non_standard_disbursement_count"]
    avg_opp = kpis["avg_opportunity_score"]
    completed_outlay = kpis["completed_outlay_total"]
    completed_outlay_count = kpis["completed_outlay_count"]
    ongoing_annual = kpis["ongoing_annualized_total"]
    ongoing_count = kpis["ongoing_annualized_count"]
    tbd_count = kpis["tbd_outlay_count"]

    if avg_disb is not None:
        avg_disb_display = f"${avg_disb:,.0f}/mo"
        if non_std_count > 0:
            disb_subtitle = (
                f"across {valid_disb_count} {'pilot' if valid_disb_count == 1 else 'pilots'} "
                f"· {non_std_count} non-standard"
            )
        else:
            disb_subtitle = (
                f"across {valid_disb_count} {'pilot' if valid_disb_count == 1 else 'pilots'}"
            )
    else:
        avg_disb_display = "N/A"
        if non_std_count > 0:
            disb_subtitle = f"{non_std_count} non-standard (TBD)"
        else:
            disb_subtitle = "no numeric rates in view"

    if completed_outlay_count > 0:
        outlay_display = format_compact_currency(completed_outlay)
        outlay_parts = [f"{completed_outlay_count} completed"]
        if ongoing_count > 0:
            outlay_parts.append(f"{format_compact_currency(ongoing_annual)}/yr active")
        if tbd_count > 0:
            outlay_parts.append(f"{tbd_count} TBD")
        outlay_subtitle = " · ".join(outlay_parts)
    elif ongoing_count > 0:
        outlay_display = f"{format_compact_currency(ongoing_annual)}/yr"
        outlay_parts = [f"{ongoing_count} active run-rate"]
        if tbd_count > 0:
            outlay_parts.append(f"{tbd_count} TBD")
        outlay_subtitle = " · ".join(outlay_parts)
    else:
        outlay_display = "N/A"
        if tbd_count > 0:
            outlay_subtitle = f"{tbd_count} TBD (model in drawer)"
        elif pilot_count > 0:
            outlay_subtitle = "no fixed-term outlays in view"
        else:
            outlay_subtitle = "0 priced pilots in view"

    avg_opp_display = f"{avg_opp:.1f} / 100" if avg_opp is not None else "N/A"

    evaluated = filtered_df["Effectiveness_Score"].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        (
            "Matching Pilots",
            f"{pilot_count:,}",
            f"of {TOTAL_PROGRAMS} total pilots",
            "bi-geo-alt-fill",
            "primary",
        ),
        (
            "Total Cohort Size",
            f"{total_cohort:,}",
            "verified participants",
            "bi-people-fill",
            "success",
        ),
        (
            "Avg Monthly Disbursement",
            avg_disb_display,
            disb_subtitle,
            "bi-cash-coin",
            "warning",
        ),
        (
            "Est. Direct Cash Outlay",
            outlay_display,
            outlay_subtitle,
            "bi-currency-dollar",
            "success",
        ),
        (
            "Avg Opportunity Score",
            avg_opp_display,
            "weighted viability & need",
            "bi-graph-up-arrow",
            "info",
        ),
        (
            "Avg Effectiveness Score",
            avg_eff_display,
            eval_subtitle,
            "bi-award-fill",
            "secondary",
        ),
    ]

    return [
        dbc.Col(
            [
                dbc.Card(
                    [
                        dbc.CardBody(
                            [
                                html.Div(
                                    [
                                        html.Span(
                                            title,
                                            className="text-muted small fw-semibold text-uppercase",
                                        ),
                                        decorative_icon(f"bi {icon} text-{accent} fs-5"),
                                    ],
                                    className="d-flex justify-content-between align-items-center mb-1",
                                ),
                                html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                                html.Div(subtitle, className="text-muted small"),
                            ],
                            className="py-2 px-3",
                        )
                    ],
                    className="shadow-sm border-0 rounded h-100",
                )
            ],
        )
        for title, value, subtitle, icon, accent in cards
    ]


def get_active_filter_parts(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    """Return a list of (label, summary_text) pairs for active sidebar filters."""
    parts = []
    statuses = normalize_filter_values(selected_statuses, ALLOWED_STATUSES)
    if set(statuses) != set(ALL_STATUSES):
        status_text = ", ".join(statuses) if statuses else "None selected"
        parts.append(("Status", status_text))

    states = normalize_filter_values(selected_states, ALLOWED_STATES)
    if states and set(states) != ALLOWED_STATES:
        parts.append(("State", ", ".join(states)))

    preemption = normalize_filter_values(selected_preemption, ALLOWED_PREEMPTION_RISKS)
    if preemption and set(preemption) != ALLOWED_PREEMPTION_RISKS:
        parts.append(("Preemption", ", ".join(preemption)))

    waiver = normalize_filter_values(selected_waiver, ALLOWED_WAIVER_EXPOSURES)
    if waiver and set(waiver) != ALLOWED_WAIVER_EXPOSURES:
        parts.append(("Waiver", ", ".join(waiver)))

    demos = normalize_filter_values(selected_demos, ALLOWED_DEMOS)
    if demos and set(demos) != set(ALL_DEMOS):
        parts.append(("Demographic", ", ".join(demos)))

    effective_donut = (
        donut_funding
        if isinstance(donut_funding, str) and donut_funding in ALLOWED_FUNDING
        else None
    )
    if effective_donut is not None:
        parts.append(("Funding", effective_donut))
    else:
        funding = normalize_filter_values(selected_funding, ALLOWED_FUNDING)
        if funding and set(funding) != set(ALL_FUNDING):
            parts.append(("Funding", ", ".join(funding)))

    pay_low, pay_high = normalize_numeric_range(payment_range, PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX)
    include_blank_payment = normalize_bool_flag(include_unspecified, default=True)
    if [pay_low, pay_high] != DEFAULT_PAYMENT_RANGE:
        parts.append(("Payment", f"${pay_low:,}-${pay_high:,}"))
    if not include_blank_payment:
        parts.append(("Unspecified Amounts", "Excluded"))

    cohort_low, cohort_high = normalize_numeric_range(
        cohort_range, COHORT_RANGE_MIN, COHORT_RANGE_MAX
    )
    if [cohort_low, cohort_high] != DEFAULT_COHORT_RANGE:
        parts.append(("Cohort", f"{cohort_low:,}-{cohort_high:,}"))

    year_low, year_high = normalize_numeric_range(
        launch_year_range, LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX
    )
    if [year_low, year_high] != DEFAULT_LAUNCH_YEAR_RANGE:
        parts.append(("Launch Year", f"{year_low}-{year_high}"))

    if normalize_bool_flag(evaluated_only, default=False):
        parts.append(("Evaluation", "Evaluated only"))

    themes = normalize_filter_values(selected_themes, ALLOWED_OUTCOME_THEMES)
    if themes:
        parts.append(("Outcome Themes", ", ".join(themes)))

    return parts


def build_active_filter_badge(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding,
    matching_count,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    parts = get_active_filter_parts(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    active_filters = len(parts)

    if active_filters == 0:
        return (
            f"All {matching_count} / {TOTAL_PROGRAMS} programs · No active filters",
            "secondary",
        )

    filter_word = "filter" if active_filters == 1 else "filters"
    detail = " · ".join(f"{label}: {val}" for label, val in parts)
    return (
        f"{active_filters} active {filter_word} ({detail}) · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_tab2_filter_summary(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding,
    matching_count,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    """Render read-only active filter summary content for Tab 2."""
    parts = get_active_filter_parts(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    if not parts:
        return (
            [
                html.I(className="bi bi-funnel me-2 text-secondary", **{"aria-hidden": "true"}),
                html.Strong("Active Filters from Strategic Forecast Matrix: ", className="me-1"),
                html.Span(f"None — showing all {matching_count} / {TOTAL_PROGRAMS} programs"),
            ],
            "light",
        )

    badges = [
        dbc.Badge(f"{label}: {val}", color="primary", className="me-2 my-1 px-2 py-1 fw-normal")
        for label, val in parts
    ]
    return (
        [
            html.I(className="bi bi-funnel-fill me-2 text-primary", **{"aria-hidden": "true"}),
            html.Strong(
                "Active Filters from Strategic Forecast Matrix: ", className="me-2 text-dark"
            ),
            *badges,
            html.Span(
                f"({matching_count} / {TOTAL_PROGRAMS} programs)",
                className="text-secondary small ms-1",
            ),
        ],
        "light",
    )


def _get_evaluated_subset(filtered_df: pd.DataFrame) -> pd.DataFrame:
    """Return rows with published numeric Effectiveness_Score values."""
    if filtered_df is None or filtered_df.empty:
        return df.iloc[0:0].copy()
    return filtered_df[filtered_df["Effectiveness_Score"].notna()].copy()


def _compute_outcome_theme_counts(evaluated_df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate outcome theme frequencies across matching evaluated pilots."""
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
    counts_df = pd.DataFrame(rows)
    return counts_df.sort_values(
        by=["Pilots", "Outcome_Theme"], ascending=[False, True]
    ).reset_index(drop=True)


def build_outcomes_theme_figure(
    filtered_df: pd.DataFrame,
    evaluated_df: pd.DataFrame | None = None,
    counts_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build a horizontal bar chart of standardized outcome themes across evaluated pilots."""
    if evaluated_df is None:
        evaluated_df = _get_evaluated_subset(filtered_df)
    if evaluated_df.empty:
        return build_empty_figure(
            "Published Outcome Themes",
            message=(
                "No matching pilots have published evaluations.<br>"
                "Adjust filters or click 'Reset All Filters'."
            ),
        )

    if counts_df is None:
        counts_df = _compute_outcome_theme_counts(evaluated_df)
    nonzero_df = counts_df[counts_df["Pilots"] > 0].copy()
    if nonzero_df.empty:
        return build_empty_figure(
            "Published Outcome Themes",
            message=(
                "No standardized outcome themes matched the current evaluated pilots.<br>"
                "Adjust filters or click 'Reset All Filters'."
            ),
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
        autosize=True,
        margin={"r": 36, "t": 44, "l": 12, "b": 36},
        xaxis={"dtick": 1, "automargin": True, "rangemode": "tozero"},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        title={"font": {"size": 14}, "x": 0.02, "xanchor": "left"},
    )
    return fig


def build_outcomes_theme_a11y_summary(
    filtered_df: pd.DataFrame,
    evaluated_df: pd.DataFrame | None = None,
    counts_df: pd.DataFrame | None = None,
):
    """Build accessible text summary and companion table for the outcome themes chart."""
    if evaluated_df is None:
        evaluated_df = _get_evaluated_subset(filtered_df)
    if evaluated_df.empty:
        summary = render_summary_text(
            "No matching pilots have published evaluations. Adjust filters or click 'Reset All Filters'."
        )
        table = render_accessible_table(
            pd.DataFrame(columns=["Outcome_Theme", "Pilots", "Share_Pct"]),
            caption="Evaluated Pilot Outcome Theme Frequencies",
            columns=[
                ("Outcome_Theme", "Outcome Theme"),
                ("Pilots", "Evaluated Pilots"),
                ("Share_Pct", "Share (%)"),
            ],
            empty_message="No matching pilots have published evaluations.",
        )
        return summary, table

    if counts_df is None:
        counts_df = _compute_outcome_theme_counts(evaluated_df)
    active_counts = counts_df[counts_df["Pilots"] > 0]
    top_row = active_counts.iloc[0] if not active_counts.empty else counts_df.iloc[0]
    summary = render_summary_text(
        f"Outcome theme synthesis across {len(evaluated_df)} evaluated pilots covering "
        f"{len(active_counts)} themes. Most frequent theme: {top_row['Outcome_Theme']} "
        f"({int(top_row['Pilots'])} pilots, {top_row['Share_Pct']:.1f}%)."
    )
    table = render_accessible_table(
        counts_df,
        caption="Evaluated Pilot Outcome Theme Frequencies",
        columns=[
            ("Outcome_Theme", "Outcome Theme"),
            ("Pilots", "Evaluated Pilots"),
            ("Share_Pct", "Share (%)"),
        ],
        formatters={"Share_Pct": lambda v: f"{float(v):.1f}%"},
    )
    return summary, table


def build_outcomes_score_figure(
    filtered_df: pd.DataFrame,
    evaluated_df: pd.DataFrame | None = None,
) -> go.Figure:
    """Build an effectiveness score comparison chart across matching evaluated pilots."""
    if evaluated_df is None:
        evaluated_df = _get_evaluated_subset(filtered_df)
    if evaluated_df.empty:
        return build_empty_figure(
            "Effectiveness Score Comparison",
            message=(
                "No matching pilots have published evaluations.<br>"
                "Adjust filters or click 'Reset All Filters'."
            ),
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
    chart_height = max(340, min(620, 120 + len(ordered_df) * 24))
    fig.update_layout(
        autosize=True,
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


def build_outcomes_score_a11y_summary(
    filtered_df: pd.DataFrame,
    evaluated_df: pd.DataFrame | None = None,
):
    """Build accessible text summary and companion table for the effectiveness score chart."""
    if evaluated_df is None:
        evaluated_df = _get_evaluated_subset(filtered_df)
    if evaluated_df.empty:
        summary = render_summary_text(
            "No matching pilots have published effectiveness scores. Adjust filters or click 'Reset All Filters'."
        )
        table = render_accessible_table(
            pd.DataFrame(columns=["Jurisdiction", "Demographic", "Effectiveness_Score"]),
            caption="Evaluated Pilot Effectiveness Scores",
            columns=[
                ("Jurisdiction", "Jurisdiction"),
                ("Demographic", "Target Cohort"),
                ("Effectiveness_Score", "Effectiveness Score"),
            ],
            empty_message="No matching pilots have published evaluations.",
        )
        return summary, table

    ordered_df = evaluated_df.sort_values(
        by=["Effectiveness_Score", "Jurisdiction"], ascending=[False, True]
    )
    avg_score = ordered_df["Effectiveness_Score"].mean()
    min_score = _format_score(ordered_df["Effectiveness_Score"].min())
    max_score = _format_score(ordered_df["Effectiveness_Score"].max())
    summary = render_summary_text(
        f"Effectiveness scores across {len(ordered_df)} evaluated pilots range from {min_score} "
        f"to {max_score} (average {avg_score:.1f} / 100)."
    )
    table = render_accessible_table(
        ordered_df,
        caption="Evaluated Pilot Effectiveness Scores",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Demographic", "Target Cohort"),
            ("Cohort_Size", "Cohort Size"),
            ("Effectiveness_Score", "Effectiveness Score"),
        ],
        formatters={
            "Cohort_Size": lambda v: f"{int(v):,}" if pd.notna(v) else "N/A",
            "Effectiveness_Score": lambda v: f"{_format_score(v)} / 100" if pd.notna(v) else "N/A",
        },
        max_rows=max(len(ordered_df), 50),
    )
    return summary, table


def build_outcomes_empty_state() -> dbc.Alert:
    """Render an explicit empty-state alert when zero evaluated pilots match current filters."""
    return dbc.Alert(
        [
            html.Div(
                [
                    decorative_icon("bi bi-clipboard2-x me-2 fs-5 text-warning"),
                    html.Strong("No matching pilots have published evaluations."),
                ],
                className="d-flex align-items-center mb-1",
            ),
            html.P(
                "Published evaluation scores and outcome summaries are currently available for "
                "completed pilots. Adjust your status, demographic, or range filters, or click "
                "'Reset All Filters' in the sidebar to explore evaluated programs.",
                className="mb-0 small",
            ),
        ],
        color="light",
        className="border border-warning text-dark mb-0",
    )


def build_outcomes_synthesis_table(
    filtered_df: pd.DataFrame,
    evaluated_df: pd.DataFrame | None = None,
):
    """Build a filter-reactive table of evaluated pilots with themes, summaries, and safe report links."""
    if evaluated_df is None:
        evaluated_df = _get_evaluated_subset(filtered_df)
    if evaluated_df.empty:
        return html.Div()

    ordered_df = evaluated_df.sort_values(
        by=["Effectiveness_Score", "Jurisdiction"], ascending=[False, True]
    )
    body_rows = []
    for _, row in ordered_df.iterrows():
        jurisdiction = str(row["Jurisdiction"])
        score_text = f"{_format_score(row['Effectiveness_Score'])} / 100"
        themes = row.get("Outcome_Themes") or ()
        theme_badges = (
            html.Div(
                [
                    dbc.Badge(
                        theme,
                        color="light",
                        text_color="dark",
                        className="border fw-normal me-1 mb-1",
                    )
                    for theme in themes
                ],
                className="d-flex flex-wrap",
            )
            if themes
            else html.Span("—", className="text-muted")
        )
        summary_text = (
            str(row["Eval_Summary"]).strip()
            if _is_populated(row.get("Eval_Summary"))
            else "Summary unavailable."
        )
        eval_link = row.get("Eval_Link")
        if _is_safe_http_url(eval_link):
            report_anchor = html.A(
                [
                    "Report ",
                    decorative_icon("bi bi-box-arrow-up-right"),
                ],
                href=str(eval_link).strip(),
                target="_blank",
                rel="noopener noreferrer",
                className="link-primary text-nowrap fw-semibold",
                **{
                    "aria-label": f"Read evaluation report for {jurisdiction} (opens in new tab)",
                },
            )
            if _is_archived_link(eval_link, row.get("Eval_Link_Status")):
                report_cell = html.Span(
                    [report_anchor, _build_archived_badge(class_name="ms-1")],
                    className="text-nowrap",
                )
            else:
                report_cell = report_anchor
        else:
            report_cell = html.Span("Unavailable", className="text-muted small")

        body_rows.append(
            html.Tr(
                [
                    html.Td(
                        dbc.Button(
                            jurisdiction,
                            id={"type": "outcomes-open-drawer", "jurisdiction": jurisdiction},
                            color="link",
                            size="sm",
                            className="p-0 text-start fw-semibold text-decoration-none",
                            title=f"Open full provenance & evaluation details for {jurisdiction}",
                        )
                    ),
                    html.Td(
                        dbc.Badge(score_text, color="success", className="px-2 py-1"),
                        className="text-nowrap",
                    ),
                    html.Td(theme_badges),
                    html.Td(summary_text, className="small"),
                    html.Td(report_cell, className="text-nowrap"),
                ]
            )
        )

    return html.Div(
        [
            semantic_heading(
                [
                    decorative_icon("bi bi-journal-check me-2 text-primary"),
                    f"Published Evaluation Findings & Reports ({len(ordered_df)} Evaluated Pilots)",
                ],
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mt-3 mb-2",
            ),
            html.Div(
                dbc.Table(
                    [
                        html.Caption(
                            f"Cross-Pilot Evaluation Findings and Report Links ({len(ordered_df)} evaluated pilots)",
                            style={"captionSide": "top"},
                            className="fw-semibold small text-dark py-1",
                        ),
                        html.Thead(
                            html.Tr(
                                [
                                    html.Th("Jurisdiction", scope="col"),
                                    html.Th("Effectiveness Score", scope="col"),
                                    html.Th("Outcome Themes", scope="col"),
                                    html.Th("Evaluation Summary", scope="col"),
                                    html.Th("Report", scope="col"),
                                ]
                            ),
                            className="table-light",
                        ),
                        html.Tbody(body_rows),
                    ],
                    bordered=True,
                    striped=True,
                    hover=True,
                    size="sm",
                    className="mb-0 align-middle",
                ),
                className="table-responsive",
                style={"maxHeight": "380px", "overflowY": "auto"},
                tabIndex=0,
                role="region",
                **{"aria-label": "Published evaluation findings and report links table"},
            ),
        ]
    )


def _is_economic_overlay_enabled(toggle_value) -> bool:
    """Return True when the timeline economic context switch is enabled."""
    if isinstance(toggle_value, bool):
        return toggle_value
    if isinstance(toggle_value, (list, tuple, set)):
        return "show" in toggle_value
    return False


def build_pilot_timeline_figure(
    filtered_df: pd.DataFrame,
    show_economic_context: bool = False,
    economic_context: dict | None = None,
) -> go.Figure:
    """Build an interactive WCAG 2.2 AA horizontal timeline chart for filtered pilots."""
    if filtered_df is None or filtered_df.empty:
        return build_empty_figure("Pilot Timelines (2018\u20132027)")

    ordered_df = filtered_df.copy()
    ordered_df["_sort_start"] = pd.to_datetime(ordered_df["Timeline_Start"], errors="coerce")
    ordered_df = ordered_df.sort_values(
        by=["_sort_start", "Jurisdiction"], ascending=[False, True], na_position="last"
    )

    context_data = ECONOMIC_CONTEXT if economic_context is None else economic_context
    econ_series = context_data.get("series", []) if isinstance(context_data, dict) else []
    policy_markers = (
        context_data.get("policy_markers", []) if isinstance(context_data, dict) else []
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
                line={
                    "color": ACCESSIBLE_CHART_PALETTE[0],
                    "width": 2.5,
                    "dash": "solid",
                },
                marker={
                    "color": ACCESSIBLE_CHART_PALETTE[0],
                    "symbol": "circle",
                    "size": 6,
                },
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
                line={
                    "color": ACCESSIBLE_CHART_PALETTE[1],
                    "width": 2.5,
                    "dash": "dash",
                },
                marker={
                    "color": ACCESSIBLE_CHART_PALETTE[1],
                    "symbol": "square",
                    "size": 6,
                },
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
                    marker={
                        "color": color,
                        "line": {"color": "#1f2937", "width": 0.75},
                    },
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
                line={
                    "color": ACCESSIBLE_CHART_PALETTE[6],
                    "width": 1.5,
                    "dash": "dot",
                },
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
                "text": (
                    "Pilot Timelines & U.S. Economic Context (2018\u20132027) "
                    "— Click any pilot bar or marker for details"
                ),
                "font": {"size": 14, "color": "#2c3e50"},
                "y": 0.99,
            },
            barmode="overlay",
            autosize=True,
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
            "font": {"size": 14, "color": "#2c3e50"},
        },
        barmode="overlay",
        autosize=True,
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


def build_timeline_a11y_summary(
    filtered_df: pd.DataFrame,
    show_economic_context: bool = False,
    economic_context: dict | None = None,
):
    """Build accessible summary text and companion table for the Pilot Timelines view."""
    count = len(filtered_df)
    if count == 0:
        summary = render_summary_text("No pilot timelines match the current filters.")
    else:
        counts = filtered_df["Timeline_Category"].value_counts().to_dict()
        breakdown = ", ".join(f"{cnt} {cat}" for cat, cnt in counts.items())
        summary_text = (
            f"Pilot timelines chart showing {count} guaranteed income programs "
            f"across 2018\u20132027 ({breakdown})."
        )
        if show_economic_context:
            context_data = ECONOMIC_CONTEXT if economic_context is None else economic_context
            econ_series = context_data.get("series", []) if isinstance(context_data, dict) else []
            policy_markers = (
                context_data.get("policy_markers", []) if isinstance(context_data, dict) else []
            )
            if econ_series:
                peak_unemp = max(econ_series, key=lambda pt: pt["unemployment_rate"])
                peak_cpi = max(econ_series, key=lambda pt: pt["cpi_yoy_inflation"])
                marker_labels = ", ".join(m["label"] for m in policy_markers)
                econ_clause = (
                    " Economic context overlay enabled (BLS LNS14000000 & CUSR0000SA0, "
                    f"2018\u20132026): U.S. unemployment peaked at "
                    f"{peak_unemp['unemployment_rate']:.1f}% "
                    f"({peak_unemp.get('quarter', peak_unemp['date'])}) and CPI-U YoY inflation "
                    f"peaked at {peak_cpi['cpi_yoy_inflation']:.1f}% "
                    f"({peak_cpi.get('quarter', peak_cpi['date'])})"
                )
                if marker_labels:
                    econ_clause += f"; policy-era markers: {marker_labels}."
                else:
                    econ_clause += "."
                summary_text += econ_clause
        summary = render_summary_text(summary_text)
    table = render_accessible_table(
        filtered_df,
        caption="Pilot Timelines Data",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Status", "Status"),
            ("Timeline", "Timeline"),
            ("Timeline_Category", "Timeline Category"),
            ("Disbursement_Monthly", "Monthly Payment"),
            ("Cohort_Size", "Cohort Size"),
        ],
        max_rows=max(count, 50),
    )
    return summary, table


def build_offcanvas_content(loc_data, today: datetime.date | None = None) -> html.Div:
    """Build the unified offcanvas detail drawer with provenance, playbook, and score formulas."""
    status = loc_data.get("Status", "Unknown")
    status_color = (
        "warning"
        if status == "Target Opportunity"
        else "success"
        if "Active Pilot" in str(status)
        else "secondary"
        if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get("Cohort_Size", 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = (
        loc_data.get("Disbursement_Monthly", "N/A")
        if _is_populated(loc_data.get("Disbursement_Monthly"))
        else "N/A"
    )
    min_amt = loc_data.get("Monthly_Amount_Min")
    max_amt = loc_data.get("Monthly_Amount_Max")
    numeric_range_label = ""
    if pd.notna(min_amt) and pd.notna(max_amt):
        min_int, max_int = round(float(min_amt)), round(float(max_amt))
        if min_int == max_int:
            numeric_range_label = f" (${min_int:,}/mo recurring)"
        else:
            numeric_range_label = f" (${min_int:,}\u2013${max_int:,}/mo recurring)"

    timeline = loc_data.get("Timeline", "N/A") if _is_populated(loc_data.get("Timeline")) else "N/A"
    fiscal = compute_pilot_fiscal_metrics(loc_data)

    verified_date = (
        ""
        if pd.isna(loc_data.get("Last_Verified_Date"))
        else str(loc_data.get("Last_Verified_Date")).strip()
    )
    record_stale = is_record_stale(verified_date, today=today)
    source_url = (
        "" if pd.isna(loc_data.get("Source_URL")) else str(loc_data.get("Source_URL")).strip()
    )

    content_elements = [
        semantic_heading(
            loc_data["Jurisdiction"], level=2, visual_level=4, class_name="text-primary fw-bold"
        ),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(
            loc_data.get("Demographic", "N/A"), color="info", className="me-2 mb-3 px-3 py-2"
        ),
        html.Hr(),
    ]

    content_elements.append(
        html.Div(
            [
                html.P(
                    [
                        html.I(
                            className="bi bi-calendar-event me-2 text-primary",
                            **{"aria-hidden": "true"},
                        ),
                        html.B("Active Timeline: "),
                        timeline,
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-clock-history me-2 text-primary",
                            **{"aria-hidden": "true"},
                        ),
                        html.B("Duration: "),
                        fiscal["Duration_Display"],
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-people-fill me-2 text-primary",
                            **{"aria-hidden": "true"},
                        ),
                        html.B("Cohort Size: "),
                        cohort_display,
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-cash-coin me-2 text-success", **{"aria-hidden": "true"}
                        ),
                        html.B("Monthly Disbursement: "),
                        f"{disbursement_monthly}{numeric_range_label}",
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-currency-dollar me-2 text-success",
                            **{"aria-hidden": "true"},
                        ),
                        html.B(f"{fiscal['Outlay_Label']}: "),
                        html.Span(fiscal["Outlay_Display"], className="fw-semibold text-dark"),
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-person-check-fill me-2 text-success",
                            **{"aria-hidden": "true"},
                        ),
                        html.B("Per-Recipient Transfer: "),
                        html.Span(
                            fiscal["Per_Recipient_Display"],
                            className="fw-semibold text-success",
                        ),
                    ],
                    className="mb-0 pt-1 border-top",
                ),
            ],
            className="small text-muted mb-3 bg-light p-2 rounded border",
        )
    )

    content_elements.append(
        dbc.Button(
            [
                decorative_icon("bi bi-graph-down-arrow me-2"),
                "Simulate Benefits Cliff",
            ],
            id={
                "type": "offcanvas-simulate-cliff-btn",
                "jurisdiction": str(loc_data["Jurisdiction"]),
            },
            color="success",
            size="sm",
            className="w-100 mb-3 fw-semibold",
            title="Open the Benefits Cliff Simulator pre-filled with this pilot's state and monthly stipend",
        )
    )

    has_unverified_link = _record_has_unverified_link(loc_data)
    if record_stale:
        verification_badge = dbc.Badge("Stale", color="danger", className="ms-1")
    elif has_unverified_link:
        verification_badge = dbc.Badge(
            "Unverified Link", color="warning", text_color="dark", className="ms-1"
        )
    else:
        verification_badge = dbc.Badge("Current", color="success", className="ms-1")

    provenance_children = [
        semantic_heading(
            [
                html.I(className="bi bi-shield-check me-2", **{"aria-hidden": "true"}),
                "Verified Provenance & Evaluation",
            ],
            level=3,
            visual_level=6,
            class_name="fw-bold text-dark mb-2",
        ),
        html.P(
            [
                html.B("Last Verified: "),
                verified_date or "Unknown",
                " ",
                verification_badge,
            ],
            className="small text-dark mb-1",
        ),
    ]
    if _is_safe_http_url(source_url):
        source_link_children: list = [
            html.B("Primary Source: "),
            html.A(
                source_url,
                href=source_url,
                target="_blank",
                rel="noopener noreferrer",
                className="text-break",
            ),
        ]
        if _is_archived_link(source_url, loc_data.get("Source_Link_Status")):
            source_link_children.append(_build_archived_badge(class_name="ms-2"))
        provenance_children.append(
            html.P(
                source_link_children,
                className="small mb-0",
            )
        )
    content_elements.append(
        html.Div(provenance_children, className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div(
            [
                semantic_heading(
                    [
                        html.I(className="bi bi-server me-2", **{"aria-hidden": "true"}),
                        "Administration & Tech Stack",
                    ],
                    level=3,
                    visual_level=6,
                    class_name="fw-bold text-dark mb-2",
                ),
                html.P(
                    [html.B("Intake Partner: "), loc_data.get("Intake_Partner", "N/A")],
                    className="small text-primary mb-1",
                ),
                html.P(
                    [html.B("Disbursement Partner: "), loc_data.get("Disbursement_Partner", "N/A")],
                    className="small text-success mb-2",
                ),
                html.P(
                    loc_data.get("Vendor_Rationale", "N/A"),
                    className="small text-muted mb-0 bg-white p-2 rounded border",
                ),
            ],
            className="bg-light p-3 rounded border mb-3",
        )
    )

    content_elements.append(
        html.Div(
            [
                semantic_heading(
                    [
                        html.I(className="bi bi-wallet2 me-2", **{"aria-hidden": "true"}),
                        "Funding Source & Mechanism",
                    ],
                    level=3,
                    visual_level=6,
                    class_name="fw-bold text-dark mb-1",
                ),
                html.P(
                    f"Category: {loc_data.get('Funding_Category', 'N/A')}",
                    className="small fw-bold text-primary mb-1",
                ),
                html.P(
                    loc_data.get("Funding_Detail", "Detailed funding data verified."),
                    className="small text-muted mb-0 bg-white p-2 rounded border",
                ),
            ],
            className="bg-light p-3 rounded border mb-3",
        )
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get("Deployment_Playbook")
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div(
                [
                    semantic_heading(
                        [
                            html.I(
                                className="bi bi-compass me-2 text-warning",
                                **{"aria-hidden": "true"},
                            ),
                            "Deployment Playbook",
                        ],
                        level=3,
                        visual_level=6,
                        class_name="fw-bold text-dark mb-2",
                    ),
                    html.P(
                        str(deployment_playbook).strip(),
                        className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle",
                    ),
                ],
                className="bg-light p-3 rounded border mb-3",
            )
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get("Effectiveness_Score")
    eval_summary = loc_data.get("Eval_Summary")
    eval_link = loc_data.get("Eval_Link")
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            semantic_heading(
                [
                    html.I(className="bi bi-award me-2 text-success", **{"aria-hidden": "true"}),
                    "Impact & Evaluation Outcomes",
                ],
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mb-2",
            ),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div(
                    [
                        dbc.Badge(
                            f"Effectiveness Score: {_format_score(eff_score)}/100",
                            color="success",
                            className="mb-2 px-2 py-1",
                        )
                    ]
                )
            )
        if has_eval_summary:
            eval_children.append(
                html.P(
                    str(eval_summary).strip(),
                    className="small text-muted mb-2 bg-white p-2 rounded border",
                )
            )
        if has_safe_link:
            eval_anchor = html.A(
                [
                    html.I(className="bi bi-box-arrow-up-right me-1", **{"aria-hidden": "true"}),
                    "View Official Evaluation Report",
                ],
                href=str(eval_link).strip(),
                target="_blank",
                rel="noopener noreferrer",
                className="btn btn-sm btn-outline-primary",
            )
            if _is_archived_link(eval_link, loc_data.get("Eval_Link_Status")):
                eval_children.append(
                    html.Div(
                        [eval_anchor, _build_archived_badge(class_name="ms-2")],
                        className="d-flex align-items-center flex-wrap gap-1",
                    )
                )
            else:
                eval_children.append(eval_anchor)
        content_elements.append(
            html.Div(eval_children, className="bg-light p-3 rounded border mb-3")
        )

    content_elements.extend(
        [
            semantic_heading(
                "Policy Evaluation Rationale",
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mt-3",
            ),
            html.P(
                loc_data.get(
                    "Rationale",
                    "Part of the rapidly expanding national network of guaranteed income pilots.",
                ),
                className="small text-muted border-start border-3 border-primary ps-3 mb-3",
            ),
        ]
    )

    preemption_risk = loc_data.get("Preemption_Risk")
    preemption_penalty = loc_data.get("Preemption_Penalty")
    waiver_exposure = loc_data.get("Waiver_Exposure")
    waiver_penalty = loc_data.get("Waiver_Penalty")
    content_elements.append(
        html.Div(
            [
                semantic_heading(
                    [
                        html.I(
                            className="bi bi-shield-exclamation me-2", **{"aria-hidden": "true"}
                        ),
                        "Legal & Benefits Risk Profile",
                    ],
                    level=3,
                    visual_level=6,
                    class_name="fw-bold text-dark mb-2",
                ),
                html.Div(
                    [
                        html.Div(
                            [
                                html.Span(
                                    "Preemption Risk: ",
                                    className="small fw-semibold text-dark me-1",
                                ),
                                _preemption_risk_badge(
                                    preemption_risk,
                                    preemption_penalty,
                                    class_name="px-2 py-1",
                                ),
                            ],
                            className="d-flex align-items-center justify-content-between bg-white p-2 rounded border mb-2",
                        ),
                        html.Div(
                            [
                                html.Span(
                                    "Benefits Waiver Exposure: ",
                                    className="small fw-semibold text-dark me-1",
                                ),
                                _waiver_exposure_badge(
                                    waiver_exposure,
                                    waiver_penalty,
                                    class_name="px-2 py-1",
                                ),
                            ],
                            className="d-flex align-items-center justify-content-between bg-white p-2 rounded border mb-0",
                        ),
                    ],
                ),
            ],
            className="bg-light p-3 rounded border mb-3",
            id="offcanvas-policy-risk-profile",
        )
    )

    need_math = loc_data.get("Need_Math")
    viability_math = loc_data.get("Viability_Math")
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} \u00d7 0.6) + Need ({loc_data.get('Need_Index', 0)} \u00d7 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        semantic_heading(
            [
                html.I(className="bi bi-calculator me-2", **{"aria-hidden": "true"}),
                "Score Calculations & Formulas",
            ],
            level=3,
            visual_level=6,
            class_name="fw-bold text-primary mb-2",
        ),
        html.P(
            [
                html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "),
                html.Span(str(need_math) if _is_populated(need_math) else "N/A"),
            ],
            className="small text-dark mb-2 bg-white p-2 rounded border",
        ),
        html.P(
            [
                html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "),
                html.Span(str(viability_math) if _is_populated(viability_math) else "N/A"),
            ],
            className="small text-dark mb-2 bg-white p-2 rounded border",
        ),
        html.P(
            [
                html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "),
                html.I(dynamic_opp_math),
            ],
            className="small fw-bold text-dark mb-0 bg-white p-2 rounded border",
        ),
    ]
    content_elements.append(
        html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        dbc.Accordion(
            [
                dbc.AccordionItem(
                    [
                        html.P(
                            [
                                html.B("Structural Need Index: "),
                                "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure.",
                            ],
                            className="small text-muted mb-2",
                        ),
                        html.P(
                            [
                                html.B("Launch Viability Score: "),
                                "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions.",
                            ],
                            className="small text-muted mb-2",
                        ),
                        html.P(
                            [
                                html.B("Opportunity Score Logic: "),
                                "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows.",
                            ],
                            className="small text-muted mb-0",
                        ),
                    ],
                    title="Methodology & Framework Rationale",
                    item_id="methodology-rationale",
                )
            ],
            id="methodology-accordion",
            start_collapsed=True,
            flush=True,
            className="mb-3 border rounded",
        )
    )

    return html.Div(content_elements)


# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.icons.BOOTSTRAP])
app.title = "Guaranteed Basic Income (GBI) Strategic Evaluation Engine"
app.index_string = """<!DOCTYPE html>
<html lang="en">
    <head>
        {%metas%}
        <title>{%title%}</title>
        {%favicon%}
        {%css%}
    </head>
    <body>
        {%app_entry%}
        <footer>
            {%config%}
            {%scripts%}
            {%renderer%}
        </footer>
    </body>
</html>
"""
server = app.server

ALL_JURISDICTION_OPTIONS = [
    {"label": j, "value": j} for j in sorted(df["Jurisdiction"].dropna().unique().tolist())
]

app.layout = dbc.Container(
    [
        # ACCESSIBLE SKIP LINK
        html.A(
            "Skip to main content",
            href="#main-content",
            className="visually-hidden-focusable position-absolute top-0 start-0 p-2 bg-primary text-white rounded",
        ),
        dcc.Location(id="url", refresh=False),
        dcc.Store(id="donut-funding-store", data=None),
        dcc.Store(
            id="shared-filter-store",
            data={
                "statuses": ALL_STATUSES,
                "demos": ALL_DEMOS,
                "funding": ALL_FUNDING,
                "donut_funding": None,
                "payment_range": DEFAULT_PAYMENT_RANGE,
                "include_unspecified": True,
                "cohort_range": DEFAULT_COHORT_RANGE,
                "launch_year_range": DEFAULT_LAUNCH_YEAR_RANGE,
                "evaluated_only": False,
                "outcome_themes": [],
            },
        ),
        dcc.Store(id="pinned-pilots-store", data=[]),
        dcc.Store(id="active-jurisdiction-store", data=None),
        dcc.Store(id="pin-limit-message-store", data=None),
        dcc.Store(id="budget-summary-text-store", data=""),
        dcc.Download(id="download-comparison-md"),
        dcc.Download(id="download-comparison-csv"),
        dcc.Download(id="download-directory-full-csv"),
        # GLOBAL HEADER
        html.Header(
            dbc.Row(
                [
                    dbc.Col(
                        [
                            semantic_heading(
                                [
                                    decorative_icon("bi bi-bank me-2 text-primary"),
                                    "Guaranteed Basic Income (",
                                    _acronym_badge(
                                        "GBI",
                                        "acronym-gbi-header",
                                        "Guaranteed Basic Income: recurring, unconditional cash payments targeted to specific low-income or vulnerable populations.",
                                    ),
                                    "): Strategic Partnership & Evaluation Engine",
                                ],
                                level=1,
                                visual_level=2,
                                class_name="mt-4 fw-bold text-dark",
                            ),
                            html.P(
                                "National directory tracking verified municipal partnerships, software market share, and compliance frameworks.",
                                className="lead text-muted mb-3",
                            ),
                        ],
                        md=8,
                    ),
                    dbc.Col(
                        [
                            html.Div(
                                [
                                    build_freshness_badges(freshness_summary),
                                    dbc.Button(
                                        [
                                            decorative_icon("bi bi-link-45deg me-1"),
                                            "Copy View Link",
                                        ],
                                        id="copy-view-link-btn",
                                        color="outline-primary",
                                        size="sm",
                                        className="d-inline-flex align-items-center text-nowrap mb-2",
                                        title="Copy shareable link to the current dashboard view",
                                    ),
                                ],
                                className="d-flex flex-column align-items-md-end gap-1",
                            ),
                        ],
                        md=4,
                        className="d-flex justify-content-md-end align-items-start",
                    ),
                ]
            )
        ),
        # PERSISTENT ACCESSIBLE LIVE REGIONS
        live_region("dashboard-status-live", politeness="polite"),
        live_region("dashboard-alert-live", politeness="assertive"),
        live_region("vendor-status-live", politeness="polite"),
        live_region("vendor-alert-live", politeness="assertive"),
        live_region("comparison-status-live", politeness="polite"),
        # GLOBAL DYNAMIC KPI SUMMARY STRIP
        dbc.Row(
            id="kpi-summary-strip",
            children=build_kpi_cards(df),
            className="row-cols-2 row-cols-md-3 row-cols-lg-6 g-2 mb-3",
        ),
        # DASHBOARD SECTION NAVIGATION
        html.Nav(
            dbc.Tabs(
                [
                    dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1"),
                    dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market"),
                    dbc.Tab(label="National Basic Income Directory (GBI / UBI)", tab_id="tab-2"),
                ],
                id="tabs",
                active_tab="tab-1",
                className="mt-2",
            ),
            **{"aria-label": "Dashboard sections"},
        ),
        # MAIN CONTENT LANDMARK
        html.Main(
            id="main-content",
            tabIndex="-1",
            children=[
                # PERSISTENT PINNED COMPARISON TRAY (SHARED ACROSS ALL TABS)
                html.Div(
                    id="comparison-tray-container",
                    children=[
                        dbc.Card(
                            [
                                dbc.CardBody(
                                    [
                                        html.Div(
                                            [
                                                html.Div(
                                                    [
                                                        decorative_icon(
                                                            "bi bi-pin-angle-fill text-primary me-2"
                                                        ),
                                                        html.Span(
                                                            "Compare Tray",
                                                            className="fw-bold small text-dark me-2",
                                                        ),
                                                        dbc.Badge(
                                                            "0 / 4",
                                                            id="pinned-count-badge",
                                                            color="secondary",
                                                            className="me-2",
                                                        ),
                                                        html.Div(
                                                            id="comparison-tray-chips",
                                                            children=build_comparison_tray_chips(
                                                                []
                                                            ),
                                                            className="d-inline-flex flex-wrap align-items-center",
                                                        ),
                                                    ],
                                                    className="d-flex flex-wrap align-items-center gap-1",
                                                ),
                                                html.Div(
                                                    [
                                                        dbc.Button(
                                                            [
                                                                decorative_icon(
                                                                    "bi bi-layout-split me-1"
                                                                ),
                                                                "Compare (0)",
                                                            ],
                                                            id="open-compare-modal-btn",
                                                            color="primary",
                                                            size="sm",
                                                            disabled=True,
                                                        ),
                                                        dbc.Button(
                                                            [
                                                                decorative_icon(
                                                                    "bi bi-file-earmark-text me-1"
                                                                ),
                                                                "Export Cited Brief (MD)",
                                                            ],
                                                            id="tray-export-brief-btn",
                                                            color="outline-primary",
                                                            size="sm",
                                                            disabled=True,
                                                        ),
                                                        dbc.Button(
                                                            "Clear",
                                                            id="clear-pins-btn",
                                                            color="outline-secondary",
                                                            size="sm",
                                                            disabled=True,
                                                        ),
                                                    ],
                                                    className="d-flex flex-wrap align-items-center gap-2 flex-shrink-0",
                                                ),
                                            ],
                                            className="d-flex flex-wrap justify-content-between align-items-center gap-2",
                                        ),
                                        html.Div(id="comparison-tray-feedback"),
                                    ],
                                    className="py-2 px-3",
                                )
                            ],
                            id="comparison-tray-bar",
                            className="shadow-sm border-0 rounded mt-3 mb-0",
                        )
                    ],
                ),
                # ---------------------------------------------------------
                # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
                # ---------------------------------------------------------
                html.Div(
                    id="tab-1-panel",
                    role="tabpanel",
                    style={"display": "block"},
                    children=[
                        dbc.Row(
                            [
                                # Left Control Panel
                                dbc.Col(
                                    [
                                        html.Aside(
                                            dbc.Card(
                                                [
                                                    dbc.CardHeader(
                                                        semantic_heading(
                                                            [
                                                                decorative_icon(
                                                                    "bi bi-funnel me-2"
                                                                ),
                                                                "Evaluation Filters",
                                                            ],
                                                            level=2,
                                                            visual_level=6,
                                                            class_name="fw-bold text-white mb-0",
                                                        ),
                                                        className="bg-dark text-white",
                                                    ),
                                                    dbc.CardBody(
                                                        [
                                                            html.Label(
                                                                "Quick Jurisdiction Lookup:",
                                                                id="jurisdiction-search-label",
                                                                htmlFor="jurisdiction-search",
                                                                className="fw-bold mb-1 text-dark",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="jurisdiction-search",
                                                                options=build_jurisdiction_options(
                                                                    df
                                                                ),
                                                                value=None,
                                                                placeholder="Jump to a jurisdiction...",
                                                                searchable=True,
                                                                clearable=True,
                                                                className="mb-2",
                                                            ),
                                                            dbc.Button(
                                                                "Open Program Details",
                                                                id="open-details-btn",
                                                                color="secondary",
                                                                size="sm",
                                                                className="w-100 mb-3",
                                                            ),
                                                            html.Label(
                                                                "1. Forecast Overlay:",
                                                                id="metric-toggle-label",
                                                                htmlFor="metric-toggle",
                                                                className="fw-bold mb-2 text-dark",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="metric-toggle",
                                                                options=[
                                                                    {
                                                                        "label": "Gap Analysis (Structural Need Index)",
                                                                        "value": "Need_Index",
                                                                    },
                                                                    {
                                                                        "label": "Launch Viability (Risk Score)",
                                                                        "value": "Viability_Score",
                                                                    },
                                                                    {
                                                                        "label": "Proactive Pipeline (Opportunity Score)",
                                                                        "value": "Opportunity_Score",
                                                                    },
                                                                    {
                                                                        "label": "Program Scale (Cohort Size Area)",
                                                                        "value": "Cohort_Size",
                                                                    },
                                                                    {
                                                                        "label": "Program Effectiveness (Evaluation Score)",
                                                                        "value": "Effectiveness_Score",
                                                                    },
                                                                ],
                                                                value=DEFAULT_METRIC,
                                                                clearable=False,
                                                                className="mb-3",
                                                            ),
                                                            html.Fieldset(
                                                                [
                                                                    html.Legend(
                                                                        "2. Project Status:",
                                                                        id="status-filter-legend",
                                                                        className="fw-bold mb-2 text-dark fs-6",
                                                                    ),
                                                                    dcc.Checklist(
                                                                        id="status-filter",
                                                                        options=[
                                                                            {"label": s, "value": s}
                                                                            for s in ALL_STATUSES
                                                                        ],
                                                                        value=ALL_STATUSES,
                                                                        labelClassName="d-flex align-items-center mb-1 ps-1 text-dark",
                                                                        inputClassName="me-2",
                                                                        className="mb-3",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 m-0",
                                                            ),
                                                            html.Label(
                                                                f"3. State ({len(ALL_STATES)} tracked):",
                                                                id="state-filter-label",
                                                                htmlFor="state-filter",
                                                                className="fw-bold mb-2 text-dark",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="state-filter",
                                                                options=[
                                                                    {"label": s, "value": s}
                                                                    for s in ALL_STATES
                                                                ],
                                                                value=[],
                                                                placeholder=f"All {len(ALL_STATES)} states",
                                                                multi=True,
                                                                className="mb-3",
                                                            ),
                                                            html.Fieldset(
                                                                [
                                                                    html.Legend(
                                                                        "4. Preemption Risk:",
                                                                        id="preemption-filter-legend",
                                                                        className="fw-bold mb-2 text-dark fs-6",
                                                                    ),
                                                                    dcc.Checklist(
                                                                        id="preemption-filter",
                                                                        options=[
                                                                            {
                                                                                "label": (
                                                                                    f"{tier} ({int((df['Preemption_Risk'] == tier).sum())})"
                                                                                ),
                                                                                "value": tier,
                                                                            }
                                                                            for tier in ALL_PREEMPTION_RISKS
                                                                        ],
                                                                        value=[],
                                                                        labelClassName="d-flex align-items-center mb-1 ps-1 text-dark small",
                                                                        inputClassName="me-2",
                                                                        className="mb-3",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 m-0",
                                                            ),
                                                            html.Fieldset(
                                                                [
                                                                    html.Legend(
                                                                        "5. Benefits Waiver Exposure:",
                                                                        id="waiver-filter-legend",
                                                                        className="fw-bold mb-2 text-dark fs-6",
                                                                    ),
                                                                    dcc.Checklist(
                                                                        id="waiver-filter",
                                                                        options=[
                                                                            {
                                                                                "label": (
                                                                                    f"{tier} ({int((df['Waiver_Exposure'] == tier).sum())})"
                                                                                ),
                                                                                "value": tier,
                                                                            }
                                                                            for tier in ALL_WAIVER_EXPOSURES
                                                                        ],
                                                                        value=[],
                                                                        labelClassName="d-flex align-items-center mb-1 ps-1 text-dark small",
                                                                        inputClassName="me-2",
                                                                        className="mb-3",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 m-0",
                                                            ),
                                                            html.Hr(className="my-2"),
                                                            html.Label(
                                                                "6. Target Demographic:",
                                                                id="demo-filter-label",
                                                                htmlFor="demo-filter",
                                                                className="fw-bold mb-2 text-dark",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="demo-filter",
                                                                options=[
                                                                    {"label": d, "value": d}
                                                                    for d in ALL_DEMOS
                                                                ],
                                                                value=[],
                                                                placeholder="All demographics",
                                                                multi=True,
                                                                className="mb-3",
                                                            ),
                                                            html.Label(
                                                                "7. Funding Mechanism:",
                                                                id="funding-filter-label",
                                                                htmlFor="funding-filter",
                                                                className="fw-bold mb-2 text-dark",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="funding-filter",
                                                                options=[
                                                                    {"label": f, "value": f}
                                                                    for f in ALL_FUNDING
                                                                ],
                                                                value=[],
                                                                placeholder="All funding mechanisms",
                                                                multi=True,
                                                                className="mb-3",
                                                            ),
                                                            html.Hr(className="my-2"),
                                                            html.Div(
                                                                [
                                                                    html.Label(
                                                                        "8. Monthly Payment ($350 - $1,000):",
                                                                        id="monthly-payment-filter-label",
                                                                        className="fw-bold mb-1 text-dark small d-block",
                                                                    ),
                                                                    html.Div(
                                                                        "$350 \u2013 $1,000",
                                                                        id="monthly-payment-range-label",
                                                                        className="small fw-semibold text-primary mb-2",
                                                                    ),
                                                                    dcc.RangeSlider(
                                                                        id="monthly-payment-filter",
                                                                        min=PAYMENT_RANGE_MIN,
                                                                        max=PAYMENT_RANGE_MAX,
                                                                        step=25,
                                                                        value=DEFAULT_PAYMENT_RANGE,
                                                                        allowCross=False,
                                                                        marks={
                                                                            350: "$350",
                                                                            675: "$675",
                                                                            1000: "$1,000",
                                                                        },
                                                                        tooltip={
                                                                            "placement": "bottom",
                                                                            "always_visible": False,
                                                                        },
                                                                    ),
                                                                    dbc.Checkbox(
                                                                        id="include-unspecified-amounts",
                                                                        label="Include unspecified amounts",
                                                                        value=True,
                                                                        className="small text-dark mt-2 mb-0",
                                                                    ),
                                                                ],
                                                                className="mb-3",
                                                            ),
                                                            html.Div(
                                                                [
                                                                    html.Label(
                                                                        "9. Cohort Size (25 - 5,000):",
                                                                        id="cohort-size-filter-label",
                                                                        className="fw-bold mb-1 text-dark small d-block",
                                                                    ),
                                                                    html.Div(
                                                                        "25 \u2013 5,000",
                                                                        id="cohort-size-range-label",
                                                                        className="small fw-semibold text-primary mb-2",
                                                                    ),
                                                                    dcc.RangeSlider(
                                                                        id="cohort-size-filter",
                                                                        min=COHORT_RANGE_MIN,
                                                                        max=COHORT_RANGE_MAX,
                                                                        step=25,
                                                                        value=DEFAULT_COHORT_RANGE,
                                                                        allowCross=False,
                                                                        marks={
                                                                            25: "25",
                                                                            2500: "2.5k",
                                                                            5000: "5,000",
                                                                        },
                                                                        tooltip={
                                                                            "placement": "bottom",
                                                                            "always_visible": False,
                                                                        },
                                                                    ),
                                                                ],
                                                                className="mb-3",
                                                            ),
                                                            html.Div(
                                                                [
                                                                    html.Label(
                                                                        "10. Launch Year (2018 - 2027):",
                                                                        id="launch-year-filter-label",
                                                                        className="fw-bold mb-1 text-dark small d-block",
                                                                    ),
                                                                    html.Div(
                                                                        "2018 \u2013 2027",
                                                                        id="launch-year-range-label",
                                                                        className="small fw-semibold text-primary mb-2",
                                                                    ),
                                                                    dcc.RangeSlider(
                                                                        id="launch-year-filter",
                                                                        min=LAUNCH_YEAR_MIN,
                                                                        max=LAUNCH_YEAR_MAX,
                                                                        step=1,
                                                                        value=DEFAULT_LAUNCH_YEAR_RANGE,
                                                                        allowCross=False,
                                                                        marks={
                                                                            2018: "2018",
                                                                            2022: "2022",
                                                                            2027: "2027",
                                                                        },
                                                                        tooltip={
                                                                            "placement": "bottom",
                                                                            "always_visible": False,
                                                                        },
                                                                    ),
                                                                ],
                                                                className="mb-3",
                                                            ),
                                                            html.Hr(className="my-2"),
                                                            html.Fieldset(
                                                                [
                                                                    html.Legend(
                                                                        "11. Evaluation & Outcomes:",
                                                                        id="evaluation-outcomes-legend",
                                                                        className="fw-bold mb-2 text-dark small float-none w-auto px-0",
                                                                    ),
                                                                    dbc.Checkbox(
                                                                        id="evaluated-only-filter",
                                                                        label="Evaluated pilots only",
                                                                        value=False,
                                                                        className="small text-dark mb-2",
                                                                    ),
                                                                    html.Label(
                                                                        "Outcome Themes:",
                                                                        id="outcome-themes-filter-label",
                                                                        htmlFor="outcome-themes-filter",
                                                                        className="fw-bold mb-1 text-dark small d-block",
                                                                    ),
                                                                    dcc.Dropdown(
                                                                        id="outcome-themes-filter",
                                                                        options=[
                                                                            {
                                                                                "label": t,
                                                                                "value": t,
                                                                            }
                                                                            for t in OUTCOME_THEMES
                                                                        ],
                                                                        value=[],
                                                                        placeholder="All outcome themes",
                                                                        multi=True,
                                                                        className="mb-3",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 m-0",
                                                            ),
                                                            dbc.Button(
                                                                "Reset All Filters",
                                                                id="reset-chart-btn",
                                                                color="outline-primary",
                                                                size="sm",
                                                                className="w-100 mb-3",
                                                            ),
                                                            html.Hr(className="my-2"),
                                                            html.Button(
                                                                [
                                                                    decorative_icon(
                                                                        "bi bi-book me-2"
                                                                    ),
                                                                    "Policy Terms & Acronym Glossary",
                                                                ],
                                                                id="policy-glossary-toggle",
                                                                type="button",
                                                                className="btn btn-link btn-sm w-100 text-start px-0 fw-semibold text-decoration-none",
                                                                **{
                                                                    "aria-expanded": "false",
                                                                    "aria-controls": "policy-glossary-collapse",
                                                                },
                                                            ),
                                                            dbc.Collapse(
                                                                dbc.Card(
                                                                    dbc.CardBody(
                                                                        build_glossary_list(),
                                                                        className="p-2",
                                                                    ),
                                                                    className="border bg-white mt-2",
                                                                ),
                                                                id="policy-glossary-collapse",
                                                                is_open=False,
                                                            ),
                                                        ],
                                                        className="bg-light",
                                                    ),
                                                ],
                                                className="shadow-sm border-0 rounded h-100 mt-4",
                                            ),
                                            **{"aria-label": "Evaluation Filters"},
                                        ),
                                    ],
                                    md=3,
                                ),
                                # Right Multi-Chart Layout
                                dbc.Col(
                                    [
                                        # Active Filter Indicator Above Charts
                                        html.Div(
                                            [
                                                dbc.Badge(
                                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                                    id="tab1-active-filter-badge",
                                                    color="secondary",
                                                    className="py-2 px-3 text-wrap fw-normal",
                                                ),
                                            ],
                                            className="d-flex align-items-center justify-content-between mt-4 mb-3",
                                        ),
                                        # Primary Visualization Card (Geographic Map / Pilot Timelines)
                                        dbc.Card(
                                            [
                                                dbc.CardHeader(
                                                    html.Div(
                                                        [
                                                            html.Div(
                                                                dbc.RadioItems(
                                                                    id="primary-view-toggle",
                                                                    options=[
                                                                        {
                                                                            "label": "Geographic Map",
                                                                            "value": "map",
                                                                        },
                                                                        {
                                                                            "label": "Pilot Timelines",
                                                                            "value": "timeline",
                                                                        },
                                                                        {
                                                                            "label": "Outcomes Synthesis",
                                                                            "value": "outcomes",
                                                                        },
                                                                        {
                                                                            "label": "Benefits Cliff Simulator",
                                                                            "value": "cliff",
                                                                        },
                                                                    ],
                                                                    value="map",
                                                                    className="btn-group",
                                                                    inputClassName="btn-check",
                                                                    labelClassName="btn btn-sm btn-outline-primary",
                                                                    labelCheckedClassName="active",
                                                                ),
                                                                role="group",
                                                                **{
                                                                    "aria-label": "Primary visualization view"
                                                                },
                                                            ),
                                                            html.Span(
                                                                "Click any pilot marker, timeline bar, or outcome row to inspect full provenance & evaluation details.",
                                                                className="small text-muted",
                                                            ),
                                                        ],
                                                        className="d-flex flex-wrap justify-content-between align-items-center gap-2",
                                                    ),
                                                    className="bg-white border-bottom py-2 px-3",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        html.Div(
                                                            id="map-view-container",
                                                            style={"display": "block"},
                                                            children=[
                                                                accessible_graph_region(
                                                                    dcc.Loading(
                                                                        id="loading-gbi-map",
                                                                        type="circle",
                                                                        color="#0f6b58",
                                                                        children=dcc.Graph(
                                                                            id="gbi-map",
                                                                            style={
                                                                                "height": "48vh",
                                                                                "minHeight": "360px",
                                                                            },
                                                                        ),
                                                                    ),
                                                                    region_label="Geographic Program Distribution Map",
                                                                    summary_id="map-summary",
                                                                    table_id="map-table",
                                                                )
                                                            ],
                                                        ),
                                                        html.Div(
                                                            id="timeline-view-container",
                                                            style={"display": "none"},
                                                            children=[
                                                                html.Div(
                                                                    [
                                                                        dbc.Checklist(
                                                                            id="timeline-economic-overlay-toggle",
                                                                            options=[
                                                                                {
                                                                                    "label": "Show Economic Context Overlay (U.S. Unemployment & CPI-U Inflation)",
                                                                                    "value": "show",
                                                                                }
                                                                            ],
                                                                            value=[],
                                                                            switch=True,
                                                                            className="small fw-semibold text-dark mb-0",
                                                                        ),
                                                                        html.Span(
                                                                            "BLS LNS14000000 & CUSR0000SA0 (2018\u20132026) with COVID-19 & ARPA milestones",
                                                                            className="small text-muted",
                                                                        ),
                                                                    ],
                                                                    className="d-flex flex-wrap justify-content-between align-items-center gap-2 px-2 py-2 mb-2 bg-light border rounded",
                                                                ),
                                                                accessible_graph_region(
                                                                    dcc.Loading(
                                                                        id="loading-pilot-timeline",
                                                                        type="circle",
                                                                        color="#0f6b58",
                                                                        children=dcc.Graph(
                                                                            id="pilot-timeline-chart",
                                                                            style={
                                                                                "minHeight": "420px",
                                                                            },
                                                                        ),
                                                                    ),
                                                                    region_label="Pilot Timelines Chart",
                                                                    summary_id="timeline-summary",
                                                                    table_id="timeline-table",
                                                                ),
                                                            ],
                                                        ),
                                                        html.Div(
                                                            id="outcomes-view-container",
                                                            style={"display": "none"},
                                                            children=[
                                                                html.Div(
                                                                    id="outcomes-empty-state",
                                                                    className="mb-2",
                                                                ),
                                                                html.Div(
                                                                    id="outcomes-content-wrapper",
                                                                    style={"display": "block"},
                                                                    children=[
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    accessible_graph_region(
                                                                                        dcc.Loading(
                                                                                            id="loading-outcomes-theme-chart",
                                                                                            type="circle",
                                                                                            color="#0f6b58",
                                                                                            children=dcc.Graph(
                                                                                                id="outcomes-theme-chart",
                                                                                                style={
                                                                                                    "minHeight": "340px",
                                                                                                },
                                                                                            ),
                                                                                        ),
                                                                                        region_label="Evaluated Pilot Outcome Themes Chart",
                                                                                        summary_id="outcomes-theme-summary",
                                                                                        table_id="outcomes-theme-table",
                                                                                    ),
                                                                                    lg=6,
                                                                                    className="mb-3 mb-lg-0",
                                                                                ),
                                                                                dbc.Col(
                                                                                    accessible_graph_region(
                                                                                        dcc.Loading(
                                                                                            id="loading-outcomes-score-chart",
                                                                                            type="circle",
                                                                                            color="#0f6b58",
                                                                                            children=dcc.Graph(
                                                                                                id="outcomes-score-chart",
                                                                                                style={
                                                                                                    "minHeight": "340px",
                                                                                                },
                                                                                            ),
                                                                                        ),
                                                                                        region_label="Evaluated Pilot Effectiveness Scores Chart",
                                                                                        summary_id="outcomes-score-summary",
                                                                                        table_id="outcomes-score-table",
                                                                                    ),
                                                                                    lg=6,
                                                                                ),
                                                                            ],
                                                                            className="g-3",
                                                                        ),
                                                                        html.Div(
                                                                            id="outcomes-synthesis-table-container",
                                                                        ),
                                                                    ],
                                                                ),
                                                            ],
                                                        ),
                                                        html.Div(
                                                            id="cliff-view-container",
                                                            style={"display": "none"},
                                                            children=[
                                                                html.P(
                                                                    "Model household net income and public benefit phase-outs under waived versus counted cash stipends.",
                                                                    className="small text-muted mb-3",
                                                                ),
                                                                html.Div(
                                                                    [
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Pilot Preset",
                                                                                            id="cliff-pilot-preset-label",
                                                                                            htmlFor="cliff-pilot-preset",
                                                                                            className="small fw-semibold text-dark mb-1 d-block",
                                                                                        ),
                                                                                        dcc.Dropdown(
                                                                                            id="cliff-pilot-preset",
                                                                                            options=CLIFF_PILOT_PRESET_OPTIONS,
                                                                                            value=CLIFF_DEFAULT_PILOT,
                                                                                            clearable=False,
                                                                                            className="small",
                                                                                        ),
                                                                                    ],
                                                                                    md=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Jurisdiction / State",
                                                                                            id="cliff-state-select-label",
                                                                                            htmlFor="cliff-state-select",
                                                                                            className="small fw-semibold text-dark mb-1 d-block",
                                                                                        ),
                                                                                        dcc.Dropdown(
                                                                                            id="cliff-state-select",
                                                                                            options=CLIFF_STATE_OPTIONS,
                                                                                            value=CLIFF_DEFAULT_STATE,
                                                                                            clearable=False,
                                                                                            className="small",
                                                                                        ),
                                                                                    ],
                                                                                    md=4,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Household Size",
                                                                                            id="cliff-household-size-label",
                                                                                            htmlFor="cliff-household-size",
                                                                                            className="small fw-semibold text-dark mb-1 d-block",
                                                                                        ),
                                                                                        dcc.Dropdown(
                                                                                            id="cliff-household-size",
                                                                                            options=CLIFF_HOUSEHOLD_SIZE_OPTIONS,
                                                                                            value=CLIFF_DEFAULT_HOUSEHOLD_SIZE,
                                                                                            clearable=False,
                                                                                            className="small",
                                                                                        ),
                                                                                    ],
                                                                                    md=4,
                                                                                ),
                                                                            ],
                                                                            className="g-3 mb-3",
                                                                        ),
                                                                        dbc.Row(
                                                                            [
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Div(
                                                                                            [
                                                                                                html.Label(
                                                                                                    "Monthly Earned Income",
                                                                                                    id="cliff-earned-income-label",
                                                                                                    htmlFor="cliff-earned-income-slider",
                                                                                                    className="small fw-semibold text-dark mb-0",
                                                                                                ),
                                                                                                dbc.Badge(
                                                                                                    f"${CLIFF_DEFAULT_EARNED_INCOME:,}/mo",
                                                                                                    id="cliff-earned-income-value",
                                                                                                    color="success",
                                                                                                    className="ms-2",
                                                                                                ),
                                                                                            ],
                                                                                            className="d-flex justify-content-between align-items-center mb-1",
                                                                                        ),
                                                                                        dcc.Slider(
                                                                                            id="cliff-earned-income-slider",
                                                                                            min=CLIFF_MIN_EARNED_INCOME,
                                                                                            max=CLIFF_MAX_EARNED_INCOME,
                                                                                            step=CLIFF_EARNED_INCOME_STEP,
                                                                                            value=CLIFF_DEFAULT_EARNED_INCOME,
                                                                                            marks={
                                                                                                0: "$0",
                                                                                                2000: "$2k",
                                                                                                4000: "$4k",
                                                                                                6000: "$6k",
                                                                                            },
                                                                                            tooltip={
                                                                                                "placement": "bottom",
                                                                                                "always_visible": False,
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    md=5,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Label(
                                                                                            "Monthly Cash Stipend ($0-$1,500)",
                                                                                            id="cliff-stipend-label",
                                                                                            htmlFor="cliff-stipend-input",
                                                                                            className="small fw-semibold text-dark mb-1 d-block",
                                                                                        ),
                                                                                        dbc.InputGroup(
                                                                                            [
                                                                                                dbc.InputGroupText(
                                                                                                    "$"
                                                                                                ),
                                                                                                dbc.Input(
                                                                                                    id="cliff-stipend-input",
                                                                                                    type="number",
                                                                                                    min=CLIFF_MIN_STIPEND,
                                                                                                    max=CLIFF_MAX_STIPEND,
                                                                                                    step=25,
                                                                                                    value=CLIFF_DEFAULT_STIPEND,
                                                                                                    size="sm",
                                                                                                ),
                                                                                                dbc.InputGroupText(
                                                                                                    "/mo"
                                                                                                ),
                                                                                            ],
                                                                                            size="sm",
                                                                                        ),
                                                                                    ],
                                                                                    md=3,
                                                                                ),
                                                                                dbc.Col(
                                                                                    [
                                                                                        html.Span(
                                                                                            "Stipend Treatment Rule",
                                                                                            id="cliff-rule-mode-label",
                                                                                            className="small fw-semibold text-dark mb-1 d-block",
                                                                                        ),
                                                                                        html.Div(
                                                                                            dbc.RadioItems(
                                                                                                id="cliff-rule-mode",
                                                                                                options=[
                                                                                                    {
                                                                                                        "label": "Compare: Waived vs. Counted",
                                                                                                        "value": "compare",
                                                                                                    },
                                                                                                    {
                                                                                                        "label": "Stipend Waived",
                                                                                                        "value": "waived",
                                                                                                    },
                                                                                                    {
                                                                                                        "label": "Stipend Counted",
                                                                                                        "value": "counted",
                                                                                                    },
                                                                                                ],
                                                                                                value=CLIFF_DEFAULT_RULE_MODE,
                                                                                                className="btn-group w-100",
                                                                                                inputClassName="btn-check",
                                                                                                labelClassName="btn btn-sm btn-outline-success",
                                                                                                labelCheckedClassName="active",
                                                                                            ),
                                                                                            role="group",
                                                                                            **{
                                                                                                "aria-labelledby": "cliff-rule-mode-label"
                                                                                            },
                                                                                        ),
                                                                                    ],
                                                                                    md=4,
                                                                                ),
                                                                            ],
                                                                            className="g-3 align-items-end",
                                                                        ),
                                                                    ],
                                                                    className="bg-light border rounded p-3 mb-3",
                                                                ),
                                                                html.Div(
                                                                    id="cliff-default-stipend-note",
                                                                    className="mb-2",
                                                                ),
                                                                accessible_graph_region(
                                                                    dcc.Loading(
                                                                        id="loading-cliff-chart",
                                                                        type="circle",
                                                                        color="#0f6b58",
                                                                        children=dcc.Graph(
                                                                            id="cliff-simulator-chart",
                                                                            style={
                                                                                "minHeight": "400px",
                                                                            },
                                                                        ),
                                                                    ),
                                                                    region_label="Household Benefits Cliff Simulator Chart",
                                                                    summary_id="cliff-summary",
                                                                    table_id="cliff-table",
                                                                ),
                                                                html.Div(
                                                                    id="cliff-breakdown-table",
                                                                    className="mt-3",
                                                                ),
                                                                html.Div(
                                                                    [
                                                                        decorative_icon(
                                                                            "bi bi-info-circle me-2 text-primary"
                                                                        ),
                                                                        html.Strong(
                                                                            "Methodology & Policy Estimate Disclaimer: "
                                                                        ),
                                                                        html.Span(
                                                                            "Estimates are computed offline from packaged 2026 HHS Federal Poverty Guidelines, USDA FNS SNAP deductions and BBCE state gross-income rules, CMS Medicaid/CHIP MAGI thresholds, HHS ACF TANF grant formulas, and IRS EITC phase-out schedules. Results are policy estimates for pilot design and waiver planning, not individualized legal advice or official benefit eligibility determinations."
                                                                        ),
                                                                    ],
                                                                    id="cliff-methodology-disclaimer",
                                                                    className="small text-dark bg-light border rounded p-2 mt-3",
                                                                ),
                                                            ],
                                                        ),
                                                    ],
                                                    className="p-2",
                                                ),
                                            ],
                                            className="shadow-sm border-0 rounded overflow-hidden mb-4",
                                        ),
                                        # Comparative Analytics
                                        dbc.Row(
                                            [
                                                dbc.Col(
                                                    [
                                                        dbc.Card(
                                                            [
                                                                dbc.CardBody(
                                                                    [
                                                                        accessible_graph_region(
                                                                            dcc.Loading(
                                                                                id="loading-funding-donut",
                                                                                type="circle",
                                                                                color="#0f6b58",
                                                                                children=dcc.Graph(
                                                                                    id="funding-donut",
                                                                                    style={
                                                                                        "height": "32vh",
                                                                                        "minHeight": "300px",
                                                                                    },
                                                                                ),
                                                                            ),
                                                                            region_label="Funding Mechanism Distribution Chart",
                                                                            summary_id="donut-summary",
                                                                            table_id="donut-table",
                                                                        )
                                                                    ],
                                                                    className="p-2",
                                                                )
                                                            ],
                                                            className="shadow-sm border-0 rounded",
                                                        )
                                                    ],
                                                    md=4,
                                                ),
                                                dbc.Col(
                                                    [
                                                        dbc.Card(
                                                            [
                                                                dbc.CardBody(
                                                                    [
                                                                        accessible_graph_region(
                                                                            dcc.Loading(
                                                                                id="loading-risk-matrix",
                                                                                type="circle",
                                                                                color="#0f6b58",
                                                                                children=dcc.Graph(
                                                                                    id="risk-matrix",
                                                                                    style={
                                                                                        "height": "36vh",
                                                                                        "minHeight": "320px",
                                                                                    },
                                                                                ),
                                                                            ),
                                                                            region_label="Strategic Evaluation Need vs. Pilot Viability Matrix",
                                                                            summary_id="matrix-summary",
                                                                            table_id="matrix-table",
                                                                        )
                                                                    ],
                                                                    className="p-2",
                                                                )
                                                            ],
                                                            className="shadow-sm border-0 rounded",
                                                        )
                                                    ],
                                                    md=8,
                                                ),
                                            ]
                                        ),
                                    ],
                                    md=9,
                                ),
                            ]
                        )
                    ],
                ),
                # ---------------------------------------------------------
                # TAB 2: VENDOR MARKET SHARE
                # ---------------------------------------------------------
                html.Div(
                    id="tab-market-panel",
                    role="tabpanel",
                    style={"display": "none"},
                    children=[
                        # Read-only Active Filter Banner inheriting Tab 1 filters
                        dbc.Alert(
                            html.Div(
                                [
                                    html.Div(
                                        id="tab2-active-filter-summary",
                                        children=build_tab2_filter_summary(
                                            ALL_STATUSES, [], [], None, TOTAL_PROGRAMS
                                        )[0],
                                        className="d-flex flex-wrap align-items-center",
                                    ),
                                    dbc.Button(
                                        "Reset All Filters",
                                        id="tab2-reset-filters-btn",
                                        color="outline-primary",
                                        size="sm",
                                        className="ms-md-3 mt-2 mt-md-0 flex-shrink-0",
                                    ),
                                ],
                                className="d-flex flex-column flex-md-row justify-content-between align-items-md-center",
                            ),
                            id="tab2-active-filter-banner",
                            color="light",
                            className="border shadow-sm mt-4 mb-0 py-2 px-3",
                        ),
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Card(
                                            [
                                                dbc.CardHeader(
                                                    html.Div(
                                                        [
                                                            semantic_heading(
                                                                [
                                                                    decorative_icon(
                                                                        "bi bi-cpu me-2"
                                                                    ),
                                                                    "Verified Intake Market Share",
                                                                ],
                                                                id="vendor-chart-header",
                                                                level=2,
                                                                visual_level=6,
                                                                class_name="fw-bold text-white mb-0",
                                                            ),
                                                            html.Fieldset(
                                                                [
                                                                    html.Legend(
                                                                        "Partner layer",
                                                                        id="partner-layer-legend",
                                                                        className="visually-hidden",
                                                                    ),
                                                                    dbc.RadioItems(
                                                                        id="partner-layer-selector",
                                                                        options=[
                                                                            {
                                                                                "label": "Intake Software",
                                                                                "value": "Intake_Partner",
                                                                            },
                                                                            {
                                                                                "label": "Disbursement Fintech",
                                                                                "value": "Disbursement_Partner",
                                                                            },
                                                                        ],
                                                                        value="Intake_Partner",
                                                                        inline=True,
                                                                        className="small text-white mb-0",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 m-0",
                                                            ),
                                                        ],
                                                        className="d-flex flex-wrap justify-content-between align-items-center gap-2",
                                                    ),
                                                    className="bg-dark text-white",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        html.P(
                                                            "Analyzing verified technology platforms managing municipal guaranteed income pilot intake.",
                                                            id="vendor-chart-subtitle",
                                                            className="text-muted small mb-2",
                                                        ),
                                                        accessible_graph_region(
                                                            dcc.Loading(
                                                                id="loading-vendor-bar-chart",
                                                                type="circle",
                                                                color="#0f6b58",
                                                                children=dcc.Graph(
                                                                    id="vendor-bar-chart",
                                                                    style={
                                                                        "height": "44vh",
                                                                        "minHeight": "360px",
                                                                    },
                                                                ),
                                                            ),
                                                            region_label="Verified Intake Provider Market Share Chart",
                                                            summary_id="vendor-summary",
                                                            table_id="vendor-table",
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="shadow-sm border-0 rounded mt-3 mb-4",
                                        ),
                                    ],
                                    md=8,
                                ),
                                dbc.Col(
                                    [
                                        dbc.Card(
                                            [
                                                dbc.CardHeader(
                                                    semantic_heading(
                                                        [
                                                            decorative_icon(
                                                                "bi bi-journal-text me-2"
                                                            ),
                                                            "Procurement Strategy: Why Methodologies Are Chosen",
                                                        ],
                                                        level=2,
                                                        visual_level=6,
                                                        class_name="fw-bold text-white mb-0",
                                                    ),
                                                    className="bg-secondary text-white",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        semantic_heading(
                                                            [
                                                                "Public Treasury Funds — American Rescue Plan Act (",
                                                                _acronym_badge(
                                                                    "ARPA",
                                                                    "acronym-arpa-card",
                                                                    "American Rescue Plan Act: 2021 federal fiscal recovery funding commonly used to seed municipal guaranteed income pilots.",
                                                                ),
                                                                ")",
                                                            ],
                                                            level=3,
                                                            visual_level=6,
                                                            class_name="fw-bold text-primary",
                                                        ),
                                                        html.Ul(
                                                            [
                                                                html.Li(
                                                                    [
                                                                        html.B("Why it wins: "),
                                                                        "Enterprise Compliance Software-as-a-Service (SaaS) provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks.",
                                                                    ],
                                                                    className="small",
                                                                ),
                                                                html.Li(
                                                                    [
                                                                        html.B("The tradeoff: "),
                                                                        "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier.",
                                                                    ],
                                                                    className="small text-danger",
                                                                ),
                                                            ],
                                                            className="text-muted mb-2",
                                                        ),
                                                        html.Hr(),
                                                        semantic_heading(
                                                            "Private Philanthropic Capital",
                                                            level=3,
                                                            visual_level=6,
                                                            class_name="fw-bold text-success",
                                                        ),
                                                        html.Ul(
                                                            [
                                                                html.Li(
                                                                    [
                                                                        html.B("Why it wins: "),
                                                                        "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy.",
                                                                    ],
                                                                    className="small",
                                                                ),
                                                                html.Li(
                                                                    [
                                                                        html.B("The tradeoff: "),
                                                                        "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding.",
                                                                    ],
                                                                    className="small text-danger",
                                                                ),
                                                            ],
                                                            className="text-muted mb-2",
                                                        ),
                                                        html.Hr(),
                                                        semantic_heading(
                                                            "The Fintech Disbursement Layer",
                                                            level=3,
                                                            visual_level=6,
                                                            class_name="fw-bold text-info",
                                                        ),
                                                        html.Ul(
                                                            [
                                                                html.Li(
                                                                    [
                                                                        html.B("Why it wins: "),
                                                                        "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity.",
                                                                    ],
                                                                    className="small",
                                                                ),
                                                                html.Li(
                                                                    [
                                                                        html.B("The tradeoff: "),
                                                                        "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges.",
                                                                    ],
                                                                    className="small text-danger",
                                                                ),
                                                            ],
                                                            className="text-muted mb-0",
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="shadow-sm border-0 rounded mt-3 mb-4",
                                        )
                                    ],
                                    md=4,
                                ),
                            ]
                        ),
                    ],
                ),
                # ---------------------------------------------------------
                # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
                # ---------------------------------------------------------
                html.Div(
                    id="tab-2-panel",
                    role="tabpanel",
                    style={"display": "none"},
                    children=[
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Card(
                                            [
                                                dbc.CardBody(
                                                    [
                                                        semantic_heading(
                                                            [
                                                                html.B(
                                                                    "Complete Verified National Guaranteed Basic Income ("
                                                                ),
                                                                _acronym_badge(
                                                                    "GBI",
                                                                    "acronym-gbi-tab3",
                                                                    "Guaranteed Basic Income: recurring, unconditional cash payments targeted to specific low-income or vulnerable populations.",
                                                                ),
                                                                html.B(
                                                                    ") & Universal Basic Income ("
                                                                ),
                                                                _acronym_badge(
                                                                    "UBI",
                                                                    "acronym-ubi-tab3",
                                                                    "Universal Basic Income: recurring, unconditional cash payments provided to all residents regardless of income.",
                                                                ),
                                                                html.B(") Pilot Database"),
                                                            ],
                                                            level=2,
                                                            visual_level=5,
                                                            id="directory-table-heading",
                                                        ),
                                                        html.P(
                                                            "Search, sort, and export comprehensive program parameters, timelines, and administrators. Click or select any row to inspect full program intelligence.",
                                                            className="text-muted small",
                                                        ),
                                                        html.Div(
                                                            [
                                                                dbc.Badge(
                                                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                                                    id="directory-filter-badge",
                                                                    color="secondary",
                                                                    className="me-2 py-2 px-2 fw-normal",
                                                                ),
                                                                dbc.Button(
                                                                    "Reset Directory Filters",
                                                                    id="directory-reset-btn",
                                                                    color="outline-primary",
                                                                    size="sm",
                                                                    className="me-2",
                                                                ),
                                                                dbc.Button(
                                                                    "Open Selected Row Details",
                                                                    id="open-table-details-btn",
                                                                    color="outline-secondary",
                                                                    size="sm",
                                                                ),
                                                                dbc.Button(
                                                                    [
                                                                        decorative_icon(
                                                                            "bi bi-download me-1"
                                                                        ),
                                                                        "Download Full Cited CSV (29 columns)",
                                                                    ],
                                                                    id="download-full-csv-btn",
                                                                    color="primary",
                                                                    size="sm",
                                                                    className="ms-md-auto",
                                                                ),
                                                            ],
                                                            className="d-flex flex-wrap align-items-center gap-2 mb-3",
                                                        ),
                                                        dash_table.DataTable(
                                                            id="datatable-interactivity",
                                                            columns=[
                                                                {
                                                                    "name": "Jurisdiction",
                                                                    "id": "Jurisdiction",
                                                                },
                                                                {"name": "State", "id": "State"},
                                                                {"name": "Status", "id": "Status"},
                                                                {
                                                                    "name": "Preemption Risk",
                                                                    "id": "Preemption_Risk",
                                                                },
                                                                {
                                                                    "name": "Waiver Exposure",
                                                                    "id": "Waiver_Exposure",
                                                                },
                                                                {
                                                                    "name": "Timeline",
                                                                    "id": "Timeline",
                                                                },
                                                                {
                                                                    "name": "Intake Partner",
                                                                    "id": "Intake_Partner",
                                                                },
                                                                {
                                                                    "name": "Disbursement Partner",
                                                                    "id": "Disbursement_Partner",
                                                                },
                                                                {
                                                                    "name": "Funding",
                                                                    "id": "Funding_Category",
                                                                },
                                                                {
                                                                    "name": "Demographic",
                                                                    "id": "Demographic",
                                                                },
                                                                {
                                                                    "name": "Cohort Size",
                                                                    "id": "Cohort_Size",
                                                                    "type": "numeric",
                                                                },
                                                                {
                                                                    "name": "Monthly Disbursement",
                                                                    "id": "Disbursement_Monthly",
                                                                },
                                                                {
                                                                    "name": "Opportunity Score",
                                                                    "id": "Opportunity_Score",
                                                                    "type": "numeric",
                                                                },
                                                                {
                                                                    "name": "Effectiveness Score",
                                                                    "id": "Effectiveness_Score",
                                                                    "type": "numeric",
                                                                },
                                                            ],
                                                            data=build_table_records(df),
                                                            row_selectable="single",
                                                            selected_rows=[],
                                                            filter_action="native",
                                                            sort_action="native",
                                                            sort_mode="multi",
                                                            page_action="native",
                                                            page_current=0,
                                                            page_size=15,
                                                            export_format="csv",
                                                            export_headers="display",
                                                            style_table={"overflowX": "auto"},
                                                            style_cell={
                                                                "fontFamily": "system-ui",
                                                                "textAlign": "left",
                                                                "padding": "10px",
                                                            },
                                                            style_data={"cursor": "pointer"},
                                                            style_header={
                                                                "backgroundColor": "#f8f9fa",
                                                                "fontWeight": "bold",
                                                                "color": "#2c3e50",
                                                            },
                                                            style_data_conditional=[
                                                                {
                                                                    "if": {"row_index": "odd"},
                                                                    "backgroundColor": "#f9f9f9",
                                                                }
                                                            ],
                                                        ),
                                                    ]
                                                )
                                            ],
                                            className="shadow-sm border-0 rounded mt-4 mb-5",
                                        )
                                    ]
                                )
                            ]
                        )
                    ],
                ),
            ],
        ),
        # Offcanvas Side Panel
        dbc.Offcanvas(
            id="offcanvas-details",
            title="Program Intelligence Details",
            is_open=False,
            placement="end",
            style={"width": "min(480px, 100vw)", "maxWidth": "100vw"},
            children=[
                html.Div(
                    [
                        html.Div(
                            [
                                html.Div(
                                    [
                                        dbc.Button(
                                            [
                                                decorative_icon("bi bi-pin-angle me-1"),
                                                "Pin for Comparison",
                                            ],
                                            id="offcanvas-pin-btn",
                                            color="outline-primary",
                                            size="sm",
                                            disabled=True,
                                        ),
                                        dbc.Button(
                                            [
                                                decorative_icon("bi bi-layout-split me-1"),
                                                "Compare (0)",
                                            ],
                                            id="offcanvas-compare-btn",
                                            color="primary",
                                            size="sm",
                                            disabled=True,
                                        ),
                                        dbc.Button(
                                            [
                                                decorative_icon("bi bi-link-45deg me-1"),
                                                "Copy Pilot Link",
                                            ],
                                            id="copy-pilot-link-btn",
                                            color="outline-success",
                                            size="sm",
                                            disabled=True,
                                            title="Copy shareable link to this pilot and current filters",
                                        ),
                                    ],
                                    className="d-flex flex-wrap align-items-center gap-2",
                                ),
                                dbc.Badge(
                                    "0 / 4 pinned",
                                    id="offcanvas-pin-count-badge",
                                    color="secondary",
                                    className="ms-2",
                                ),
                            ],
                            className="d-flex flex-wrap align-items-center justify-content-between gap-2",
                        ),
                        html.Div(id="copy-pilot-link-feedback", className="mt-2"),
                        html.Div(id="offcanvas-pin-feedback", className="mt-2"),
                    ],
                    id="offcanvas-pin-controls",
                    className="mb-3 pb-2 border-bottom",
                ),
                html.Div(id="offcanvas-content"),
                html.Section(
                    id="pilot-budget-estimator",
                    className="card shadow-sm border mt-3",
                    **{"aria-label": "Pilot Budget Estimator"},
                    children=[
                        html.Div(
                            className="card-body p-3",
                            children=[
                                html.Div(
                                    [
                                        semantic_heading(
                                            [
                                                decorative_icon(
                                                    "bi bi-calculator me-2 text-success"
                                                ),
                                                "Pilot Budget Estimator",
                                            ],
                                            level=3,
                                            visual_level=6,
                                            class_name="fw-bold text-primary mb-0",
                                        ),
                                        html.Span(
                                            "Interactive Model",
                                            className="small text-muted",
                                        ),
                                    ],
                                    className="d-flex justify-content-between align-items-center mb-2",
                                ),
                                dbc.Row(
                                    [
                                        dbc.Col(
                                            [
                                                html.Label(
                                                    "Cohort Size",
                                                    id="budget-est-cohort-label",
                                                    htmlFor="budget-est-cohort",
                                                    className="form-label small fw-semibold text-dark mb-1",
                                                ),
                                                dbc.Input(
                                                    id="budget-est-cohort",
                                                    type="number",
                                                    min=1,
                                                    step=1,
                                                    value=DEFAULT_ESTIMATOR_COHORT,
                                                    size="sm",
                                                ),
                                            ],
                                            width=6,
                                        ),
                                        dbc.Col(
                                            [
                                                html.Label(
                                                    "Monthly Payment ($)",
                                                    id="budget-est-payment-label",
                                                    htmlFor="budget-est-payment",
                                                    className="form-label small fw-semibold text-dark mb-1",
                                                ),
                                                dbc.Input(
                                                    id="budget-est-payment",
                                                    type="number",
                                                    min=1,
                                                    step=50,
                                                    value=DEFAULT_ESTIMATOR_PAYMENT,
                                                    size="sm",
                                                ),
                                            ],
                                            width=6,
                                        ),
                                        dbc.Col(
                                            [
                                                html.Label(
                                                    "Duration (months)",
                                                    id="budget-est-duration-label",
                                                    htmlFor="budget-est-duration",
                                                    className="form-label small fw-semibold text-dark mb-1",
                                                ),
                                                dbc.Input(
                                                    id="budget-est-duration",
                                                    type="number",
                                                    min=1,
                                                    step=1,
                                                    value=DEFAULT_ESTIMATOR_DURATION,
                                                    size="sm",
                                                ),
                                            ],
                                            width=6,
                                        ),
                                        dbc.Col(
                                            [
                                                html.Label(
                                                    "Admin Overhead (%)",
                                                    id="budget-est-overhead-label",
                                                    htmlFor="budget-est-overhead",
                                                    className="form-label small fw-semibold text-dark mb-1",
                                                ),
                                                dbc.Input(
                                                    id="budget-est-overhead",
                                                    type="number",
                                                    min=0,
                                                    max=100,
                                                    step=1,
                                                    value=DEFAULT_ESTIMATOR_OVERHEAD,
                                                    size="sm",
                                                ),
                                            ],
                                            width=6,
                                        ),
                                    ],
                                    className="g-2 mb-3",
                                ),
                                html.Div(
                                    id="budget-estimator-results",
                                    children=build_budget_estimator_results(
                                        calculate_budget_estimate(
                                            DEFAULT_ESTIMATOR_COHORT,
                                            DEFAULT_ESTIMATOR_PAYMENT,
                                            DEFAULT_ESTIMATOR_DURATION,
                                            DEFAULT_ESTIMATOR_OVERHEAD,
                                        )
                                    ),
                                    **{"aria-live": "polite", "aria-atomic": "true"},
                                ),
                                dbc.Button(
                                    [
                                        decorative_icon("bi bi-clipboard me-1"),
                                        "Copy Budget Summary",
                                    ],
                                    id="copy-budget-summary-btn",
                                    color="primary",
                                    size="sm",
                                    className="w-100 fw-semibold",
                                    title="Copy plain-text pilot budget summary to clipboard",
                                ),
                                html.Div(
                                    id="copy-budget-summary-feedback",
                                    className="mt-2",
                                ),
                            ],
                        )
                    ],
                ),
            ],
        ),
        # Side-by-Side Comparison Modal
        dbc.Modal(
            [
                dbc.ModalHeader(
                    dbc.ModalTitle(
                        [
                            decorative_icon("bi bi-layout-split me-2 text-primary"),
                            "Side-by-Side Pilot Comparison",
                        ],
                        id="comparison-modal-title",
                    )
                ),
                dbc.ModalBody(id="comparison-modal-body"),
                dbc.ModalFooter(
                    [
                        dbc.Button(
                            "Clear All Pins",
                            id="modal-clear-pins-btn",
                            color="outline-danger",
                            size="sm",
                            className="me-auto",
                        ),
                        html.Span(
                            id="copy-comparison-link-feedback",
                            className="d-inline-flex align-items-center",
                        ),
                        dbc.Button(
                            [
                                decorative_icon("bi bi-link-45deg me-1"),
                                "Copy Comparison Link",
                            ],
                            id="copy-comparison-link-btn",
                            color="outline-success",
                            size="sm",
                            title="Copy shareable link to this side-by-side pilot comparison",
                        ),
                        dbc.Button(
                            [
                                decorative_icon("bi bi-file-earmark-text me-1"),
                                "Export Cited Brief (MD)",
                            ],
                            id="export-comparison-md-btn",
                            color="outline-primary",
                            size="sm",
                            className="me-1",
                        ),
                        dbc.Button(
                            [
                                decorative_icon("bi bi-filetype-csv me-1"),
                                "Export Cited CSV",
                            ],
                            id="export-comparison-csv-btn",
                            color="outline-primary",
                            size="sm",
                            className="me-1",
                        ),
                        dbc.Button(
                            "Close",
                            id="close-compare-modal-btn",
                            color="secondary",
                            size="sm",
                        ),
                    ],
                    className="flex-wrap gap-2",
                ),
            ],
            id="comparison-modal",
            labelledby="comparison-modal-title",
            size="xl",
            scrollable=True,
            centered=True,
            is_open=False,
        ),
    ],
    fluid=True,
    style={"backgroundColor": "#f8f9fa", "minHeight": "100vh"},
)


# ---------------------------------------------------------
# 3. Callbacks & Interactivity
# ---------------------------------------------------------


@app.callback(
    [
        Output("tab-1-panel", "style"),
        Output("tab-market-panel", "style"),
        Output("tab-2-panel", "style"),
    ],
    [Input("tabs", "active_tab")],
)
def toggle_tab_panels(active_tab):
    return (
        {"display": "block"} if active_tab == "tab-1" else {"display": "none"},
        {"display": "block"} if active_tab == "tab-market" else {"display": "none"},
        {"display": "block"} if active_tab == "tab-2" else {"display": "none"},
    )


@app.callback(
    [
        Output("policy-glossary-collapse", "is_open"),
        Output("policy-glossary-toggle", "aria-expanded"),
    ],
    [Input("policy-glossary-toggle", "n_clicks")],
    [State("policy-glossary-collapse", "is_open")],
    prevent_initial_call=True,
)
def toggle_policy_glossary(n_clicks, is_open):
    if not n_clicks:
        return is_open, "true" if is_open else "false"
    next_open = not is_open
    return next_open, "true" if next_open else "false"


@app.callback(
    [
        Output("metric-toggle", "value"),
        Output("status-filter", "value"),
        Output("demo-filter", "value"),
        Output("funding-filter", "value"),
        Output("funding-donut", "clickData"),
    ],
    [
        Input("reset-chart-btn", "n_clicks"),
        Input("tab2-reset-filters-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks, tab2_reset_clicks=None, directory_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, [], [], None


@app.callback(
    [
        Output("datatable-interactivity", "filter_query"),
        Output("datatable-interactivity", "sort_by"),
        Output("datatable-interactivity", "selected_rows"),
    ],
    [
        Input("reset-chart-btn", "n_clicks"),
        Input("tab2-reset-filters-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def reset_directory_table_state(reset_clicks, tab2_reset_clicks=None, directory_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 3
    return "", [], []


@app.callback(
    [
        Output("monthly-payment-filter", "value"),
        Output("include-unspecified-amounts", "value"),
        Output("cohort-size-filter", "value"),
        Output("launch-year-filter", "value"),
    ],
    [
        Input("reset-chart-btn", "n_clicks"),
        Input("tab2-reset-filters-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def reset_range_filters(reset_clicks, tab2_reset_clicks=None, directory_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 4
    return (
        DEFAULT_PAYMENT_RANGE,
        True,
        DEFAULT_COHORT_RANGE,
        DEFAULT_LAUNCH_YEAR_RANGE,
    )


@app.callback(
    [
        Output("evaluated-only-filter", "value"),
        Output("outcome-themes-filter", "value"),
    ],
    [
        Input("reset-chart-btn", "n_clicks"),
        Input("tab2-reset-filters-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def reset_eval_filters(reset_clicks, tab2_reset_clicks=None, directory_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 2
    return False, []


@app.callback(
    [
        Output("state-filter", "value"),
        Output("preemption-filter", "value"),
        Output("waiver-filter", "value"),
    ],
    [
        Input("reset-chart-btn", "n_clicks"),
        Input("tab2-reset-filters-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def reset_policy_filters(reset_clicks, tab2_reset_clicks=None, directory_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 3
    return [], [], []


@app.callback(
    [
        Output("monthly-payment-range-label", "children"),
        Output("cohort-size-range-label", "children"),
        Output("launch-year-range-label", "children"),
    ],
    [
        Input("monthly-payment-filter", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
    ],
)
def update_range_filter_labels(payment_range, cohort_range, launch_year_range):
    pay_low, pay_high = normalize_numeric_range(payment_range, PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX)
    cohort_low, cohort_high = normalize_numeric_range(
        cohort_range, COHORT_RANGE_MIN, COHORT_RANGE_MAX
    )
    year_low, year_high = normalize_numeric_range(
        launch_year_range, LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX
    )
    return (
        f"${pay_low:,} \u2013 ${pay_high:,}",
        f"{cohort_low:,} \u2013 {cohort_high:,}",
        f"{year_low} \u2013 {year_high}",
    )


@app.callback(
    Output("funding-filter", "value", allow_duplicate=True),
    [Input("funding-donut", "clickData")],
    [State("funding-filter", "value")],
    prevent_initial_call=True,
)
def sync_funding_from_donut(donut_click, current_funding):
    clicked_category = extract_click_value(donut_click, field="label")
    if not clicked_category or clicked_category not in ALLOWED_FUNDING:
        return dash.no_update
    normalized_current = normalize_filter_values(current_funding, ALLOWED_FUNDING)
    if normalized_current == [clicked_category]:
        return dash.no_update
    return [clicked_category]


@app.callback(
    Output("shared-filter-store", "data"),
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def sync_shared_filter_state(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    valid_donut = (
        donut_funding
        if isinstance(donut_funding, str) and donut_funding in ALLOWED_FUNDING
        else None
    )
    return {
        "statuses": normalize_filter_values(selected_statuses, ALLOWED_STATUSES),
        "states": normalize_filter_values(selected_states, ALLOWED_STATES),
        "preemption": normalize_filter_values(selected_preemption, ALLOWED_PREEMPTION_RISKS),
        "waiver": normalize_filter_values(selected_waiver, ALLOWED_WAIVER_EXPOSURES),
        "demos": normalize_filter_values(selected_demos, ALLOWED_DEMOS),
        "funding": normalize_filter_values(selected_funding, ALLOWED_FUNDING),
        "donut_funding": valid_donut,
        "payment_range": normalize_numeric_range(
            payment_range, PAYMENT_RANGE_MIN, PAYMENT_RANGE_MAX
        ),
        "include_unspecified": normalize_bool_flag(include_unspecified, default=True),
        "cohort_range": normalize_numeric_range(cohort_range, COHORT_RANGE_MIN, COHORT_RANGE_MAX),
        "launch_year_range": normalize_numeric_range(
            launch_year_range, LAUNCH_YEAR_MIN, LAUNCH_YEAR_MAX
        ),
        "evaluated_only": normalize_bool_flag(evaluated_only, default=False),
        "outcome_themes": normalize_filter_values(selected_themes, ALLOWED_OUTCOME_THEMES),
    }


def _unpack_shared_filter_state(filter_state):
    """Return all shared-filter-store keys with defaults matching the store schema."""
    state = filter_state if isinstance(filter_state, dict) else {}
    return {
        "statuses": state.get("statuses", ALL_STATUSES),
        "states": state.get("states", []),
        "preemption": state.get("preemption", []),
        "waiver": state.get("waiver", []),
        "demos": state.get("demos", ALL_DEMOS),
        "funding": state.get("funding", ALL_FUNDING),
        "donut_funding": state.get("donut_funding"),
        "payment_range": state.get("payment_range", DEFAULT_PAYMENT_RANGE),
        "include_unspecified": state.get("include_unspecified", True),
        "cohort_range": state.get("cohort_range", DEFAULT_COHORT_RANGE),
        "launch_year_range": state.get("launch_year_range", DEFAULT_LAUNCH_YEAR_RANGE),
        "evaluated_only": state.get("evaluated_only", False),
        "outcome_themes": state.get("outcome_themes", []),
    }


@app.callback(
    [
        Output("kpi-summary-strip", "children"),
        Output("tab1-active-filter-badge", "children"),
        Output("tab1-active-filter-badge", "color"),
        Output("tab2-active-filter-summary", "children"),
        Output("tab2-active-filter-banner", "color"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def update_kpi_and_badges_callback(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        len(filtered_df),
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    tab2_summary, tab2_color = build_tab2_filter_summary(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        len(filtered_df),
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    return (
        kpi_children,
        badge_text,
        badge_color,
        tab2_summary,
        tab2_color,
    )


def render_vendor_chart(
    active_tab,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    partner_column="Intake_Partner",
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    if active_tab != "tab-market":
        return dash.no_update, dash.no_update, dash.no_update

    layer = partner_column if partner_column in PARTNER_LAYER_CONFIG else "Intake_Partner"
    cfg = PARTNER_LAYER_CONFIG[layer]

    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    valid_df = filtered_df[
        filtered_df[layer].notna()
        & (~filtered_df[layer].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    fig = build_partner_bar_chart(
        filtered_df,
        column=layer,
        title=cfg["title"],
        partner_label=cfg["partner_label"],
        color_sequence=cfg["color_sequence"],
    )
    if valid_df.empty:
        empty_noun = (
            "intake providers" if layer == "Intake_Partner" else f"{cfg['partner_label'].lower()}s"
        )
        alert_msg = (
            f"No verified {empty_noun} match the current filters "
            f"(all matching programs have Unknown or Pending RFP {cfg['partner_label'].lower()}s)."
            if not filtered_df.empty
            else f"No verified {empty_noun} match the current filters."
        )
        return fig, "", alert_msg

    provider_count = valid_df[layer].nunique()
    status_msg = (
        f"Vendor market share chart updated: showing {len(valid_df)} verified pilots "
        f"across {provider_count} {cfg['partner_label'].lower()}s."
    )
    return fig, status_msg, ""


@app.callback(
    [
        Output("vendor-bar-chart", "figure"),
        Output("vendor-chart-header", "children"),
        Output("vendor-chart-subtitle", "children"),
        Output("vendor-status-live", "children"),
        Output("vendor-alert-live", "children"),
    ],
    [
        Input("tabs", "active_tab"),
        Input("partner-layer-selector", "value"),
        Input("shared-filter-store", "data"),
    ],
)
def _render_vendor_chart_callback(active_tab, partner_layer, filter_state):
    if active_tab != "tab-market":
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    layer = partner_layer if partner_layer in PARTNER_LAYER_CONFIG else "Intake_Partner"
    cfg = PARTNER_LAYER_CONFIG[layer]
    header = [html.I(className=cfg["icon"], **{"aria-hidden": "true"}), cfg["header"]]
    subtitle = cfg["subtitle"]

    filters = _unpack_shared_filter_state(filter_state)
    fig, status_msg, alert_msg = render_vendor_chart(
        active_tab,
        filters["statuses"],
        filters["demos"],
        filters["funding"],
        donut_funding=filters["donut_funding"],
        partner_column=layer,
        payment_range=filters["payment_range"],
        include_unspecified=filters["include_unspecified"],
        cohort_range=filters["cohort_range"],
        launch_year_range=filters["launch_year_range"],
        evaluated_only=filters["evaluated_only"],
        selected_themes=filters["outcome_themes"],
        selected_states=filters["states"],
        selected_preemption=filters["preemption"],
        selected_waiver=filters["waiver"],
    )
    return fig, header, subtitle, status_msg, alert_msg


@app.callback(
    [
        Output("vendor-summary", "children"),
        Output("vendor-table", "children"),
    ],
    [
        Input("tabs", "active_tab"),
        Input("partner-layer-selector", "value"),
        Input("shared-filter-store", "data"),
    ],
)
def _update_vendor_a11y_summary_callback(active_tab, partner_layer, filter_state):
    if active_tab != "tab-market":
        return dash.no_update, dash.no_update
    layer = partner_layer if partner_layer in PARTNER_LAYER_CONFIG else "Intake_Partner"
    filters = _unpack_shared_filter_state(filter_state)
    filtered_df = filter_dataframe(
        filters["statuses"],
        filters["demos"],
        filters["funding"],
        filters["donut_funding"],
        payment_range=filters["payment_range"],
        include_unspecified=filters["include_unspecified"],
        cohort_range=filters["cohort_range"],
        launch_year_range=filters["launch_year_range"],
        evaluated_only=filters["evaluated_only"],
        selected_themes=filters["outcome_themes"],
        selected_states=filters["states"],
        selected_preemption=filters["preemption"],
        selected_waiver=filters["waiver"],
    )
    return build_vendor_a11y_summary(filtered_df, layer)


def update_directory_table(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    return build_table_records(filtered_df), 0


@app.callback(
    [
        Output("datatable-interactivity", "data"),
        Output("datatable-interactivity", "page_current"),
        Output("directory-filter-badge", "children"),
        Output("directory-filter-badge", "color"),
    ],
    [
        Input("shared-filter-store", "data"),
        Input("tabs", "active_tab"),
    ],
)
def sync_directory_from_filter_store(filter_state, active_tab="tab-2"):
    if active_tab != "tab-2":
        return dash.no_update, dash.no_update, dash.no_update, dash.no_update
    filters = _unpack_shared_filter_state(filter_state)
    records, page = update_directory_table(
        filters["statuses"],
        filters["demos"],
        filters["funding"],
        filters["donut_funding"],
        payment_range=filters["payment_range"],
        include_unspecified=filters["include_unspecified"],
        cohort_range=filters["cohort_range"],
        launch_year_range=filters["launch_year_range"],
        evaluated_only=filters["evaluated_only"],
        selected_themes=filters["outcome_themes"],
        selected_states=filters["states"],
        selected_preemption=filters["preemption"],
        selected_waiver=filters["waiver"],
    )
    badge_text, badge_color = build_active_filter_badge(
        filters["statuses"],
        filters["demos"],
        filters["funding"],
        filters["donut_funding"],
        len(records),
        payment_range=filters["payment_range"],
        include_unspecified=filters["include_unspecified"],
        cohort_range=filters["cohort_range"],
        launch_year_range=filters["launch_year_range"],
        evaluated_only=filters["evaluated_only"],
        selected_themes=filters["outcome_themes"],
        selected_states=filters["states"],
        selected_preemption=filters["preemption"],
        selected_waiver=filters["waiver"],
    )
    return records, page, badge_text, badge_color


def _build_map_a11y_summary(filtered_df, selected_metric=DEFAULT_METRIC):
    """Build accessible text summary and companion table for the Tab 1 map chart."""
    metric = validate_metric(selected_metric)
    metric_label = METRIC_LEGEND_LABELS.get(metric, metric)
    if metric == "Effectiveness_Score":
        eval_df = _get_evaluated_subset(filtered_df)
        eval_count = len(eval_df)
        uneval_count = len(filtered_df) - eval_count
        if eval_count == 0:
            map_summary = html.P(
                "Map showing 0 evaluated programs with published Effectiveness Scores. "
                "Adjust filters or click 'Reset All Filters'."
            )
        elif uneval_count > 0:
            map_summary = html.P(
                f"Map showing {eval_count} evaluated guaranteed income programs colored by "
                f"{metric_label} ({uneval_count} unevaluated programs excluded)."
            )
        else:
            map_summary = html.P(
                f"Map showing {eval_count} evaluated guaranteed income programs colored by {metric_label}."
            )
        map_table = render_accessible_table(
            eval_df,
            caption=f"Evaluated Guaranteed Income Programs by {metric_label}",
            columns=[
                ("Jurisdiction", "Jurisdiction"),
                ("Status", "Status"),
                ("Effectiveness_Score", metric_label),
            ],
            formatters={
                "Effectiveness_Score": lambda v: _format_score(v) if pd.notna(v) else "N/A"
            },
            max_rows=max(eval_count, 50),
            empty_message="No matching pilots have published evaluations.",
        )
        return map_summary, map_table

    count = len(filtered_df)
    table_max_rows = max(count, 50)
    map_summary = html.P(
        f"Map showing {count} guaranteed income programs colored by {metric_label}."
    )
    map_table = render_accessible_table(
        filtered_df,
        caption=f"Guaranteed Income Programs by {metric_label}",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Status", "Status"),
            (metric, metric_label),
        ],
        max_rows=table_max_rows,
    )
    return map_summary, map_table


def _build_donut_and_matrix_a11y_summaries(filtered_df):
    """Build accessible text summaries and companion tables for Tab 1 donut and matrix charts."""
    count = len(filtered_df)
    table_max_rows = max(count, 50)

    funding_counts = filtered_df.groupby("Funding_Category").size().reset_index(name="Programs")
    donut_summary = html.P(
        f"Funding distribution across {len(funding_counts)} funding categories covering {count} programs."
    )
    donut_table = render_accessible_table(
        funding_counts,
        caption="Funding Mechanism Distribution",
        columns=[
            ("Funding_Category", "Funding Category"),
            ("Programs", "Programs"),
        ],
        max_rows=table_max_rows,
    )

    matrix_summary = html.P(
        f"Strategic evaluation scatter plot comparing Structural Need and Launch Viability for {count} programs."
    )
    matrix_table = render_accessible_table(
        filtered_df,
        caption="Strategic Evaluation Matrix Data",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Status", "Status"),
            ("Need_Index", "Structural Need Index"),
            ("Viability_Score", "Launch Viability Score"),
            ("Cohort_Size", "Cohort Size"),
        ],
        max_rows=table_max_rows,
    )
    return donut_summary, donut_table, matrix_summary, matrix_table


def build_dashboard_a11y_summaries(filtered_df, selected_metric=DEFAULT_METRIC):
    """Build accessible text summaries and companion tables for Tab 1 charts."""
    map_summary, map_table = _build_map_a11y_summary(filtered_df, selected_metric)
    donut_summary, donut_table, matrix_summary, matrix_table = (
        _build_donut_and_matrix_a11y_summaries(filtered_df)
    )
    return map_summary, map_table, donut_summary, donut_table, matrix_summary, matrix_table


def build_vendor_a11y_summary(filtered_df, partner_column="Intake_Partner"):
    """Build accessible text summary and companion table for Tab 2 partner chart."""
    layer = partner_column if partner_column in PARTNER_LAYER_CONFIG else "Intake_Partner"
    cfg = PARTNER_LAYER_CONFIG[layer]
    valid_df = filtered_df[
        filtered_df[layer].notna()
        & (~filtered_df[layer].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    counts = valid_df.groupby(layer).size().reset_index(name="Programs")
    if not counts.empty:
        counts = counts.sort_values(by=["Programs", layer], ascending=[False, True])
    summary = html.P(
        f"{cfg['partner_label']} share across {len(valid_df)} verified pilots and {len(counts)} providers."
    )
    table = render_accessible_table(
        counts,
        caption=f"{cfg['partner_label']} Market Share",
        columns=[
            (layer, cfg["partner_label"]),
            ("Programs", "Programs"),
        ],
        max_rows=max(len(filtered_df), 50),
    )
    return summary, table


@app.callback(
    [
        Output("map-summary", "children"),
        Output("map-table", "children"),
        Output("donut-summary", "children"),
        Output("donut-table", "children"),
        Output("matrix-summary", "children"),
        Output("matrix-table", "children"),
    ],
    [
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("tabs", "active_tab"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("primary-view-toggle", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def update_dashboard_a11y_summaries(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    active_tab="tab-1",
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    primary_view="map",
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    if active_tab is not None and active_tab != "tab-1":
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    trigger_id = _get_triggered_id()
    is_map_view = primary_view is None or primary_view == "map"
    if trigger_id in {"primary-view-toggle", "metric-toggle"} and not is_map_view:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    safe_metric = validate_metric(selected_metric)
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    if trigger_id in {"metric-toggle", "primary-view-toggle"}:
        map_summary, map_table = _build_map_a11y_summary(filtered_df, safe_metric)
        return (
            map_summary,
            map_table,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )
    if not is_map_view:
        donut_summary, donut_table, matrix_summary, matrix_table = (
            _build_donut_and_matrix_a11y_summaries(filtered_df)
        )
        return (
            dash.no_update,
            dash.no_update,
            donut_summary,
            donut_table,
            matrix_summary,
            matrix_table,
        )
    (
        map_summary,
        map_table,
        donut_summary,
        donut_table,
        matrix_summary,
        matrix_table,
    ) = build_dashboard_a11y_summaries(filtered_df, safe_metric)
    return (
        map_summary,
        map_table,
        donut_summary,
        donut_table,
        matrix_summary,
        matrix_table,
    )


@app.callback(
    [
        Output("map-view-container", "style"),
        Output("timeline-view-container", "style"),
    ],
    [Input("primary-view-toggle", "value")],
)
def toggle_primary_view(selected_view):
    if selected_view == "timeline":
        return {"display": "none"}, {"display": "block"}
    if selected_view in {"outcomes", "cliff"}:
        return {"display": "none"}, {"display": "none"}
    return {"display": "block"}, {"display": "none"}


@app.callback(
    Output("outcomes-view-container", "style"),
    [Input("primary-view-toggle", "value")],
)
def toggle_outcomes_view(selected_view):
    if selected_view == "outcomes":
        return {"display": "block"}
    return {"display": "none"}


@app.callback(
    Output("cliff-view-container", "style"),
    [Input("primary-view-toggle", "value")],
)
def toggle_cliff_view(selected_view):
    if selected_view == "cliff":
        return {"display": "block"}
    return {"display": "none"}


@app.callback(
    [
        Output("tabs", "active_tab", allow_duplicate=True),
        Output("primary-view-toggle", "value", allow_duplicate=True),
        Output("cliff-pilot-preset", "value", allow_duplicate=True),
        Output("offcanvas-details", "is_open", allow_duplicate=True),
    ],
    [Input({"type": "offcanvas-simulate-cliff-btn", "jurisdiction": ALL}, "n_clicks")],
    prevent_initial_call=True,
)
def launch_cliff_simulator_from_offcanvas(btn_clicks):
    """Switch to the Benefits Cliff Simulator pre-filled from the active offcanvas pilot."""
    if not btn_clicks or not any(isinstance(c, int) and c > 0 for c in btn_clicks):
        raise PreventUpdate
    trigger_id = ctx.triggered_id
    if not isinstance(trigger_id, dict) or trigger_id.get("type") != "offcanvas-simulate-cliff-btn":
        raise PreventUpdate
    jurisdiction = trigger_id.get("jurisdiction")
    if not isinstance(jurisdiction, str) or jurisdiction not in ALLOWED_JURISDICTIONS:
        raise PreventUpdate
    return "tab-1", "cliff", jurisdiction, False


@app.callback(
    [
        Output("cliff-state-select", "value"),
        Output("cliff-household-size", "value"),
        Output("cliff-stipend-input", "value"),
        Output("cliff-default-stipend-note", "children"),
    ],
    [Input("cliff-pilot-preset", "value")],
    prevent_initial_call=False,
)
def apply_cliff_pilot_preset(selected_preset):
    """Pre-fill state, inferred household size, and monthly stipend from a selected pilot preset."""
    if not isinstance(selected_preset, str) or selected_preset not in ALLOWED_JURISDICTIONS:
        return dash.no_update, dash.no_update, dash.no_update, ""

    matching_rows = df[df["Jurisdiction"] == selected_preset]
    if matching_rows.empty:
        return dash.no_update, dash.no_update, dash.no_update, ""

    row = matching_rows.iloc[0]
    state_code = extract_state_from_jurisdiction(selected_preset, rules=BENEFIT_RULES)
    household_size = infer_household_size(row.get("Demographic"))
    stipend, used_default = extract_pilot_stipend(
        row.get("Monthly_Amount_Min"),
        row.get("Monthly_Amount_Max"),
    )

    note = ""
    if used_default:
        note = dbc.Alert(
            [
                decorative_icon("bi bi-exclamation-triangle me-2"),
                f"{selected_preset} does not list a fixed numeric recurring monthly stipend; "
                f"defaulting cleanly to ${stipend:,}/mo for simulation.",
            ],
            color="warning",
            className="small py-2 px-3 mb-0",
        )
    return state_code, household_size, stipend, note


@app.callback(
    [
        Output("cliff-earned-income-value", "children"),
        Output("cliff-simulator-chart", "figure"),
        Output("cliff-summary", "children"),
        Output("cliff-table", "children"),
        Output("cliff-breakdown-table", "children"),
    ],
    [
        Input("cliff-state-select", "value"),
        Input("cliff-household-size", "value"),
        Input("cliff-earned-income-slider", "value"),
        Input("cliff-stipend-input", "value"),
        Input("cliff-rule-mode", "value"),
        Input("cliff-pilot-preset", "value"),
        Input("primary-view-toggle", "value"),
    ],
)
def update_benefits_cliff_simulator(
    state_code=CLIFF_DEFAULT_STATE,
    household_size=CLIFF_DEFAULT_HOUSEHOLD_SIZE,
    earned_income=CLIFF_DEFAULT_EARNED_INCOME,
    stipend=CLIFF_DEFAULT_STIPEND,
    rule_mode=CLIFF_DEFAULT_RULE_MODE,
    pilot_preset=CLIFF_DEFAULT_PILOT,
    primary_view="cliff",
):
    """Render offline Benefits Cliff Simulator chart, summary, and synchronized breakdown table."""
    valid_state = normalize_state_code(state_code, rules=BENEFIT_RULES)
    valid_size = normalize_household_size(household_size)
    valid_income = normalize_earned_income(earned_income)
    valid_stipend = normalize_stipend(stipend)
    valid_mode = normalize_rule_mode(rule_mode)

    pilot_label = (
        pilot_preset
        if isinstance(pilot_preset, str) and pilot_preset in ALLOWED_JURISDICTIONS
        else None
    )

    simulation = simulate_income_curve(
        stipend=valid_stipend,
        household_size=valid_size,
        state_code=valid_state,
        rules=BENEFIT_RULES,
    )
    snapshot = calculate_household_snapshot(
        earned_income=valid_income,
        stipend=valid_stipend,
        household_size=valid_size,
        state_code=valid_state,
        rules=BENEFIT_RULES,
    )
    fig = build_benefits_cliff_figure(
        simulation=simulation,
        selected_earned_income=valid_income,
        rule_mode=valid_mode,
        pilot_label=pilot_label,
    )
    summary = render_summary_text(
        build_benefits_cliff_summary_text(simulation, snapshot, rule_mode=valid_mode)
    )
    curve_df = build_benefits_cliff_curve_df(simulation)
    companion_table = render_accessible_table(
        curve_df,
        caption=f"Monthly Net Household Resources by Earned Income ({snapshot['state_name']})",
        columns=[
            ("Earned_Income", "Monthly Earned Income"),
            ("Baseline_Resources", "Baseline Resources"),
            ("Counted_Resources", "Stipend Counted"),
            ("Waived_Resources", "Stipend Waived"),
            ("Waiver_Savings", "Waiver Savings"),
        ],
        max_rows=20,
    )
    breakdown_table = build_benefits_cliff_breakdown_table(snapshot, rule_mode=valid_mode)
    return f"${valid_income:,}/mo", fig, summary, companion_table, breakdown_table


@app.callback(
    [
        Output("outcomes-empty-state", "children"),
        Output("outcomes-content-wrapper", "style"),
        Output("outcomes-theme-chart", "figure"),
        Output("outcomes-theme-summary", "children"),
        Output("outcomes-theme-table", "children"),
        Output("outcomes-score-chart", "figure"),
        Output("outcomes-score-summary", "children"),
        Output("outcomes-score-table", "children"),
        Output("outcomes-synthesis-table-container", "children"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("tabs", "active_tab"),
        Input("primary-view-toggle", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def update_outcomes_synthesis_callback(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    active_tab="tab-1",
    primary_view="outcomes",
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    if active_tab != "tab-1" or primary_view != "outcomes":
        raise PreventUpdate
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    evaluated_df = _get_evaluated_subset(filtered_df)
    counts_df = _compute_outcome_theme_counts(evaluated_df) if not evaluated_df.empty else None
    theme_fig = build_outcomes_theme_figure(
        filtered_df, evaluated_df=evaluated_df, counts_df=counts_df
    )
    theme_summary, theme_table = build_outcomes_theme_a11y_summary(
        filtered_df, evaluated_df=evaluated_df, counts_df=counts_df
    )
    score_fig = build_outcomes_score_figure(filtered_df, evaluated_df=evaluated_df)
    score_summary, score_table = build_outcomes_score_a11y_summary(
        filtered_df, evaluated_df=evaluated_df
    )
    if evaluated_df.empty:
        return (
            build_outcomes_empty_state(),
            {"display": "none"},
            theme_fig,
            theme_summary,
            theme_table,
            score_fig,
            score_summary,
            score_table,
            html.Div(),
        )
    return (
        None,
        {"display": "block"},
        theme_fig,
        theme_summary,
        theme_table,
        score_fig,
        score_summary,
        score_table,
        build_outcomes_synthesis_table(filtered_df, evaluated_df=evaluated_df),
    )


@app.callback(
    [
        Output("pilot-timeline-chart", "figure"),
        Output("timeline-summary", "children"),
        Output("timeline-table", "children"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("timeline-economic-overlay-toggle", "value"),
        Input("tabs", "active_tab"),
        Input("primary-view-toggle", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def update_pilot_timeline_callback(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    economic_overlay_value=None,
    active_tab="tab-1",
    primary_view="timeline",
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
):
    if active_tab != "tab-1" or primary_view != "timeline":
        raise PreventUpdate
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )
    show_economic_context = _is_economic_overlay_enabled(economic_overlay_value)
    fig_timeline = build_pilot_timeline_figure(
        filtered_df, show_economic_context=show_economic_context
    )
    summary, table = build_timeline_a11y_summary(
        filtered_df, show_economic_context=show_economic_context
    )
    return fig_timeline, summary, table


def _normalize_donut_funding(raw_donut):
    if isinstance(raw_donut, dict):
        candidate = extract_click_value(raw_donut, field="label")
        if candidate in ALLOWED_FUNDING:
            return candidate
    elif isinstance(raw_donut, str) and raw_donut in ALLOWED_FUNDING:
        return raw_donut
    return None


def _build_map_figure(filtered_df, selected_metric):
    if filtered_df.empty:
        return build_empty_figure("Geographic Program Distribution")

    current_label = METRIC_LEGEND_LABELS[selected_metric]
    hover_metric_label = METRIC_HOVER_LABELS[selected_metric]
    map_custom_data = [
        "Status",
        "Cohort_Size",
        "Opportunity_Score",
        "Need_Index",
        "Viability_Score",
        "Effectiveness_Score",
        "Preemption_Risk",
        "Preemption_Penalty",
        "Waiver_Exposure",
        "Waiver_Penalty",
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
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Preemption: %{customdata[6]} (%{customdata[7]})<br>"
            "Waiver Gaps: %{customdata[8]} (%{customdata[9]})<br>"
            f"{hover_metric_label}: " + "%{customdata[5]} / 100<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    elif selected_metric == "Cohort_Size":
        map_df["Visual_Size"] = np.sqrt(map_df["Cohort_Size"].replace(0, 10)) + 4
        size_col = "Visual_Size"
        color_col = "Cohort_Size"
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 35
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Preemption: %{customdata[6]} (%{customdata[7]})<br>"
            "Waiver Gaps: %{customdata[8]} (%{customdata[9]})<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    elif selected_metric == "Need_Index":
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_REDS_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Preemption: %{customdata[6]} (%{customdata[7]})<br>"
            "Waiver Gaps: %{customdata[8]} (%{customdata[9]})<br>"
            f"{hover_metric_label}: " + "%{customdata[3]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    elif selected_metric == "Viability_Score":
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_VIRIDIS_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Preemption: %{customdata[6]} (%{customdata[7]})<br>"
            "Waiver Gaps: %{customdata[8]} (%{customdata[9]})<br>"
            f"{hover_metric_label}: " + "%{customdata[4]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = ACCESSIBLE_PLASMA_SCALE
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Preemption: %{customdata[6]} (%{customdata[7]})<br>"
            "Waiver Gaps: %{customdata[8]} (%{customdata[9]})<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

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
        zoom=3.5,
        center={"lat": 39.5, "lon": -96.0},
        map_style="carto-positron",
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
    halo_trace = go.Scattermap(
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
        autosize=True,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig_map


def _build_donut_figure(filtered_df):
    if filtered_df.empty:
        return build_empty_figure("Funding Distribution (Click slice to filter)")

    fig_donut = px.pie(
        filtered_df,
        names="Funding_Category",
        hole=0.6,
        title="Funding Distribution (Click slice to filter)",
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo="percent+label",
        marker={"line": {"color": "#ffffff", "width": 2}},
    )
    fig_donut.update_layout(
        autosize=True,
        title={
            "text": "Funding Distribution (Click slice to filter)",
            "font": {"size": 13},
            "x": 0.5,
            "xanchor": "center",
        },
        piecolorway=ACCESSIBLE_CHART_PALETTE,
        margin={"r": 12, "t": 40, "l": 12, "b": 48},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.02,
            "xanchor": "center",
            "x": 0.5,
            "font": {"size": 11},
        },
    )
    return fig_donut


def _build_risk_matrix_figure(filtered_df):
    if filtered_df.empty:
        return build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")

    matrix_df = filtered_df.copy()
    matrix_df.loc[:, "Bubble_Size"] = matrix_df["Cohort_Size"].replace(0, 100)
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
        autosize=True,
        margin={"r": 20, "t": 40, "l": 20, "b": 50},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
    )
    return fig_matrix


def _build_dashboard_live_messages(filtered_df, selected_metric):
    if filtered_df.empty:
        return (
            "",
            "No programs match the current filter selection. Strategic evaluation charts are empty.",
        )
    current_label = METRIC_LEGEND_LABELS[selected_metric]
    if selected_metric == "Effectiveness_Score":
        eval_count = len(_get_evaluated_subset(filtered_df))
        if eval_count == 0:
            return (
                "",
                "No matching pilots have published evaluation scores. Adjust filters or click 'Reset All Filters'.",
            )
        status_msg = (
            f"Dashboard updated ({current_label}): showing {eval_count} evaluated programs "
            f"on the map out of {len(filtered_df)} matching programs."
        )
        return status_msg, ""
    status_msg = (
        f"Dashboard updated ({current_label}): showing {len(filtered_df)} programs "
        f"across {filtered_df['Funding_Category'].nunique()} funding categories."
    )
    return status_msg, ""


@app.callback(
    [
        Output("gbi-map", "figure"),
        Output("funding-donut", "figure"),
        Output("risk-matrix", "figure"),
        Output("jurisdiction-search", "options"),
        Output("dashboard-status-live", "children"),
        Output("dashboard-alert-live", "children"),
    ],
    [
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("reset-chart-btn", "n_clicks"),
        Input("tabs", "active_tab"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("primary-view-toggle", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
)
def _update_dashboards_callback(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    reset_clicks=0,
    active_tab="tab-1",
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    evaluated_only=False,
    selected_themes=None,
    primary_view="map",
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
    donut_funding=None,
):
    if isinstance(reset_clicks, (str, dict)):
        donut_funding = reset_clicks
        reset_clicks = 0
        active_tab = "tab-1"

    if active_tab is not None and active_tab != "tab-1":
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )

    trigger_id = _get_triggered_id()
    is_map_view = primary_view is None or primary_view == "map"
    if trigger_id == "primary-view-toggle" and not is_map_view:
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )

    safe_metric = validate_metric(selected_metric)
    effective_donut = _normalize_donut_funding(donut_funding)
    filtered_df = filter_dataframe(
        selected_statuses,
        selected_demos,
        selected_funding,
        effective_donut,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        evaluated_only=evaluated_only,
        selected_themes=selected_themes,
        selected_states=selected_states,
        selected_preemption=selected_preemption,
        selected_waiver=selected_waiver,
    )

    if trigger_id == "primary-view-toggle":
        fig_map = _build_map_figure(filtered_df, safe_metric)
        return (
            fig_map,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )

    status_msg, alert_msg = _build_dashboard_live_messages(filtered_df, safe_metric)
    fig_map = _build_map_figure(filtered_df, safe_metric) if is_map_view else dash.no_update

    if trigger_id == "metric-toggle":
        return (
            fig_map,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            status_msg,
            alert_msg,
        )

    fig_donut = _build_donut_figure(filtered_df)
    fig_matrix = _build_risk_matrix_figure(filtered_df)
    return (
        fig_map,
        fig_donut,
        fig_matrix,
        build_jurisdiction_options(filtered_df),
        status_msg,
        alert_msg,
    )


def _resolve_triggered_jurisdiction(
    trigger_id,
    map_click,
    matrix_click,
    active_cell=None,
    derived_viewport_data=None,
    table_data=None,
    page_current=0,
    page_size=15,
    jurisdiction_search=None,
):
    loc_name = None
    if trigger_id == "gbi-map":
        loc_name = extract_click_value(map_click, field="hovertext")
    elif trigger_id == "risk-matrix":
        loc_name = extract_click_value(matrix_click, customdata_index=0)
    elif trigger_id == "datatable-interactivity" and isinstance(active_cell, dict):
        raw_row_id = active_cell.get("row_id")
        if isinstance(raw_row_id, str) and raw_row_id.strip():
            loc_name = raw_row_id.strip()
        if not loc_name:
            rows = derived_viewport_data if derived_viewport_data is not None else table_data
            row_idx = active_cell.get("row")
            if isinstance(rows, list) and isinstance(row_idx, int):
                safe_page = (
                    page_current if isinstance(page_current, int) and page_current >= 0 else 0
                )
                safe_size = page_size if isinstance(page_size, int) and page_size > 0 else 15
                absolute_idx = safe_page * safe_size + row_idx
                if 0 <= absolute_idx < len(rows) and isinstance(rows[absolute_idx], dict):
                    candidate = rows[absolute_idx].get("Jurisdiction")
                    if isinstance(candidate, str) and candidate.strip():
                        loc_name = candidate.strip()
    elif trigger_id == "jurisdiction-search" and isinstance(jurisdiction_search, str):
        stripped = jurisdiction_search.strip()
        if stripped:
            loc_name = stripped
    return loc_name


@app.callback(
    [Output("offcanvas-details", "is_open"), Output("offcanvas-content", "children")],
    [
        Input("gbi-map", "clickData"),
        Input("risk-matrix", "clickData"),
        Input("datatable-interactivity", "active_cell"),
    ],
    [
        State("offcanvas-details", "is_open"),
        State("datatable-interactivity", "derived_viewport_data"),
        State("datatable-interactivity", "data"),
    ],
)
def display_click_data(
    map_click,
    matrix_click,
    active_cell=None,
    is_open=False,
    derived_viewport_data=None,
    table_data=None,
    page_current=0,
    page_size=15,
    jurisdiction_search=None,
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    trigger_id = _get_triggered_id()
    if not trigger_id:
        return is_open, dash.no_update

    loc_name = _resolve_triggered_jurisdiction(
        trigger_id,
        map_click,
        matrix_click,
        active_cell=active_cell,
        derived_viewport_data=derived_viewport_data,
        table_data=table_data,
        page_current=page_current,
        page_size=page_size,
        jurisdiction_search=jurisdiction_search,
    )

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)


@app.callback(
    [
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
    ],
    [
        Input("open-details-btn", "n_clicks"),
        Input("datatable-interactivity", "selected_rows"),
        Input("open-table-details-btn", "n_clicks"),
    ],
    [
        State("offcanvas-details", "is_open"),
        State("jurisdiction-search", "value"),
        State("datatable-interactivity", "derived_virtual_data"),
        State("datatable-interactivity", "data"),
    ],
    prevent_initial_call=True,
)
def _keyboard_program_details_callback(
    open_btn_clicks,
    selected_rows,
    open_table_btn_clicks,
    is_open,
    selected_program,
    derived_virtual_data,
    table_data,
):
    rows = derived_virtual_data if isinstance(derived_virtual_data, list) else table_data
    return display_keyboard_program_details(
        open_btn_clicks=open_btn_clicks,
        selected_rows=selected_rows,
        open_table_btn_clicks=open_table_btn_clicks,
        is_open=is_open,
        selected_program=selected_program,
        table_data=rows,
    )


def display_keyboard_program_details(
    open_btn_clicks=None,
    selected_rows=None,
    open_table_btn_clicks=None,
    is_open=False,
    selected_program=None,
    table_data=None,
):
    trigger_id = _get_triggered_id()
    if not trigger_id:
        return is_open, dash.no_update

    loc_name = None
    if (
        trigger_id == "open-details-btn"
        and open_btn_clicks
        and isinstance(selected_program, str)
        and selected_program.strip()
    ):
        loc_name = selected_program.strip()
    elif (
        (
            trigger_id == "datatable-interactivity"
            or (trigger_id == "open-table-details-btn" and open_table_btn_clicks)
        )
        and isinstance(selected_rows, list)
        and selected_rows
    ):
        row_idx = selected_rows[0]
        if (
            isinstance(table_data, list)
            and isinstance(row_idx, int)
            and 0 <= row_idx < len(table_data)
            and isinstance(table_data[row_idx], dict)
        ):
            candidate = table_data[row_idx].get("Jurisdiction")
            if isinstance(candidate, str) and candidate.strip():
                loc_name = candidate.strip()

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update
    return True, build_offcanvas_content(matching_rows.iloc[0])


@app.callback(
    [
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
    ],
    [Input("pilot-timeline-chart", "clickData")],
    [State("offcanvas-details", "is_open")],
    prevent_initial_call=True,
)
def open_offcanvas_from_timeline(timeline_click, is_open=False):
    loc_name = extract_click_value(timeline_click, customdata_index=0) or extract_click_value(
        timeline_click, field="y"
    )
    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_offcanvas_content(matching_rows.iloc[0])


@app.callback(
    Output("active-jurisdiction-store", "data", allow_duplicate=True),
    [Input("pilot-timeline-chart", "clickData")],
    [State("active-jurisdiction-store", "data")],
    prevent_initial_call=True,
)
def sync_active_jurisdiction_from_timeline(timeline_click, active_jurisdiction=None):
    loc_name = extract_click_value(timeline_click, customdata_index=0) or extract_click_value(
        timeline_click, field="y"
    )
    if not loc_name:
        return active_jurisdiction
    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return active_jurisdiction
    return matching_rows.iloc[0]["Jurisdiction"]


def _resolve_outcomes_jurisdiction(score_click=None, drawer_clicks=None) -> str | None:
    trigger_id = _get_triggered_id()
    if trigger_id == "outcomes-score-chart":
        return extract_click_value(score_click, customdata_index=0) or extract_click_value(
            score_click, field="y"
        )
    if isinstance(trigger_id, dict) and trigger_id.get("type") == "outcomes-open-drawer":
        if not drawer_clicks or not any(c for c in drawer_clicks if isinstance(c, int) and c > 0):
            return None
        candidate = trigger_id.get("jurisdiction")
        if isinstance(candidate, str) and candidate in ALLOWED_JURISDICTIONS:
            return candidate
    return None


@app.callback(
    [
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
    ],
    [
        Input("outcomes-score-chart", "clickData"),
        Input({"type": "outcomes-open-drawer", "jurisdiction": ALL}, "n_clicks"),
    ],
    [State("offcanvas-details", "is_open")],
    prevent_initial_call=True,
)
def open_offcanvas_from_outcomes(score_click=None, drawer_clicks=None, is_open=False):
    loc_name = _resolve_outcomes_jurisdiction(score_click, drawer_clicks)
    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_offcanvas_content(matching_rows.iloc[0])


@app.callback(
    Output("active-jurisdiction-store", "data", allow_duplicate=True),
    [
        Input("outcomes-score-chart", "clickData"),
        Input({"type": "outcomes-open-drawer", "jurisdiction": ALL}, "n_clicks"),
    ],
    [State("active-jurisdiction-store", "data")],
    prevent_initial_call=True,
)
def sync_active_jurisdiction_from_outcomes(
    score_click=None, drawer_clicks=None, active_jurisdiction=None
):
    loc_name = _resolve_outcomes_jurisdiction(score_click, drawer_clicks)
    if not loc_name:
        return active_jurisdiction
    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return active_jurisdiction
    return matching_rows.iloc[0]["Jurisdiction"]


@app.callback(
    Output("active-jurisdiction-store", "data"),
    [
        Input("gbi-map", "clickData"),
        Input("risk-matrix", "clickData"),
        Input("datatable-interactivity", "active_cell"),
        Input("jurisdiction-search", "value"),
        Input("open-details-btn", "n_clicks"),
        Input("datatable-interactivity", "selected_rows"),
        Input("open-table-details-btn", "n_clicks"),
    ],
    [
        State("datatable-interactivity", "derived_viewport_data"),
        State("datatable-interactivity", "data"),
        State("active-jurisdiction-store", "data"),
        State("datatable-interactivity", "derived_virtual_data"),
    ],
)
def sync_active_jurisdiction(
    map_click,
    matrix_click,
    active_cell=None,
    jurisdiction_search=None,
    open_btn_clicks=None,
    selected_rows=None,
    open_table_btn_clicks=None,
    derived_viewport_data=None,
    table_data=None,
    active_jurisdiction=None,
    derived_virtual_data=None,
    selected_program=None,
):
    trigger_id = _get_triggered_id()
    if not trigger_id:
        return active_jurisdiction

    triggered_prop_id = _get_triggered_prop_id()
    loc_name = None
    chosen_program = selected_program if isinstance(selected_program, str) else jurisdiction_search
    if (
        trigger_id == "open-details-btn"
        and isinstance(chosen_program, str)
        and chosen_program.strip()
    ):
        loc_name = chosen_program.strip()
    elif (
        trigger_id == "open-table-details-btn"
        or triggered_prop_id == "datatable-interactivity.selected_rows"
        or (
            trigger_id == "datatable-interactivity"
            and triggered_prop_id != "datatable-interactivity.active_cell"
            and isinstance(selected_rows, list)
            and selected_rows
            and not isinstance(active_cell, dict)
        )
    ):
        rows = derived_virtual_data if isinstance(derived_virtual_data, list) else table_data
        if isinstance(selected_rows, list) and selected_rows and isinstance(rows, list):
            row_idx = selected_rows[0]
            if (
                not isinstance(row_idx, bool)
                and isinstance(row_idx, int)
                and 0 <= row_idx < len(rows)
                and isinstance(rows[row_idx], dict)
            ):
                candidate = rows[row_idx].get("Jurisdiction")
                if isinstance(candidate, str) and candidate.strip():
                    loc_name = candidate.strip()
    else:
        loc_name = _resolve_triggered_jurisdiction(
            trigger_id,
            map_click,
            matrix_click,
            active_cell=active_cell,
            derived_viewport_data=derived_viewport_data,
            table_data=table_data,
            jurisdiction_search=jurisdiction_search,
        )

    if not loc_name:
        return active_jurisdiction

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return active_jurisdiction
    return matching_rows.iloc[0]["Jurisdiction"]


@app.callback(
    [
        Output("pinned-pilots-store", "data"),
        Output("pin-limit-message-store", "data"),
        Output("comparison-status-live", "children"),
    ],
    [
        Input("offcanvas-pin-btn", "n_clicks"),
        Input({"type": "unpin-chip-btn", "index": ALL}, "n_clicks"),
        Input({"type": "modal-unpin-btn", "index": ALL}, "n_clicks"),
        Input("clear-pins-btn", "n_clicks"),
        Input("modal-clear-pins-btn", "n_clicks"),
    ],
    [
        State("active-jurisdiction-store", "data"),
        State("pinned-pilots-store", "data"),
    ],
    prevent_initial_call=True,
)
def manage_pinned_pilots(
    pin_clicks,
    chip_unpin_clicks,
    modal_unpin_clicks,
    clear_clicks,
    modal_clear_clicks,
    active_jurisdiction,
    pinned_pilots,
):
    triggered = None
    triggered_id = None
    with contextlib.suppress(
        dash.exceptions.MissingCallbackContextException, AttributeError, ValueError
    ):
        triggered = getattr(ctx, "triggered", None)
        if triggered:
            triggered_id = getattr(ctx, "triggered_id", None)

    if not triggered or not isinstance(triggered, list):
        return dash.no_update, dash.no_update, dash.no_update

    triggered_item = triggered[0]
    if not isinstance(triggered_item, dict) or not triggered_item.get("value"):
        return dash.no_update, dash.no_update, dash.no_update

    if triggered_id in ("clear-pins-btn", "modal-clear-pins-btn"):
        updated, limit_msg = update_pinned_pilots_list(pinned_pilots, "clear")
        return updated, limit_msg, "Cleared all pinned pilots from comparison."

    if triggered_id == "offcanvas-pin-btn":
        if not isinstance(active_jurisdiction, str) or not active_jurisdiction.strip():
            return dash.no_update, dash.no_update, dash.no_update
        target = active_jurisdiction.strip()
        prior = sanitize_pinned_pilots(pinned_pilots)
        updated, limit_msg = update_pinned_pilots_list(pinned_pilots, "toggle", target)
        if limit_msg:
            status_msg = limit_msg
        elif target in prior and target not in updated:
            status_msg = (
                f"Unpinned {target} from comparison ({len(updated)} of {MAX_PINNED_PILOTS} pinned)."
            )
        else:
            status_msg = (
                f"Pinned {target} for comparison ({len(updated)} of {MAX_PINNED_PILOTS} pinned)."
            )
        return updated, limit_msg, status_msg

    if isinstance(triggered_id, dict) and triggered_id.get("type") in (
        "unpin-chip-btn",
        "modal-unpin-btn",
    ):
        target = triggered_id.get("index")
        updated, limit_msg = update_pinned_pilots_list(pinned_pilots, "remove", target)
        status_msg = (
            f"Unpinned {target} from comparison ({len(updated)} of {MAX_PINNED_PILOTS} pinned)."
        )
        return updated, limit_msg, status_msg

    return dash.no_update, dash.no_update, dash.no_update


@app.callback(
    [
        Output("offcanvas-pin-btn", "children"),
        Output("offcanvas-pin-btn", "color"),
        Output("offcanvas-pin-btn", "disabled"),
        Output("offcanvas-pin-count-badge", "children"),
        Output("offcanvas-pin-feedback", "children"),
        Output("pinned-count-badge", "children"),
        Output("pinned-count-badge", "color"),
        Output("comparison-tray-chips", "children"),
        Output("comparison-tray-feedback", "children"),
        Output("open-compare-modal-btn", "children"),
        Output("open-compare-modal-btn", "disabled"),
        Output("clear-pins-btn", "disabled"),
        Output("comparison-modal-body", "children"),
        Output("offcanvas-compare-btn", "children"),
        Output("offcanvas-compare-btn", "disabled"),
    ],
    [
        Input("pinned-pilots-store", "data"),
        Input("active-jurisdiction-store", "data"),
        Input("pin-limit-message-store", "data"),
    ],
)
def sync_pinned_comparison_ui(pinned_pilots, active_jurisdiction, limit_message):
    pinned = sanitize_pinned_pilots(pinned_pilots)
    count = len(pinned)
    is_pinned = bool(isinstance(active_jurisdiction, str) and active_jurisdiction in pinned)

    if is_pinned:
        btn_children = [decorative_icon("bi bi-pin-angle-fill me-1"), "Unpin from Comparison"]
        btn_color = "outline-danger"
    else:
        btn_children = [decorative_icon("bi bi-pin-angle me-1"), "Pin for Comparison"]
        btn_color = "outline-primary"

    btn_disabled = not bool(isinstance(active_jurisdiction, str) and active_jurisdiction.strip())
    offcanvas_badge = f"{count} / {MAX_PINNED_PILOTS} pinned"
    tray_badge_text = f"{count} / {MAX_PINNED_PILOTS}"
    tray_badge_color = "primary" if count >= 2 else "secondary"

    safe_limit_msg = (
        limit_message if isinstance(limit_message, str) and limit_message.strip() else None
    )
    feedback_alert = (
        dbc.Alert(
            [decorative_icon("bi bi-exclamation-triangle-fill me-1"), safe_limit_msg],
            color="warning",
            className="py-1 px-2 mb-0 small",
        )
        if safe_limit_msg
        else None
    )
    tray_feedback = (
        dbc.Alert(
            [decorative_icon("bi bi-exclamation-triangle-fill me-1"), safe_limit_msg],
            color="warning",
            className="py-1 px-2 mt-2 mb-0 small",
        )
        if safe_limit_msg
        else None
    )

    compare_btn_children = [decorative_icon("bi bi-layout-split me-1"), f"Compare ({count})"]
    offcanvas_compare_btn_children = [
        decorative_icon("bi bi-layout-split me-1"),
        f"Compare ({count})",
    ]
    compare_disabled = count < 2
    clear_disabled = count == 0

    return (
        btn_children,
        btn_color,
        btn_disabled,
        offcanvas_badge,
        feedback_alert,
        tray_badge_text,
        tray_badge_color,
        build_comparison_tray_chips(pinned),
        tray_feedback,
        compare_btn_children,
        compare_disabled,
        clear_disabled,
        build_comparison_modal_body(pinned),
        offcanvas_compare_btn_children,
        compare_disabled,
    )


@app.callback(
    Output("comparison-modal", "is_open"),
    [
        Input("open-compare-modal-btn", "n_clicks"),
        Input("close-compare-modal-btn", "n_clicks"),
        Input("pinned-pilots-store", "data"),
        Input("offcanvas-compare-btn", "n_clicks"),
    ],
    [State("comparison-modal", "is_open")],
    prevent_initial_call=True,
)
def toggle_comparison_modal(
    open_clicks,
    close_clicks,
    pinned_pilots,
    offcanvas_open_clicks=None,
    is_open=None,
):
    if is_open is None and isinstance(offcanvas_open_clicks, bool):
        is_open = offcanvas_open_clicks
        offcanvas_open_clicks = None
    is_open = bool(is_open)

    trigger_id = _get_triggered_id()
    if not trigger_id:
        return is_open

    pinned = sanitize_pinned_pilots(pinned_pilots)
    if trigger_id == "open-compare-modal-btn" and open_clicks:
        return len(pinned) >= 2
    if trigger_id == "offcanvas-compare-btn" and offcanvas_open_clicks:
        return len(pinned) >= 2
    if trigger_id == "close-compare-modal-btn" and close_clicks:
        return False
    if trigger_id == "pinned-pilots-store" and len(pinned) < 2:
        return False
    return is_open


@app.callback(
    Output("offcanvas-details", "is_open", allow_duplicate=True),
    [Input("offcanvas-compare-btn", "n_clicks")],
    [State("pinned-pilots-store", "data")],
    prevent_initial_call=True,
)
def close_offcanvas_on_compare(n_clicks, pinned_pilots):
    if not n_clicks:
        return dash.no_update
    if len(sanitize_pinned_pilots(pinned_pilots)) >= 2:
        return False
    return dash.no_update


@app.callback(
    Output("copy-pilot-link-btn", "disabled"),
    [Input("active-jurisdiction-store", "data")],
)
def sync_copy_pilot_button_disabled(active_jurisdiction):
    return not bool(
        isinstance(active_jurisdiction, str)
        and active_jurisdiction.strip() in ALLOWED_JURISDICTIONS
    )


@app.callback(
    [
        Output("tabs", "active_tab"),
        Output("metric-toggle", "value", allow_duplicate=True),
        Output("status-filter", "value", allow_duplicate=True),
        Output("demo-filter", "value", allow_duplicate=True),
        Output("funding-filter", "value", allow_duplicate=True),
        Output("active-jurisdiction-store", "data", allow_duplicate=True),
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
        Output("pinned-pilots-store", "data", allow_duplicate=True),
        Output("comparison-modal", "is_open", allow_duplicate=True),
        Output("evaluated-only-filter", "value", allow_duplicate=True),
        Output("outcome-themes-filter", "value", allow_duplicate=True),
        Output("monthly-payment-filter", "value", allow_duplicate=True),
        Output("include-unspecified-amounts", "value", allow_duplicate=True),
        Output("cohort-size-filter", "value", allow_duplicate=True),
        Output("launch-year-filter", "value", allow_duplicate=True),
        Output("primary-view-toggle", "value", allow_duplicate=True),
        Output("partner-layer-selector", "value", allow_duplicate=True),
        Output("state-filter", "value", allow_duplicate=True),
        Output("preemption-filter", "value", allow_duplicate=True),
        Output("waiver-filter", "value", allow_duplicate=True),
    ],
    [Input("url", "search")],
    [
        State("tabs", "active_tab"),
        State("metric-toggle", "value"),
        State("status-filter", "value"),
        State("demo-filter", "value"),
        State("funding-filter", "value"),
        State("active-jurisdiction-store", "data"),
        State("offcanvas-details", "is_open"),
        State("pinned-pilots-store", "data"),
        State("comparison-modal", "is_open"),
        State("evaluated-only-filter", "value"),
        State("outcome-themes-filter", "value"),
        State("monthly-payment-filter", "value"),
        State("include-unspecified-amounts", "value"),
        State("cohort-size-filter", "value"),
        State("launch-year-filter", "value"),
        State("primary-view-toggle", "value"),
        State("partner-layer-selector", "value"),
        State("state-filter", "value"),
        State("preemption-filter", "value"),
        State("waiver-filter", "value"),
    ],
    prevent_initial_call="initial_duplicate",
)
def hydrate_state_from_url(
    search,
    current_tab=DEFAULT_TAB,
    current_metric=DEFAULT_METRIC,
    current_statuses=None,
    current_demos=None,
    current_funding=None,
    current_pilot=None,
    current_offcanvas_open=False,
    current_pinned=None,
    current_modal_open=False,
    current_evaluated_only=False,
    current_themes=None,
    current_payment_range=None,
    current_include_unspecified=True,
    current_cohort_range=None,
    current_launch_year_range=None,
    current_primary_view=DEFAULT_PRIMARY_VIEW,
    current_partner_layer=DEFAULT_PARTNER_LAYER,
    current_states=None,
    current_preemption=None,
    current_waiver=None,
):
    """Hydrate dashboard controls, drawer, and comparison modal from ``url.search``."""
    parsed = parse_url_state(search)

    cur_statuses = (
        list(ALL_STATUSES)
        if current_statuses is None
        else _order_by_reference(
            normalize_filter_values(current_statuses, ALLOWED_STATUSES), ALL_STATUSES
        )
    )
    cur_demos = _order_by_reference(
        normalize_filter_values(current_demos, ALLOWED_DEMOS), ALL_DEMOS
    )
    cur_funding = _order_by_reference(
        normalize_filter_values(current_funding, ALLOWED_FUNDING), ALL_FUNDING
    )
    cur_pilot = (
        current_pilot
        if isinstance(current_pilot, str) and current_pilot in ALLOWED_JURISDICTIONS
        else None
    )
    cur_pinned = sanitize_pinned_pilots(current_pinned, max_pins=MAX_PINNED_PILOTS)
    cur_evaluated = normalize_bool_flag(current_evaluated_only, default=False)
    cur_themes = _order_by_reference(
        normalize_filter_values(current_themes, ALLOWED_OUTCOME_THEMES),
        list(OUTCOME_THEMES),
    )
    cur_payment_range = normalize_numeric_range(
        current_payment_range,
        PAYMENT_RANGE_MIN,
        PAYMENT_RANGE_MAX,
    )
    cur_include_unspecified = normalize_bool_flag(current_include_unspecified, default=True)
    cur_cohort_range = normalize_numeric_range(
        current_cohort_range,
        COHORT_RANGE_MIN,
        COHORT_RANGE_MAX,
    )
    cur_launch_year_range = normalize_numeric_range(
        current_launch_year_range,
        LAUNCH_YEAR_MIN,
        LAUNCH_YEAR_MAX,
    )
    cur_primary_view = (
        current_primary_view
        if isinstance(current_primary_view, str) and current_primary_view in ALLOWED_PRIMARY_VIEWS
        else DEFAULT_PRIMARY_VIEW
    )
    cur_partner_layer = (
        current_partner_layer
        if isinstance(current_partner_layer, str)
        and current_partner_layer in ALLOWED_PARTNER_LAYERS
        else DEFAULT_PARTNER_LAYER
    )
    cur_states = _order_by_reference(
        normalize_filter_values(current_states, ALLOWED_STATES), ALL_STATES
    )
    cur_preemption = _order_by_reference(
        normalize_filter_values(current_preemption, ALLOWED_PREEMPTION_RISKS),
        ALL_PREEMPTION_RISKS,
    )
    cur_waiver = _order_by_reference(
        normalize_filter_values(current_waiver, ALLOWED_WAIVER_EXPOSURES),
        ALL_WAIVER_EXPOSURES,
    )

    target_funding = list(parsed["funding"])
    if parsed["donut"] and parsed["donut"] not in target_funding:
        target_funding = _order_by_reference([*target_funding, parsed["donut"]], ALL_FUNDING)

    next_tab = parsed["tab"] if parsed["tab"] != current_tab else dash.no_update
    next_metric = parsed["metric"] if parsed["metric"] != current_metric else dash.no_update
    next_statuses = parsed["statuses"] if parsed["statuses"] != cur_statuses else dash.no_update
    next_demos = parsed["demos"] if parsed["demos"] != cur_demos else dash.no_update
    next_funding = target_funding if target_funding != cur_funding else dash.no_update
    next_evaluated = (
        parsed["evaluated_only"] if parsed["evaluated_only"] != cur_evaluated else dash.no_update
    )
    next_themes = parsed["themes"] if parsed["themes"] != cur_themes else dash.no_update

    target_pilot = parsed["pilot"]
    if target_pilot:
        matching_rows = df[df["Jurisdiction"] == target_pilot]
        if not matching_rows.empty:
            next_pilot = target_pilot if target_pilot != cur_pilot else dash.no_update
            if parsed["primary_view"] == "cliff":
                next_offcanvas_open = False if current_offcanvas_open else dash.no_update
                next_offcanvas_content = dash.no_update
            else:
                next_offcanvas_open = True if not current_offcanvas_open else dash.no_update
                next_offcanvas_content = (
                    build_offcanvas_content(matching_rows.iloc[0])
                    if (target_pilot != cur_pilot or not current_offcanvas_open)
                    else dash.no_update
                )
        else:
            next_pilot = None if cur_pilot is not None else dash.no_update
            next_offcanvas_open = False if current_offcanvas_open else dash.no_update
            next_offcanvas_content = dash.no_update
    else:
        next_pilot = None if cur_pilot is not None else dash.no_update
        next_offcanvas_open = False if current_offcanvas_open else dash.no_update
        next_offcanvas_content = dash.no_update

    target_compare = parsed["compare"]
    next_pinned = target_compare if target_compare != cur_pinned else dash.no_update
    if len(target_compare) >= 2 and target_compare != cur_pinned:
        next_modal_open = True if not current_modal_open else dash.no_update
    elif len(target_compare) < 2 and current_modal_open:
        next_modal_open = False
    else:
        next_modal_open = dash.no_update

    next_payment_range = (
        parsed["payment_range"] if parsed["payment_range"] != cur_payment_range else dash.no_update
    )
    next_include_unspecified = (
        parsed["include_unspecified"]
        if parsed["include_unspecified"] != cur_include_unspecified
        else dash.no_update
    )
    next_cohort_range = (
        parsed["cohort_range"] if parsed["cohort_range"] != cur_cohort_range else dash.no_update
    )
    next_launch_year_range = (
        parsed["launch_year_range"]
        if parsed["launch_year_range"] != cur_launch_year_range
        else dash.no_update
    )
    next_primary_view = (
        parsed["primary_view"] if parsed["primary_view"] != cur_primary_view else dash.no_update
    )
    next_partner_layer = (
        parsed["partner_layer"] if parsed["partner_layer"] != cur_partner_layer else dash.no_update
    )
    next_states = parsed["states"] if parsed["states"] != cur_states else dash.no_update
    next_preemption = (
        parsed["preemption"] if parsed["preemption"] != cur_preemption else dash.no_update
    )
    next_waiver = parsed["waiver"] if parsed["waiver"] != cur_waiver else dash.no_update

    return (
        next_tab,
        next_metric,
        next_statuses,
        next_demos,
        next_funding,
        next_pilot,
        next_offcanvas_open,
        next_offcanvas_content,
        next_pinned,
        next_modal_open,
        next_evaluated,
        next_themes,
        next_payment_range,
        next_include_unspecified,
        next_cohort_range,
        next_launch_year_range,
        next_primary_view,
        next_partner_layer,
        next_states,
        next_preemption,
        next_waiver,
    )


@app.callback(
    Output("cliff-pilot-preset", "value", allow_duplicate=True),
    [Input("url", "search")],
    [State("cliff-pilot-preset", "value")],
    prevent_initial_call="initial_duplicate",
)
def hydrate_cliff_preset_from_url(search, current_preset=CLIFF_DEFAULT_PILOT):
    """Hydrate the Benefits Cliff Simulator pilot preset when ``view=cliff`` and ``pilot=`` are in the URL."""
    parsed = parse_url_state(search)
    if parsed["primary_view"] != "cliff":
        return dash.no_update
    target_pilot = parsed["pilot"]
    if target_pilot and target_pilot != current_preset:
        return target_pilot
    return dash.no_update


@app.callback(
    Output("url", "search"),
    [
        Input("tabs", "active_tab"),
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("active-jurisdiction-store", "data"),
        Input("offcanvas-details", "is_open"),
        Input("pinned-pilots-store", "data"),
        Input("evaluated-only-filter", "value"),
        Input("outcome-themes-filter", "value"),
        Input("monthly-payment-filter", "value"),
        Input("include-unspecified-amounts", "value"),
        Input("cohort-size-filter", "value"),
        Input("launch-year-filter", "value"),
        Input("primary-view-toggle", "value"),
        Input("partner-layer-selector", "value"),
        Input("cliff-pilot-preset", "value"),
        Input("state-filter", "value"),
        Input("preemption-filter", "value"),
        Input("waiver-filter", "value"),
    ],
    [State("url", "search")],
    prevent_initial_call=True,
)
def sync_state_to_url(
    active_tab,
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding,
    active_jurisdiction,
    offcanvas_is_open,
    pinned_pilots,
    evaluated_only=False,
    selected_themes=None,
    payment_range=None,
    include_unspecified=True,
    cohort_range=None,
    launch_year_range=None,
    primary_view=DEFAULT_PRIMARY_VIEW,
    partner_layer=DEFAULT_PARTNER_LAYER,
    cliff_pilot=None,
    selected_states=None,
    selected_preemption=None,
    selected_waiver=None,
    current_search="",
):
    """Serialize non-default dashboard state to ``url.search`` without callback loops."""
    if primary_view == "cliff":
        effective_pilot = (
            cliff_pilot
            if isinstance(cliff_pilot, str) and cliff_pilot in ALLOWED_JURISDICTIONS
            else (active_jurisdiction if offcanvas_is_open else None)
        )
    else:
        effective_pilot = active_jurisdiction if offcanvas_is_open else None

    next_search = serialize_url_state(
        tab=active_tab,
        metric=selected_metric,
        statuses=selected_statuses,
        demos=selected_demos,
        funding=selected_funding,
        donut=donut_funding,
        pilot=effective_pilot,
        compare=pinned_pilots,
        evaluated_only=evaluated_only,
        themes=selected_themes,
        payment_range=payment_range,
        include_unspecified=include_unspecified,
        cohort_range=cohort_range,
        launch_year_range=launch_year_range,
        primary_view=primary_view,
        partner_layer=partner_layer,
        states=selected_states,
        preemption=selected_preemption,
        waiver=selected_waiver,
    )
    if (current_search or "") == next_search:
        return dash.no_update
    return next_search


app.clientside_callback(
    ClientsideFunction(namespace="gbiUrl", function_name="copyViewLink"),
    [
        Output("copy-view-link-btn", "children"),
        Output("dashboard-status-live", "children", allow_duplicate=True),
    ],
    [
        Input("copy-view-link-btn", "n_clicks"),
        Input("url", "search"),
    ],
    prevent_initial_call=True,
)


app.clientside_callback(
    ClientsideFunction(namespace="gbiUrl", function_name="copyPilotLink"),
    [
        Output("copy-pilot-link-btn", "children"),
        Output("copy-pilot-link-feedback", "children"),
        Output("dashboard-status-live", "children", allow_duplicate=True),
    ],
    [
        Input("copy-pilot-link-btn", "n_clicks"),
        Input("active-jurisdiction-store", "data"),
        Input("offcanvas-details", "is_open"),
        Input("url", "search"),
    ],
    prevent_initial_call=True,
)


app.clientside_callback(
    ClientsideFunction(namespace="gbiUrl", function_name="copyComparisonLink"),
    [
        Output("copy-comparison-link-btn", "children"),
        Output("copy-comparison-link-feedback", "children"),
        Output("comparison-status-live", "children", allow_duplicate=True),
    ],
    [
        Input("copy-comparison-link-btn", "n_clicks"),
        Input("pinned-pilots-store", "data"),
        Input("comparison-modal", "is_open"),
        Input("url", "search"),
    ],
    prevent_initial_call=True,
)


@app.callback(
    [
        Output("tray-export-brief-btn", "disabled"),
        Output("export-comparison-md-btn", "disabled"),
        Output("export-comparison-csv-btn", "disabled"),
    ],
    [Input("pinned-pilots-store", "data")],
)
def sync_export_buttons_disabled(pinned_pilots):
    disabled = len(sanitize_pinned_pilots(pinned_pilots)) < 2
    return disabled, disabled, disabled


@app.callback(
    Output("download-comparison-md", "data"),
    [
        Input("export-comparison-md-btn", "n_clicks"),
        Input("tray-export-brief-btn", "n_clicks"),
    ],
    [State("pinned-pilots-store", "data")],
    prevent_initial_call=True,
)
def download_comparison_markdown(modal_clicks, tray_clicks, pinned_pilots):
    if not modal_clicks and not tray_clicks:
        return dash.no_update
    pinned = sanitize_pinned_pilots(pinned_pilots)
    if len(pinned) < 2:
        return dash.no_update
    markdown_text = build_cited_comparison_markdown(pinned)
    if not markdown_text:
        return dash.no_update
    return dcc.send_string(markdown_text, "gbi_cited_comparison_brief.md")


@app.callback(
    Output("download-comparison-csv", "data"),
    [Input("export-comparison-csv-btn", "n_clicks")],
    [State("pinned-pilots-store", "data")],
    prevent_initial_call=True,
)
def download_comparison_csv(n_clicks, pinned_pilots):
    if not n_clicks:
        return dash.no_update
    pinned = sanitize_pinned_pilots(pinned_pilots)
    if len(pinned) < 2:
        return dash.no_update
    csv_text = build_cited_comparison_csv(pinned)
    if not csv_text:
        return dash.no_update
    return dcc.send_string(csv_text, "gbi_cited_comparison.csv")


@app.callback(
    Output("download-directory-full-csv", "data"),
    [Input("download-full-csv-btn", "n_clicks")],
    [State("shared-filter-store", "data")],
    prevent_initial_call=True,
)
def download_full_directory_csv(n_clicks, filter_state):
    if not n_clicks:
        return dash.no_update
    filters = _unpack_shared_filter_state(filter_state)
    filtered_df = filter_dataframe(
        filters["statuses"],
        filters["demos"],
        filters["funding"],
        filters["donut_funding"],
        payment_range=filters["payment_range"],
        include_unspecified=filters["include_unspecified"],
        cohort_range=filters["cohort_range"],
        launch_year_range=filters["launch_year_range"],
        evaluated_only=filters["evaluated_only"],
        selected_themes=filters["outcome_themes"],
        selected_states=filters["states"],
        selected_preemption=filters["preemption"],
        selected_waiver=filters["waiver"],
    )
    csv_text = _dataframe_to_csv_string(filtered_df, FULL_EXPORT_COLUMNS)
    return dcc.send_string(csv_text, "gbi_full_cited_directory_34cols.csv")


@app.callback(
    [
        Output("budget-est-cohort", "value"),
        Output("budget-est-payment", "value"),
        Output("budget-est-duration", "value"),
        Output("budget-est-overhead", "value"),
    ],
    [Input("active-jurisdiction-store", "data")],
)
def sync_budget_estimator_defaults(active_jurisdiction):
    return get_estimator_defaults_for_pilot(active_jurisdiction)


@app.callback(
    [
        Output("budget-estimator-results", "children"),
        Output("budget-summary-text-store", "data"),
        Output("copy-budget-summary-btn", "disabled"),
    ],
    [
        Input("budget-est-cohort", "value"),
        Input("budget-est-payment", "value"),
        Input("budget-est-duration", "value"),
        Input("budget-est-overhead", "value"),
        Input("active-jurisdiction-store", "data"),
    ],
)
def update_budget_estimator(cohort, monthly_payment, duration_months, overhead_pct, jurisdiction):
    estimate = calculate_budget_estimate(
        cohort,
        monthly_payment,
        duration_months,
        overhead_pct,
        jurisdiction=jurisdiction,
    )
    return (
        build_budget_estimator_results(estimate),
        estimate["summary_text"],
        not estimate["is_valid"],
    )


app.clientside_callback(
    ClientsideFunction(namespace="gbiUrl", function_name="copyBudgetSummary"),
    [
        Output("copy-budget-summary-btn", "children"),
        Output("copy-budget-summary-feedback", "children"),
        Output("dashboard-status-live", "children", allow_duplicate=True),
    ],
    [
        Input("copy-budget-summary-btn", "n_clicks"),
        Input("budget-summary-text-store", "data"),
        Input("offcanvas-details", "is_open"),
    ],
    prevent_initial_call=True,
)


def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == "__main__":
    app.run(debug=is_debug_enabled())
