"""Shared schema constants and pure validation helpers for GBI dataset scripts."""

from __future__ import annotations

import datetime as dt
import math
import re
from typing import Any
from urllib.parse import urlparse

ALLOWED_STATUSES: set[str] = {
    "Active Pilot",
    "Completed",
    "Banned / Blocked",
    "Target Opportunity",
}

ALLOWED_FUNDING_CATEGORIES: set[str] = {
    "Public / Private Mix",
    "Public ARPA",
    "Public Municipal",
    "Private Philanthropy",
    "Pending / Seeking Funds",
}

ALLOWED_LINK_STATUSES: set[str] = {
    "verified",
    "archived",
    "waf_protected",
    "unverified",
}

PREEMPTION_RISK_TIERS: tuple[str, ...] = (
    "None",
    "Moderate Scrutiny",
    "Enjoined / Preempted",
)
ALLOWED_PREEMPTION_RISKS: set[str] = set(PREEMPTION_RISK_TIERS)

WAIVER_EXPOSURE_TIERS: tuple[str, ...] = (
    "None",
    "Moderate",
    "Elevated",
)
ALLOWED_WAIVER_EXPOSURES: set[str] = set(WAIVER_EXPOSURE_TIERS)

US_STATE_RE = re.compile(r"^[A-Z]{2}$")
JURISDICTION_STATE_RE = re.compile(r",\s*([A-Z]{2})\b")

REQUIRED_FIELDS: set[str] = {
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
}

CSV_COLUMNS: list[str] = [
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
]

REQUIRED_NON_EMPTY_FIELDS: tuple[str, ...] = (
    "Jurisdiction",
    "State",
    "Funding_Detail",
    "Demographic",
    "Intake_Partner",
    "Disbursement_Partner",
    "Vendor_Rationale",
    "Disbursement_Monthly",
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Preemption_Risk",
    "Waiver_Exposure",
    "Rationale",
    "Last_Verified_Date",
    "Source_URL",
    "Source_Link_Status",
)

ISO_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MATH_TERM_RE = re.compile(r"^\s*([+-])?\s*[^()=]+?\(\s*([+-]?\d+)\s*\)\s*$")


def is_finite_number(value: Any) -> bool:
    """Return True if value is a finite int or float (excluding bool)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def check_url(url: str, *, allow_root: bool) -> str | None:
    """Validate an http(s) URL with a dotted host and optional non-root path requirement.

    Returns a reason code ('invalid_url', 'root_url') or None if valid.
    """
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or "." not in parsed.netloc:
        return "invalid_url"
    if not allow_root and not parsed.path.strip("/"):
        return "root_url"
    return None


def parse_iso_date(value: str) -> tuple[dt.date | None, str | None]:
    """Parse a YYYY-MM-DD calendar date.

    Returns (date, None) on success or (None, reason_code) where reason_code is
    'invalid_format' or 'invalid_calendar_date'.
    """
    if not ISO_DATE_RE.match(value):
        return None, "invalid_format"
    try:
        return dt.date.fromisoformat(value), None
    except ValueError:
        return None, "invalid_calendar_date"


def check_math_expression(
    expr: str,
    expected_total: int,
    *,
    require_base_100: bool = False,
) -> list[str]:
    """Validate a signed '<Label> (<int>) +/- ... = <int>' arithmetic expression.

    Returns a list of unprefixed error reason strings (empty if valid).
    """
    errors: list[str] = []
    if "=" not in expr:
        return [f"missing '=' separator: {expr!r}"]

    parts = expr.split("=")
    if len(parts) != 2:
        return [f"must contain exactly one '=': {expr!r}"]

    lhs, rhs_raw = parts[0].strip(), parts[1].strip()
    if not re.fullmatch(r"[+-]?\d+", rhs_raw):
        return [f"right-hand side must be an integer, got {rhs_raw!r}"]

    rhs_val = int(rhs_raw)
    if rhs_val != expected_total:
        errors.append(
            f"right-hand side ({rhs_val}) does not match expected score ({expected_total})"
        )

    # Split LHS into signed terms at ' + ' or ' - ' boundaries outside parentheses.
    tokens: list[tuple[str | None, str]] = []
    current_op: str | None = None
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(lhs):
        ch = lhs[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and i + 2 < len(lhs) and lhs[i : i + 3] in {" + ", " - "}:
            tokens.append((current_op, "".join(buf).strip()))
            current_op = lhs[i + 1]
            buf = []
            i += 3
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append((current_op, "".join(buf).strip()))

    if not tokens:
        errors.append(f"has no arithmetic terms: {expr!r}")
        return errors

    running_total = 0
    for idx, (op, term_text) in enumerate(tokens):
        match = MATH_TERM_RE.match(term_text)
        if not match:
            errors.append(f"term {term_text!r} does not match '<Label> (<int>)' format")
            return errors
        val = int(match.group(2))

        if idx == 0:
            if require_base_100 and (not term_text.startswith("Base") or val != 100):
                errors.append(f"must start with 'Base (100)', got {term_text!r}")
                return errors
            running_total = val
        elif op == "+":
            if val < 0:
                errors.append(f"has '+' operator with negative value ({val}) in {term_text!r}")
                return errors
            running_total += val
        elif op == "-":
            if val > 0:
                errors.append(f"has '-' operator with positive value (+{val}) in {term_text!r}")
                return errors
            # Convention in dataset: '- Label (-N)' subtracts N (so adding signed val == subtracting abs(val)).
            running_total += val
        else:
            errors.append(f"has unexpected operator {op!r} before {term_text!r}")
            return errors

    if running_total != expected_total:
        errors.append(f"evaluates to {running_total}, expected {expected_total} ({expr!r})")

    return errors


def check_disbursement_bounds(disbursement: Any, amt_min: Any, amt_max: Any) -> list[str]:
    """Validate Monthly_Amount_Min and Monthly_Amount_Max against Disbursement_Monthly.

    Returns a list of reason codes from:
    'tbd_bounds_present', 'invalid_min', 'invalid_max', 'min_exceeds_max'.
    """
    if isinstance(disbursement, str) and disbursement.strip().upper() == "TBD":
        if amt_min is not None or amt_max is not None:
            return ["tbd_bounds_present"]
        return []

    reasons: list[str] = []
    if not is_finite_number(amt_min) or amt_min <= 0:
        reasons.append("invalid_min")
    if not is_finite_number(amt_max) or amt_max <= 0:
        reasons.append("invalid_max")
    if is_finite_number(amt_min) and is_finite_number(amt_max) and amt_min > amt_max:
        reasons.append("min_exceeds_max")
    return reasons


def compute_opportunity_score(viability_score: int, need_index: int) -> float:
    """Compute the weighted Opportunity_Score from Viability_Score and Need_Index."""
    return round((viability_score * 0.6) + (need_index * 0.4), 1)


def extract_state_from_jurisdiction(jurisdiction: str) -> str | None:
    """Extract the 2-letter uppercase US state code from a Jurisdiction label."""
    if not isinstance(jurisdiction, str):
        return None
    match = JURISDICTION_STATE_RE.search(jurisdiction)
    return match.group(1) if match else None


def parse_viability_penalties(viability_math: str) -> tuple[int, int]:
    """Deterministically extract ``(preemption_penalty, waiver_penalty)`` from ``Viability_Math``.

    Returns non-positive integers (0 when no penalty term is present).
    """
    if not isinstance(viability_math, str) or "=" not in viability_math:
        return 0, 0
    lhs = viability_math.split("=", 1)[0].strip()

    tokens: list[str] = []
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(lhs):
        ch = lhs[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and i + 2 < len(lhs) and lhs[i : i + 3] in {" + ", " - "}:
            tokens.append("".join(buf).strip())
            buf = []
            i += 3
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append("".join(buf).strip())

    preemption_penalty = 0
    waiver_penalty = 0
    term_re = re.compile(r"^\s*([+-])?\s*([^()=]+?)\(\s*([+-]?\d+)\s*\)\s*$")
    for token in tokens:
        match = term_re.match(token)
        if not match:
            continue
        label_lower = match.group(2).strip().lower()
        val = int(match.group(3))
        if any(
            kw in label_lower
            for kw in (
                "preemption",
                "state scrutiny",
                "state opposition",
                "injunction",
            )
        ):
            preemption_penalty = val
        elif "waiver" in label_lower:
            waiver_penalty = val

    return preemption_penalty, waiver_penalty


def classify_preemption_risk(preemption_penalty: int) -> str:
    """Classify a non-positive preemption penalty into one of the three canonical risk tiers."""
    if preemption_penalty == 0:
        return "None"
    if preemption_penalty >= -20:
        return "Moderate Scrutiny"
    return "Enjoined / Preempted"


def classify_waiver_exposure(waiver_penalty: int) -> str:
    """Classify a non-positive waiver penalty into one of the three canonical exposure tiers."""
    if waiver_penalty == 0:
        return "None"
    if waiver_penalty >= -12:
        return "Moderate"
    return "Elevated"
