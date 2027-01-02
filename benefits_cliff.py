"""Offline household benefits cliff simulator engine and WCAG AA visualization builders.

Models monthly net household resources across earned income ($0 to $6,000/mo) and
public benefit phase-outs for SNAP, Medicaid, TANF, and EITC under both Stipend Waived
and Stipend Counted rules using packaged federal and state policy parameters in
``data/benefit_rules.json`` with zero external runtime API dependencies.
"""

from __future__ import annotations

import json
import math
import re
from functools import lru_cache
from pathlib import Path
from typing import Any

import dash_bootstrap_components as dbc
import pandas as pd
import plotly.graph_objects as go
from dash import html

from theme_tokens import ACCESSIBLE_CHART_PALETTE, SURFACE_COLORS, UI_COLORS

BENEFIT_RULES_PATH = Path(__file__).resolve().parent / "data" / "benefit_rules.json"

DEFAULT_STATE = "MI"
DEFAULT_HOUSEHOLD_SIZE = 3
DEFAULT_EARNED_INCOME = 2200
DEFAULT_STIPEND = 500
MIN_HOUSEHOLD_SIZE = 1
MAX_HOUSEHOLD_SIZE = 6
MIN_EARNED_INCOME = 0
MAX_EARNED_INCOME = 6000
EARNED_INCOME_STEP = 100
MIN_STIPEND = 0
MAX_STIPEND = 1500

ALLOWED_RULE_MODES = frozenset({"compare", "waived", "counted"})
DEFAULT_RULE_MODE = "compare"

HOUSEHOLD_COMPOSITIONS: dict[int, tuple[int, int, str]] = {
    1: (1, 0, "1 (Single Adult)"),
    2: (1, 1, "2 (1 Adult, 1 Child)"),
    3: (1, 2, "3 (1 Adult, 2 Children)"),
    4: (2, 2, "4 (2 Adults, 2 Children)"),
    5: (2, 3, "5 (2 Adults, 3 Children)"),
    6: (2, 4, "6 (2 Adults, 4 Children)"),
}

HOUSEHOLD_SIZE_OPTIONS: list[dict[str, Any]] = [
    {"label": label, "value": size} for size, (_, _, label) in HOUSEHOLD_COMPOSITIONS.items()
]

_STATE_CODE_RE = re.compile(r",\s*([A-Z]{2})\b")

_DEMOGRAPHIC_HOUSEHOLD_SIZE: dict[str, int] = {
    "Maternal Health": 3,
    "Families / Parents": 3,
    "Families / ALICE": 4,
    "General Low-Income": 2,
    "Youth / Foster": 1,
    "Formerly Incarcerated": 1,
    "Unhoused / At-Risk": 1,
}


@lru_cache(maxsize=1)
def load_benefit_rules(path: Path = BENEFIT_RULES_PATH) -> dict[str, Any]:
    """Load packaged offline federal and state benefit rules JSON."""
    with Path(path).open(encoding="utf-8") as fh:
        return json.load(fh)


def get_state_options(rules: dict[str, Any] | None = None) -> list[dict[str, str]]:
    """Return sorted dropdown options for all jurisdictions in ``benefit_rules.json``."""
    data = load_benefit_rules() if rules is None else rules
    states = data.get("states", {})
    return sorted(
        [{"label": f"{cfg['name']} ({code})", "value": code} for code, cfg in states.items()],
        key=lambda opt: opt["label"],
    )


def normalize_state_code(state_code: Any, rules: dict[str, Any] | None = None) -> str:
    """Validate a 2-letter state code against packaged rules, defaulting to ``MI``."""
    data = load_benefit_rules() if rules is None else rules
    states = data.get("states", {})
    if isinstance(state_code, str):
        cleaned = state_code.strip().upper()
        if cleaned in states:
            return cleaned
    return DEFAULT_STATE


def normalize_household_size(household_size: Any) -> int:
    """Clamp household size safely to [1, 6]."""
    try:
        size = round(float(household_size))
    except (TypeError, ValueError):
        return DEFAULT_HOUSEHOLD_SIZE
    return max(MIN_HOUSEHOLD_SIZE, min(MAX_HOUSEHOLD_SIZE, int(size)))


def normalize_earned_income(earned_income: Any) -> int:
    """Clamp monthly earned income safely to [$0, $6,000]."""
    try:
        val = float(earned_income)
        if not math.isfinite(val):
            return DEFAULT_EARNED_INCOME
    except (TypeError, ValueError):
        return DEFAULT_EARNED_INCOME
    return max(MIN_EARNED_INCOME, min(MAX_EARNED_INCOME, round(val)))


def normalize_stipend(stipend: Any) -> int:
    """Clamp monthly cash stipend safely to [$0, $1,500]."""
    if stipend is None or stipend == "":
        return 0
    try:
        val = float(stipend)
        if not math.isfinite(val):
            return DEFAULT_STIPEND
    except (TypeError, ValueError):
        return DEFAULT_STIPEND
    return max(MIN_STIPEND, min(MAX_STIPEND, round(val)))


def normalize_rule_mode(rule_mode: Any) -> str:
    """Validate rule comparison mode."""
    if isinstance(rule_mode, str) and rule_mode in ALLOWED_RULE_MODES:
        return rule_mode
    return DEFAULT_RULE_MODE


def get_household_composition(household_size: int) -> tuple[int, int]:
    """Return ``(adults, children)`` for household sizes 1 through 6."""
    size = normalize_household_size(household_size)
    adults, children, _ = HOUSEHOLD_COMPOSITIONS[size]
    return adults, children


def extract_state_from_jurisdiction(jurisdiction: Any, rules: dict[str, Any] | None = None) -> str:
    """Extract a validated 2-letter state code from a pilot jurisdiction string."""
    if isinstance(jurisdiction, str):
        match = _STATE_CODE_RE.search(jurisdiction)
        if match:
            return normalize_state_code(match.group(1), rules=rules)
    return DEFAULT_STATE


def infer_household_size(demographic: Any) -> int:
    """Infer a default household size (1 to 6) from a pilot ``Demographic`` category."""
    if not isinstance(demographic, str) or not demographic.strip():
        return DEFAULT_HOUSEHOLD_SIZE
    cleaned = demographic.strip()
    if cleaned in _DEMOGRAPHIC_HOUSEHOLD_SIZE:
        return _DEMOGRAPHIC_HOUSEHOLD_SIZE[cleaned]
    lowered = cleaned.lower()
    if "maternal" in lowered or "parent" in lowered or "family" in lowered or "families" in lowered:
        return 3
    if (
        "youth" in lowered
        or "foster" in lowered
        or "unhoused" in lowered
        or "incarcerated" in lowered
    ):
        return 1
    return 2


def extract_pilot_stipend(min_amount: Any, max_amount: Any) -> tuple[int, bool]:
    """Return ``(monthly_stipend, used_default)`` from a pilot's numeric stipend bounds.

    For pilots without numeric ``Monthly_Amount_Min`` / ``Monthly_Amount_Max`` values
    (e.g. Durham, NC and Richmond, VA), defaults cleanly to $500/mo and returns
    ``used_default=True``.
    """
    vals: list[float] = []
    for raw in (min_amount, max_amount):
        if raw is None or pd.isna(raw):
            continue
        try:
            num = float(raw)
        except (TypeError, ValueError):
            continue
        if math.isfinite(num) and num > 0:
            vals.append(num)
    if not vals:
        return DEFAULT_STIPEND, True
    avg = sum(vals) / len(vals)
    clamped = max(MIN_STIPEND, min(MAX_STIPEND, round(avg)))
    return int(clamped), False


def get_monthly_fpl(
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> float:
    """Compute 100% Federal Poverty Level monthly threshold for a state and household size."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    st = normalize_state_code(state_code, rules=data)
    region = data["states"][st].get("fpl_region", "contiguous_48")
    fpl_cfg = data["federal_poverty_level"][region]
    annual_fpl = (
        fpl_cfg["base_1_person_annual"] + (size - 1) * fpl_cfg["per_additional_person_annual"]
    )
    return annual_fpl / 12.0


def calculate_snap(
    earned_income: float,
    counted_unearned: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> float:
    """Calculate estimated monthly SNAP benefit under federal + state BBCE rules."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    st = normalize_state_code(state_code, rules=data)
    snap_cfg = data["snap"]
    state_cfg = data["states"][st]

    earned = max(0.0, float(earned_income))
    unearned = max(0.0, float(counted_unearned))
    gross_income = earned + unearned
    monthly_fpl = get_monthly_fpl(size, st, rules=data)

    gross_limit_pct = state_cfg.get("snap_gross_fpl_pct", snap_cfg["default_gross_income_fpl_pct"])
    gross_limit = monthly_fpl * (gross_limit_pct / 100.0)
    if gross_income > gross_limit:
        return 0.0

    size_key = str(size)
    earned_deduction = earned * snap_cfg["earned_income_deduction_rate"]
    std_deduction = snap_cfg["standard_deduction_monthly"][size_key]
    shelter_deduction = snap_cfg["shelter_deduction_assumed_monthly"][size_key]

    net_income = max(0.0, gross_income - earned_deduction - std_deduction - shelter_deduction)
    net_limit = monthly_fpl * (snap_cfg["net_income_fpl_pct"] / 100.0)
    if net_income > net_limit:
        return 0.0

    max_allotment = snap_cfg["max_monthly_allotment"][size_key]
    benefit = max_allotment - snap_cfg["benefit_reduction_rate"] * net_income
    if benefit <= 0:
        return 0.0
    if size <= 2 and benefit < snap_cfg["min_monthly_benefit_1_2"]:
        return float(snap_cfg["min_monthly_benefit_1_2"])
    return round(benefit, 2)


def calculate_medicaid(
    earned_income: float,
    counted_unearned: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> float:
    """Calculate estimated monthly actuarial value of Medicaid / CHIP coverage."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    st = normalize_state_code(state_code, rules=data)
    med_cfg = data["medicaid"]
    state_cfg = data["states"][st]

    adults, children = get_household_composition(size)
    magi_income = max(0.0, float(earned_income)) + max(0.0, float(counted_unearned))
    monthly_fpl = get_monthly_fpl(size, st, rules=data)

    adult_limit = monthly_fpl * (state_cfg["medicaid_adult_fpl_pct"] / 100.0)
    child_limit = monthly_fpl * (
        state_cfg.get("medicaid_child_fpl_pct", med_cfg["default_child_chip_fpl_pct"]) / 100.0
    )

    total_value = 0.0
    if magi_income <= adult_limit:
        total_value += adults * med_cfg["estimated_monthly_value_adult"]
    if children > 0 and magi_income <= child_limit:
        total_value += children * med_cfg["estimated_monthly_value_child"]
    return round(total_value, 2)


def calculate_tanf(
    earned_income: float,
    counted_unearned: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> float:
    """Calculate estimated monthly TANF cash assistance for families with children."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    _adults, children = get_household_composition(size)
    if children == 0:
        return 0.0

    st = normalize_state_code(state_code, rules=data)
    tanf_cfg = data["tanf"]
    state_cfg = data["states"][st]

    scale = tanf_cfg["size_scale_factors"][str(size)]
    max_grant = state_cfg["tanf_max_grant_3"] * scale

    earned = max(0.0, float(earned_income))
    unearned = max(0.0, float(counted_unearned))
    flat_disregard = state_cfg["tanf_earned_disregard_flat"]
    pct_disregard = state_cfg["tanf_earned_disregard_pct"]

    countable_earned = max(0.0, earned - flat_disregard) * (1.0 - pct_disregard)
    countable_unearned = unearned * tanf_cfg["unearned_income_reduction_rate"]
    benefit = max_grant - countable_earned - countable_unearned
    return round(max(0.0, benefit), 2)


def calculate_eitc(
    earned_income: float,
    counted_unearned: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> float:
    """Calculate estimated monthly equivalent of Federal + State EITC."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    _, children = get_household_composition(size)
    st = normalize_state_code(state_code, rules=data)
    state_cfg = data["states"][st]

    earned_annual = max(0.0, float(earned_income)) * 12.0
    if earned_annual <= 0:
        return 0.0

    # AGI includes countable unearned income if stipend is treated as taxable/countable
    agi_annual = earned_annual + max(0.0, float(counted_unearned)) * 12.0
    child_key = str(min(children, 3))
    eitc_cfg = data["eitc"]["by_children"][child_key]

    phase_in_credit = min(eitc_cfg["max_credit_annual"], earned_annual * eitc_cfg["phase_in_rate"])
    phase_out_basis = max(earned_annual, agi_annual)
    if phase_out_basis > eitc_cfg["phase_out_start_annual"]:
        reduction = (phase_out_basis - eitc_cfg["phase_out_start_annual"]) * eitc_cfg[
            "phase_out_rate"
        ]
        fed_annual = max(0.0, phase_in_credit - reduction)
    else:
        fed_annual = phase_in_credit

    state_match = state_cfg.get("state_eitc_pct_of_federal", 0.0)
    total_annual = fed_annual * (1.0 + state_match)
    return round(total_annual / 12.0, 2)


def _compute_benefits_bundle(
    earned_income: float,
    counted_unearned: float,
    household_size: int,
    state_code: str,
    rules: dict[str, Any],
) -> dict[str, float]:
    snap = calculate_snap(earned_income, counted_unearned, household_size, state_code, rules=rules)
    medicaid = calculate_medicaid(
        earned_income, counted_unearned, household_size, state_code, rules=rules
    )
    tanf = calculate_tanf(earned_income, counted_unearned, household_size, state_code, rules=rules)
    eitc = calculate_eitc(earned_income, counted_unearned, household_size, state_code, rules=rules)
    total_benefits = round(snap + medicaid + tanf + eitc, 2)
    return {
        "snap": snap,
        "medicaid": medicaid,
        "tanf": tanf,
        "eitc": eitc,
        "total_benefits": total_benefits,
    }


def calculate_household_snapshot(
    earned_income: float,
    stipend: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute baseline, stipend-counted, and stipend-waived household resources at one income point."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    st = normalize_state_code(state_code, rules=data)
    earned = float(normalize_earned_income(earned_income))
    cash_stipend = float(normalize_stipend(stipend))

    baseline_b = _compute_benefits_bundle(earned, 0.0, size, st, data)
    counted_b = _compute_benefits_bundle(earned, cash_stipend, size, st, data)
    # When stipend is waived, benefit eligibility ignores the cash stipend
    waived_b = dict(baseline_b)

    baseline_total = round(earned + baseline_b["total_benefits"], 2)
    counted_total = round(earned + cash_stipend + counted_b["total_benefits"], 2)
    waived_total = round(earned + cash_stipend + waived_b["total_benefits"], 2)

    counted_net_gain = round(counted_total - baseline_total, 2)
    waived_net_gain = round(waived_total - baseline_total, 2)
    waiver_savings = round(waived_total - counted_total, 2)

    return {
        "state_code": st,
        "state_name": data["states"][st]["name"],
        "household_size": size,
        "earned_income": earned,
        "stipend": cash_stipend,
        "baseline": {**baseline_b, "stipend": 0.0, "total_resources": baseline_total},
        "counted": {
            **counted_b,
            "stipend": cash_stipend,
            "total_resources": counted_total,
            "net_gain": counted_net_gain,
        },
        "waived": {
            **waived_b,
            "stipend": cash_stipend,
            "total_resources": waived_total,
            "net_gain": waived_net_gain,
        },
        "waiver_savings": waiver_savings,
        "benefit_loss_from_stipend": round(
            baseline_b["total_benefits"] - counted_b["total_benefits"], 2
        ),
    }


def simulate_income_curve(
    stipend: float,
    household_size: int,
    state_code: str = DEFAULT_STATE,
    min_income: int = MIN_EARNED_INCOME,
    max_income: int = MAX_EARNED_INCOME,
    step: int = EARNED_INCOME_STEP,
    rules: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Sweep monthly earned income and identify benefits cliffs where marginal benefit loss > 50%."""
    data = load_benefit_rules() if rules is None else rules
    size = normalize_household_size(household_size)
    st = normalize_state_code(state_code, rules=data)
    cash_stipend = float(normalize_stipend(stipend))

    points: list[dict[str, Any]] = []
    for inc in range(int(min_income), int(max_income) + 1, int(step)):
        snap = calculate_household_snapshot(inc, cash_stipend, size, st, rules=data)
        points.append(snap)

    cliffs_counted: list[dict[str, Any]] = []
    cliffs_waived: list[dict[str, Any]] = []

    for idx in range(1, len(points)):
        prev = points[idx - 1]
        curr = points[idx]
        delta_inc = curr["earned_income"] - prev["earned_income"]
        if delta_inc <= 0:
            continue

        for mode_key, target_list in (("counted", cliffs_counted), ("waived", cliffs_waived)):
            prev_ben = prev[mode_key]["total_benefits"]
            curr_ben = curr[mode_key]["total_benefits"]
            ben_loss = prev_ben - curr_ben
            marginal_loss_pct = (ben_loss / delta_inc) * 100.0
            if marginal_loss_pct > 50.0:
                programs_lost: list[str] = []
                for prog, label in (
                    ("snap", "SNAP"),
                    ("medicaid", "Medicaid"),
                    ("tanf", "TANF"),
                    ("eitc", "EITC"),
                ):
                    if prev[mode_key][prog] - curr[mode_key][prog] >= 10.0:
                        programs_lost.append(label)
                target_list.append(
                    {
                        "earned_income": curr["earned_income"],
                        "total_resources": curr[mode_key]["total_resources"],
                        "benefit_loss": round(ben_loss, 2),
                        "marginal_loss_pct": round(marginal_loss_pct, 1),
                        "programs": programs_lost or ["Benefits"],
                        "waiver_gap": curr["waiver_savings"],
                    }
                )

    return {
        "state_code": st,
        "state_name": data["states"][st]["name"],
        "household_size": size,
        "stipend": cash_stipend,
        "points": points,
        "cliffs_counted": cliffs_counted,
        "cliffs_waived": cliffs_waived,
    }


def _hex_to_rgba(hex_color: str, alpha: float) -> str:
    cleaned = hex_color.lstrip("#")
    r, g, b = int(cleaned[0:2], 16), int(cleaned[2:4], 16), int(cleaned[4:6], 16)
    return f"rgba({r}, {g}, {b}, {alpha:.2f})"


def _select_chart_cliff_markers(cliffs: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select distinct cliff peaks from >50% marginal-loss points for clean chart markers."""
    if len(cliffs) <= 4:
        return cliffs
    sharp = [c for c in cliffs if c["marginal_loss_pct"] >= 100.0]
    if sharp:
        return sharp
    # Fallback: keep the single peak of the >50% phase-out zone
    return [max(cliffs, key=lambda c: c["benefit_loss"])]


def build_benefits_cliff_figure(
    simulation: dict[str, Any],
    selected_earned_income: int = DEFAULT_EARNED_INCOME,
    rule_mode: str = DEFAULT_RULE_MODE,
    pilot_label: str | None = None,
) -> go.Figure:
    """Build a WCAG 2.2 AA Plotly line + stacked-area figure comparing waived vs. counted rules."""
    mode = normalize_rule_mode(rule_mode)
    sel_inc = normalize_earned_income(selected_earned_income)
    points = simulation["points"]
    incomes = [p["earned_income"] for p in points]
    waived_totals = [p["waived"]["total_resources"] for p in points]
    counted_totals = [p["counted"]["total_resources"] for p in points]
    stipend = round(simulation["stipend"])
    state_name = simulation["state_name"]

    active_stack_key = "waived" if mode == "waived" else "counted"
    stack_label_suffix = " (Waived)" if active_stack_key == "waived" else " (Counted)"

    fig = go.Figure()

    # Subtle stacked area composition for active rule mode (WCAG AA palette with soft fill)
    stack_series = [
        (
            f"Earned Income + Stipend{stack_label_suffix}",
            [p["earned_income"] + p["stipend"] for p in points],
            ACCESSIBLE_CHART_PALETTE[6],
            0.08,
        ),
        (
            f"SNAP{stack_label_suffix}",
            [p[active_stack_key]["snap"] for p in points],
            ACCESSIBLE_CHART_PALETTE[2],
            0.14,
        ),
        (
            f"Medicaid Est. Value{stack_label_suffix}",
            [p[active_stack_key]["medicaid"] for p in points],
            ACCESSIBLE_CHART_PALETTE[0],
            0.14,
        ),
        (
            f"TANF{stack_label_suffix}",
            [p[active_stack_key]["tanf"] for p in points],
            ACCESSIBLE_CHART_PALETTE[3],
            0.16,
        ),
        (
            f"EITC{stack_label_suffix}",
            [p[active_stack_key]["eitc"] for p in points],
            ACCESSIBLE_CHART_PALETTE[4],
            0.16,
        ),
    ]
    for trace_name, y_vals, color, alpha in stack_series:
        fig.add_trace(
            go.Scatter(
                x=incomes,
                y=y_vals,
                mode="lines",
                line={"width": 0.5, "color": _hex_to_rgba(color, 0.35)},
                stackgroup="resources",
                fillcolor=_hex_to_rgba(color, alpha),
                name=trace_name,
                hovertemplate=f"{trace_name}: $%{{y:,.0f}}/mo<extra></extra>",
            )
        )

    # Primary comparison lines (solid forest teal for Waived, dashed crimson for Counted)
    if mode in {"compare", "waived"}:
        fig.add_trace(
            go.Scatter(
                x=incomes,
                y=waived_totals,
                mode="lines",
                name=f"With Stipend Waiver (+${stipend:,} net)",
                line={"color": UI_COLORS["success"], "width": 3.0},
                hovertemplate=(
                    "Earned: $%{x:,.0f}/mo<br><b>With Waiver: $%{y:,.0f}/mo</b><extra></extra>"
                ),
            )
        )

    if mode in {"compare", "counted"}:
        fig.add_trace(
            go.Scatter(
                x=incomes,
                y=counted_totals,
                mode="lines",
                name="Without Waiver (Stipend Counted)",
                line={"color": UI_COLORS["danger"], "width": 2.6, "dash": "dash"},
                hovertemplate=(
                    "Earned: $%{x:,.0f}/mo<br><b>Stipend Counted: $%{y:,.0f}/mo</b><extra></extra>"
                ),
            )
        )

    # Highlight cliff markers where marginal benefit loss exceeds 50%
    active_cliffs = (
        simulation["cliffs_waived"] if mode == "waived" else simulation["cliffs_counted"]
    )
    marker_cliffs = _select_chart_cliff_markers(active_cliffs)
    if marker_cliffs:
        fig.add_trace(
            go.Scatter(
                x=[c["earned_income"] for c in marker_cliffs],
                y=[c["total_resources"] for c in marker_cliffs],
                mode="markers",
                name="Benefits Cliff (>50% Marginal Loss)",
                marker={
                    "symbol": "diamond",
                    "size": 10,
                    "color": UI_COLORS["danger"],
                    "line": {"color": SURFACE_COLORS["white"], "width": 1.5},
                },
                customdata=[
                    [", ".join(c["programs"]), c["benefit_loss"], c["marginal_loss_pct"]]
                    for c in marker_cliffs
                ],
                hovertemplate=(
                    "<b>Benefits Cliff at $%{x:,.0f}/mo</b><br>"
                    "Programs: %{customdata[0]}<br>"
                    "Benefit Drop: -$%{customdata[1]:,.0f}/mo (%{customdata[2]:.0f}% marginal loss)"
                    "<extra></extra>"
                ),
            )
        )

        # Annotate the largest cliff point cleanly
        biggest_cliff = max(marker_cliffs, key=lambda c: c["benefit_loss"])
        prog_text = " & ".join(biggest_cliff["programs"][:2])
        loss_amt = round(biggest_cliff["benefit_loss"])
        suffix = " without waiver" if mode != "waived" else " (income phase-out)"
        fig.add_annotation(
            x=biggest_cliff["earned_income"],
            y=biggest_cliff["total_resources"],
            text=f"{prog_text} Cliff: -${loss_amt:,}/mo{suffix}",
            showarrow=True,
            arrowhead=2,
            arrowcolor=UI_COLORS["danger"],
            ax=48 if biggest_cliff["earned_income"] < 4200 else -110,
            ay=34,
            bgcolor="#fff1f2",
            bordercolor=UI_COLORS["danger"],
            borderwidth=1,
            borderpad=5,
            font={"size": 11, "color": UI_COLORS["danger"]},
        )

    # Selected earned income vertical marker & point dots
    selected_snap = calculate_household_snapshot(
        sel_inc,
        simulation["stipend"],
        simulation["household_size"],
        simulation["state_code"],
    )
    fig.add_vline(
        x=sel_inc,
        line_width=1.5,
        line_dash="dot",
        line_color=UI_COLORS["primary"],
        annotation_text=f"${sel_inc:,}/mo",
        annotation_position="top",
        annotation_bgcolor=UI_COLORS["primary"],
        annotation_font_color=SURFACE_COLORS["white"],
        annotation_font_size=11,
    )

    marker_x: list[float] = []
    marker_y: list[float] = []
    marker_colors: list[str] = []
    if mode in {"compare", "waived"}:
        marker_x.append(sel_inc)
        marker_y.append(selected_snap["waived"]["total_resources"])
        marker_colors.append(UI_COLORS["success"])
    if mode in {"compare", "counted"}:
        marker_x.append(sel_inc)
        marker_y.append(selected_snap["counted"]["total_resources"])
        marker_colors.append(UI_COLORS["danger"])

    if marker_x:
        fig.add_trace(
            go.Scatter(
                x=marker_x,
                y=marker_y,
                mode="markers",
                showlegend=False,
                hoverinfo="skip",
                marker={
                    "size": 9,
                    "color": marker_colors,
                    "line": {"color": SURFACE_COLORS["white"], "width": 2},
                },
            )
        )

    title_context = f"{pilot_label} ({state_name})" if pilot_label else state_name
    fig.update_layout(
        title={
            "text": f"Monthly Net Household Resources vs. Earned Income — {title_context}",
            "font": {"size": 14, "color": UI_COLORS["dark"]},
            "x": 0.01,
            "xanchor": "left",
        },
        autosize=True,
        margin={"l": 56, "r": 20, "t": 54, "b": 115},
        xaxis={
            "title": {"text": "Monthly Earned Income ($0 to $6,000)", "standoff": 12},
            "tickprefix": "$",
            "tickformat": ",",
            "range": [MIN_EARNED_INCOME, MAX_EARNED_INCOME],
            "gridcolor": "#e2e8f0",
            "automargin": True,
        },
        yaxis={
            "title": "Total Monthly Net Resources",
            "tickprefix": "$",
            "tickformat": ",",
            "rangemode": "tozero",
            "gridcolor": "#e2e8f0",
            "automargin": True,
        },
        paper_bgcolor=SURFACE_COLORS["white"],
        plot_bgcolor=SURFACE_COLORS["white"],
        hovermode="x unified",
        legend={
            "orientation": "h",
            "yanchor": "top",
            "y": -0.32,
            "xanchor": "left",
            "x": 0.0,
            "font": {"size": 11, "color": UI_COLORS["dark"]},
        },
    )
    return fig


def _fmt_mo(val: float) -> str:
    return f"${round(val):,}/mo"


def _fmt_signed_mo(val: float) -> str:
    rounded = round(val)
    if rounded > 0:
        return f"+${rounded:,}/mo"
    if rounded < 0:
        return f"-${abs(rounded):,}/mo"
    return "$0/mo"


def build_benefits_cliff_breakdown_table(
    snapshot: dict[str, Any],
    rule_mode: str = DEFAULT_RULE_MODE,
) -> dbc.Table:
    """Build a synchronized WCAG AA Bootstrap table showing monthly benefit breakdown."""
    mode = normalize_rule_mode(rule_mode)
    earned = snapshot["earned_income"]
    base = snapshot["baseline"]
    cnt = snapshot["counted"]
    wav = snapshot["waived"]

    rows = [
        ("Baseline Earned Income", earned, earned, earned, 0.0, False),
        ("Monthly Cash Stipend", 0.0, snapshot["stipend"], snapshot["stipend"], 0.0, False),
        ("SNAP", base["snap"], cnt["snap"], wav["snap"], wav["snap"] - cnt["snap"], True),
        (
            "Medicaid (Est. Value)",
            base["medicaid"],
            cnt["medicaid"],
            wav["medicaid"],
            wav["medicaid"] - cnt["medicaid"],
            True,
        ),
        ("TANF", base["tanf"], cnt["tanf"], wav["tanf"], wav["tanf"] - cnt["tanf"], True),
        (
            "EITC (Federal + State)",
            base["eitc"],
            cnt["eitc"],
            wav["eitc"],
            wav["eitc"] - cnt["eitc"],
            True,
        ),
    ]

    body_rows: list[html.Tr] = []
    for label, b_val, c_val, w_val, savings, is_benefit in rows:
        counted_style: dict[str, str] = {}
        waived_style: dict[str, str] = {}
        savings_style: dict[str, str] = {}
        if is_benefit and c_val < w_val:
            counted_style = {"color": UI_COLORS["danger"], "fontWeight": "600"}
            waived_style = {"color": UI_COLORS["success"], "fontWeight": "600"}
            savings_style = {"color": UI_COLORS["success"], "fontWeight": "700"}

        body_rows.append(
            html.Tr(
                [
                    html.Td(label, className="fw-semibold text-dark"),
                    html.Td(_fmt_mo(b_val), className="text-end text-muted"),
                    html.Td(_fmt_mo(c_val), className="text-end", style=counted_style),
                    html.Td(_fmt_mo(w_val), className="text-end", style=waived_style),
                    html.Td(_fmt_signed_mo(savings), className="text-end", style=savings_style),
                ]
            )
        )

    counted_gain_color = (
        UI_COLORS["danger"] if snapshot["waiver_savings"] > 0 else UI_COLORS["dark"]
    )
    waived_gain_color = UI_COLORS["success"]

    mode_badge_text = (
        "Waived Mode Active"
        if mode == "waived"
        else "Counted Mode Active"
        if mode == "counted"
        else "Waived vs. Counted Comparison"
    )

    footer_rows = [
        html.Tr(
            [
                html.Td("Total Monthly Net Resources", className="fw-bold text-dark"),
                html.Td(_fmt_mo(base["total_resources"]), className="text-end fw-semibold"),
                html.Td(
                    _fmt_mo(cnt["total_resources"]),
                    className="text-end fw-bold",
                    style={"color": counted_gain_color},
                ),
                html.Td(
                    _fmt_mo(wav["total_resources"]),
                    className="text-end fw-bold",
                    style={"color": waived_gain_color},
                ),
                html.Td(
                    _fmt_signed_mo(snapshot["waiver_savings"]),
                    className="text-end fw-bold",
                    style={"color": UI_COLORS["success"]},
                ),
            ],
            className="table-light",
        ),
        html.Tr(
            [
                html.Td(
                    f"Net Monthly Gain vs. Baseline at {_fmt_mo(earned)} Earned Income ({mode_badge_text})",
                    colSpan=2,
                    className="fw-bold text-dark",
                ),
                html.Td(
                    f"{_fmt_signed_mo(cnt['net_gain'])} (Counted)",
                    className="text-end fw-bold",
                    style={"color": counted_gain_color},
                ),
                html.Td(
                    f"{_fmt_signed_mo(wav['net_gain'])} (Waived)",
                    className="text-end fw-bold",
                    style={"color": waived_gain_color},
                ),
                html.Td(
                    f"{_fmt_signed_mo(snapshot['waiver_savings'])} Waiver Savings",
                    className="text-end fw-bold",
                    style={"color": UI_COLORS["success"]},
                ),
            ],
            className="table-light border-top border-2",
        ),
    ]

    return dbc.Table(
        [
            html.Caption(
                (
                    f"Monthly Household Benefit Breakdown — {snapshot['state_name']}, "
                    f"Household Size {snapshot['household_size']}, "
                    f"Earned Income {_fmt_mo(earned)}, Stipend {_fmt_mo(snapshot['stipend'])}"
                ),
                style={"captionSide": "top"},
                className="fw-semibold small text-dark py-1",
            ),
            html.Thead(
                html.Tr(
                    [
                        html.Th("Program / Component", scope="col"),
                        html.Th("Baseline", scope="col", className="text-end"),
                        html.Th("Stipend Counted", scope="col", className="text-end"),
                        html.Th("Stipend Waived", scope="col", className="text-end"),
                        html.Th("Waiver Savings", scope="col", className="text-end"),
                    ]
                ),
                className="table-light",
            ),
            html.Tbody(body_rows),
            html.Tfoot(footer_rows),
        ],
        bordered=True,
        hover=True,
        responsive=True,
        size="sm",
        className="mb-0 small",
    )


def build_benefits_cliff_summary_text(
    simulation: dict[str, Any],
    snapshot: dict[str, Any],
    rule_mode: str = DEFAULT_RULE_MODE,
) -> str:
    """Build accessible plain-text summary for the Benefits Cliff Simulator chart."""
    mode = normalize_rule_mode(rule_mode)
    cliffs = simulation["cliffs_waived"] if mode == "waived" else simulation["cliffs_counted"]
    cliff_phrase = (
        f"{len(cliffs)} benefits cliff point(s) with >50% marginal benefit loss detected"
        if cliffs
        else "no benefits cliff points exceeding 50% marginal loss detected"
    )
    return (
        f"Benefits Cliff Simulator for {snapshot['state_name']} (household size "
        f"{snapshot['household_size']}, ${_int_fmt(snapshot['stipend'])}/mo stipend): "
        f"at ${_int_fmt(snapshot['earned_income'])}/mo earned income, total monthly net resources "
        f"are ${_int_fmt(snapshot['waived']['total_resources'])}/mo with a stipend waiver "
        f"({_fmt_signed_mo(snapshot['waived']['net_gain'])} net gain) versus "
        f"${_int_fmt(snapshot['counted']['total_resources'])}/mo if the stipend is counted "
        f"({_fmt_signed_mo(snapshot['counted']['net_gain'])} net gain, "
        f"{_fmt_signed_mo(snapshot['waiver_savings'])} waiver savings); {cliff_phrase}."
    )


def _int_fmt(val: float) -> str:
    return f"{round(val):,}"


def build_benefits_cliff_curve_df(simulation: dict[str, Any]) -> pd.DataFrame:
    """Build a compact DataFrame of key income points for the accessible companion table."""
    rows = []
    for pt in simulation["points"]:
        if int(pt["earned_income"]) % 500 != 0:
            continue
        rows.append(
            {
                "Earned_Income": _fmt_mo(pt["earned_income"]),
                "Baseline_Resources": _fmt_mo(pt["baseline"]["total_resources"]),
                "Counted_Resources": _fmt_mo(pt["counted"]["total_resources"]),
                "Waived_Resources": _fmt_mo(pt["waived"]["total_resources"]),
                "Waiver_Savings": _fmt_signed_mo(pt["waiver_savings"]),
            }
        )
    return pd.DataFrame(rows)
