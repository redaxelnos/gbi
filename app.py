import datetime
import json
import os
import re
from urllib.parse import urlparse

import dash
from dash import ALL, dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, ctx, dash_table, dcc, html

from a11y_helpers import live_region, semantic_heading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, "gbi_master_database.csv")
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

_UNSET = object()


def load_dataset(csv_path: str = CSV_FILENAME) -> pd.DataFrame:
    """Load the GBI dataset read-only from CSV and compute Opportunity_Score in memory."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Required GBI dataset file not found: '{csv_path}'. "
            "Ensure gbi_master_database.csv is present before starting the application."
        )

    dataframe = pd.read_csv(csv_path)
    missing_columns = [col for col in REQUIRED_COLUMNS if col not in dataframe.columns]
    if missing_columns:
        raise ValueError(
            f"Dataset '{csv_path}' is missing required column(s): {', '.join(missing_columns)}"
        )

    for num_col in (
        "Need_Index",
        "Viability_Score",
        "Cohort_Size",
        "Monthly_Amount_Min",
        "Monthly_Amount_Max",
    ):
        dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors="coerce")

    dataframe["Opportunity_Score"] = (
        (dataframe["Viability_Score"] * 0.6) + (dataframe["Need_Index"] * 0.4)
    ).round(1)
    return dataframe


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
            text_color="white" if stale_count == 0 else "dark",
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
freshness_summary = compute_freshness_summary(df)

DEFAULT_METRIC = "Opportunity_Score"
ALL_STATUSES = df["Status"].unique().tolist()
ALL_DEMOS = df["Demographic"].unique().tolist()
ALL_FUNDING = df["Funding_Category"].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    "Jurisdiction",
    "Status",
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

ACCESSIBLE_CHART_PALETTE = [
    "#005a9c",
    "#c43e00",
    "#007256",
    "#6b3fa0",
    "#8a5a00",
    "#a61c5c",
    "#2c3e50",
    "#4f6d1a",
]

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
}

METRIC_HOVER_LABELS = {
    "Need_Index": "Structural Need Index",
    "Viability_Score": "Launch Viability Score",
    "Opportunity_Score": "Opportunity Score",
    "Cohort_Size": "Program Scale (Cohort Size)",
}

EXCLUDED_PARTNERS = {"Unknown", "Pending RFP"}

INTAKE_BAR_COLOR = ACCESSIBLE_CHART_PALETTE[0]
DISBURSEMENT_BAR_COLOR = ACCESSIBLE_CHART_PALETTE[2]
STATUS_COLOR_MAP = {
    "Active Pilot": ACCESSIBLE_CHART_PALETTE[0],
    "Target Opportunity": ACCESSIBLE_CHART_PALETTE[1],
    "Completed": ACCESSIBLE_CHART_PALETTE[2],
    "Banned / Blocked": ACCESSIBLE_CHART_PALETTE[3],
}
ACCESSIBLE_CHART_PALETTE = [
    "#005a9c",
    "#c43e00",
    "#007256",
    "#6b3fa0",
    "#8a5a00",
    "#a61c5c",
    "#2c3e50",
    "#4f6d1a",
]

STATUS_COLOR_MAP = {
    "Active Pilot": "#005a9c",
    "Target Opportunity": "#c43e00",
    "Completed": "#007256",
    "Banned / Blocked": "#6b3fa0",
}

STATUS_SYMBOL_MAP = {
    "Active Pilot": "circle",
    "Target Opportunity": "diamond",
    "Completed": "square",
    "Banned / Blocked": "triangle-up",
}

    "Banned / Blocked": "x",
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}
MAX_PINNED_PILOTS = 4

_RECURRING_RATE_RE = re.compile(
    r'\$\s*([\d,]+(?:\.\d+)?)\s*(?:/\s*mo(?:nth)?|per\s+month|monthly)\b',
    re.IGNORECASE,
)
_RANGE_RATE_RE = re.compile(
    r'\$\s*([\d,]+(?:\.\d+)?)\s*(?:-|–|—|\bto\b)\s*\$?\s*([\d,]+(?:\.\d+)?)',
    re.IGNORECASE,
)
_SIMPLE_DOLLAR_RE = re.compile(r'^\$\s*([\d,]+(?:\.\d+)?)$')
_ANY_DOLLAR_RE = re.compile(r'\$\s*([\d,]+(?:\.\d+)?)')


def _to_float_dollar(num_text: str) -> float:
    return float(num_text.replace(',', ''))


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

    text = re.sub(r'\s+', ' ', str(raw_value).strip())
    lower = text.lower()
    if 'tbd' in lower or lower in {'n/a', 'na', 'unknown', 'none'}:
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
    pilot_count = int(len(filtered_df))
    if pilot_count == 0:
        return {
            'pilot_count': 0,
            'total_cohort': 0,
            'avg_disbursement': None,
            'valid_disbursement_count': 0,
            'non_standard_disbursement_count': 0,
            'avg_opportunity_score': None,
        }

    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum())

    parsed_amounts = []
    non_standard_count = 0
    for raw_val in filtered_df['Disbursement_Monthly']:
        amount, is_non_standard = parse_monthly_disbursement(raw_val)
        if amount is not None:
            parsed_amounts.append(amount)
        if is_non_standard:
            non_standard_count += 1

    avg_disbursement = (sum(parsed_amounts) / len(parsed_amounts)) if parsed_amounts else None
    opp_series = filtered_df['Opportunity_Score'].dropna()
    avg_opp = float(opp_series.mean()) if not opp_series.empty else None

    return {
        'pilot_count': pilot_count,
        'total_cohort': total_cohort,
        'avg_disbursement': avg_disbursement,
        'valid_disbursement_count': len(parsed_amounts),
        'non_standard_disbursement_count': non_standard_count,
        'avg_opportunity_score': avg_opp,
    }


def build_tab1_kpi_banner(filtered_df: pd.DataFrame):
    """Render the four filter-reactive KPI cards displayed above gbi-map in Tab 1."""
    kpis = compute_tab1_kpis(filtered_df)
    pilot_count = kpis['pilot_count']
    total_cohort = kpis['total_cohort']
    avg_disb = kpis['avg_disbursement']
    valid_disb_count = kpis['valid_disbursement_count']
    non_std_count = kpis['non_standard_disbursement_count']
    avg_opp = kpis['avg_opportunity_score']

    if avg_disb is not None:
        avg_disb_display = f"${avg_disb:,.0f}/mo"
        if non_std_count > 0:
            disb_subtitle = (
                f"across {valid_disb_count} {'pilot' if valid_disb_count == 1 else 'pilots'} "
                f"· {non_std_count} non-standard"
            )
        else:
            disb_subtitle = f"across {valid_disb_count} {'pilot' if valid_disb_count == 1 else 'pilots'}"
    else:
        avg_disb_display = "N/A"
        if non_std_count > 0:
            disb_subtitle = f"{non_std_count} non-standard (TBD)"
        else:
            disb_subtitle = "no numeric rates in view"

    avg_opp_display = f"{avg_opp:.1f} / 100" if avg_opp is not None else "N/A"

    cards = [
        ("Matching Pilots", f"{pilot_count:,}", f"of {TOTAL_PROGRAMS} total pilots", "bi-geo-alt-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "total participants", "bi-people-fill", "success"),
        ("Avg Monthly Disbursement", avg_disb_display, disb_subtitle, "bi-cash-coin", "warning"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        decorative_icon(f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3)
        for title, value, subtitle, icon, accent in cards
    ]


def build_jurisdiction_options(filtered_df: pd.DataFrame) -> list[dict]:
    """Return alphabetically sorted dropdown options for the active filtered jurisdictions."""
    if filtered_df is None or filtered_df.empty:
        return []
    jurisdictions = sorted(filtered_df['Jurisdiction'].dropna().unique().tolist())
    return [{'label': name, 'value': name} for name in jurisdictions]


def update_pinned_pilots_list(
    pinned_pilots: list[str] | None,
    action: str,
    jurisdiction: str | None = None,
) -> tuple[list[str], str | None]:
    """Pure state transition helper for pinning/unpinning/clearing pilots (max 4)."""
    current = list(pinned_pilots or [])
    if action == 'clear':
        return [], None
    if action == 'remove' and jurisdiction:
        return [j for j in current if j != jurisdiction], None
    if action == 'toggle' and jurisdiction:
        if jurisdiction in current:
            return [j for j in current if j != jurisdiction], None
        if len(current) >= MAX_PINNED_PILOTS:
            return (
                current,
                f"Comparison limit reached ({MAX_PINNED_PILOTS} of {MAX_PINNED_PILOTS} pilots pinned). "
                "Remove a pinned pilot before adding another.",
            )
        return current + [jurisdiction], None
    return current, None


def build_comparison_tray_chips(pinned_pilots: list[str] | None):
    """Render removable pill chips for pinned pilots in the Tab 1 comparison tray."""
    pinned = list(pinned_pilots or [])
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
                    "×",
                    id={'type': 'unpin-chip-btn', 'index': name},
                    n_clicks=0,
                    title=f"Remove {name}",
                    **{'aria-label': f"Remove {name} from comparison"},
                    className="btn-close btn-close-white",
                    style={'fontSize': '0.55rem', 'verticalAlign': 'middle'},
                ),
            ],
            color="primary",
            pill=True,
            className="d-inline-flex align-items-center py-1 px-2 me-1 mb-1 fw-normal",
        )
        for name in pinned
    ]


def build_comparison_modal_body(pinned_pilots: list[str] | None):
    """Render the side-by-side comparison table for 2 to 4 pinned pilots."""
    pinned = list(pinned_pilots or [])
    matched_rows = []
    for name in pinned:
        matches = df[df['Jurisdiction'] == name]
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
            "warning" if text == "Target Opportunity"
            else "success" if "Active Pilot" in text
            else "secondary" if "Completed" in text
            else "danger" if text != "N/A"
            else "light"
        )
        return dbc.Badge(text, color=color, className="px-2 py-1")

    def _fmt_text(val, fallback="N/A"):
        return str(val).strip() if _is_populated(val) else fallback

    def _fmt_cohort(val):
        if not _is_populated(val):
            return "N/A"
        return f"{int(round(float(val))):,}"

    def _fmt_score(val, fallback="N/A"):
        if not _is_populated(val):
            return fallback
        return f"{_format_score(val)} / 100"

    field_specs = [
        ("Status", lambda r: _status_badge(r.get('Status'))),
        ("Demographic", lambda r: _fmt_text(r.get('Demographic'))),
        ("Cohort Size", lambda r: _fmt_cohort(r.get('Cohort_Size'))),
        ("Monthly Disbursement", lambda r: _fmt_text(r.get('Disbursement_Monthly'))),
        ("Timeline", lambda r: _fmt_text(r.get('Timeline'))),
        ("Funding Category", lambda r: _fmt_text(r.get('Funding_Category'))),
        ("Intake Partner", lambda r: _fmt_text(r.get('Intake_Partner'))),
        ("Disbursement Partner", lambda r: _fmt_text(r.get('Disbursement_Partner'))),
        ("Need Index", lambda r: _fmt_score(r.get('Need_Index'))),
        ("Viability Score", lambda r: _fmt_score(r.get('Viability_Score'))),
        ("Opportunity Score", lambda r: _fmt_score(r.get('Opportunity_Score'))),
        ("Effectiveness Score", lambda r: _fmt_score(r.get('Effectiveness_Score'), fallback="Not yet evaluated")),
    ]

    header_cells = [html.Th("Metric", scope="col", className="bg-light text-dark", style={"minWidth": "170px"})]
    for row in matched_rows:
        jurisdiction = str(row['Jurisdiction'])
        header_cells.append(
            html.Th(
                html.Div([
                    html.Div(jurisdiction, className="fw-bold text-primary mb-1"),
                    dbc.Button(
                        [decorative_icon("bi bi-x-circle me-1"), "Remove"],
                        id={'type': 'modal-unpin-btn', 'index': jurisdiction},
                        color="outline-danger",
                        size="sm",
                        n_clicks=0,
                        className="py-0 px-2",
                    ),
                ]),
                scope="col",
                className="bg-light align-top",
                style={"minWidth": "180px"},
            )
        )

    body_rows = []
    for label, formatter in field_specs:
        cells = [html.Th(label, scope="row", className="fw-semibold text-dark bg-light")]
        for row in matched_rows:
            cells.append(html.Td(formatter(row), className="align-middle"))
        body_rows.append(html.Tr(cells))

    return dbc.Table(
        [html.Thead(html.Tr(header_cells)), html.Tbody(body_rows)],
        bordered=True,
        hover=True,
        striped=True,
        responsive=True,
        size="sm",
        className="mb-0 small",
POLICY_GLOSSARY = [
    ("GBI", "Guaranteed Basic Income — recurring, unconditional cash payments targeted to specific low-income or vulnerable populations."),
    ("UBI", "Universal Basic Income — recurring, unconditional cash payments provided to all residents regardless of income."),
    ("ARPA", "American Rescue Plan Act — 2021 federal fiscal recovery funding commonly used by cities and counties to launch guaranteed income pilots."),
    ("ALICE", "Asset Limited, Income Constrained, Employed — households earning above the federal poverty level that still struggle to afford basic necessities."),
    ("CGIR", "Center for Guaranteed Income Research — University of Pennsylvania research center conducting independent evaluations of U.S. pilots."),
    ("TANF", "Temporary Assistance for Needy Families — federal block grant funding state and local cash assistance programs for low-income families."),
    ("RFP", "Request for Proposals — formal municipal procurement solicitation used to select software or disbursement vendors."),
    ("RCT", "Randomized Controlled Trial — experimental evaluation comparing cash recipients against a randomized control group."),
]


def _resolve_multi_filter(selected_values, all_values):
    """Treat an empty or None multi-select value as all categories."""
    if not selected_values:
        return list(all_values)
    return list(selected_values)


def _acronym_badge(acronym, tooltip_id, definition):
    """Render an inline acronym span with dotted underline and attached dbc.Tooltip."""
    return html.Span([
        html.Abbr(
            acronym,
            id=tooltip_id,
            title=definition,
            className="text-decoration-underline",
            style={"textDecorationStyle": "dotted", "cursor": "help"},
        ),
        dbc.Tooltip(definition, target=tooltip_id, placement="top"),
    ])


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


def _format_score(value):
    num = float(value)
    return str(int(num)) if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = _resolve_multi_filter(selected_demos, ALL_DEMOS)
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = _resolve_multi_filter(selected_funding, ALL_FUNDING)

    return df[
        (df["Status"].isin(statuses))
        & (df["Demographic"].isin(demos))
        & (df["Funding_Category"].isin(funding))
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


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset All Filters'."):
def build_empty_figure(
    title,
    message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'.",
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
                "Adjust filters or click 'Reset Chart Filter'."
            )
        else:
            count = len(filtered_df)
            noun = "program" if count == 1 else "programs"
            empty_msg = (
                f"No verified {partner_label.lower()} data matches the current filters.<br>"
                f"All {count} matching {noun} currently have 'Unknown' or 'Pending RFP' {partner_label.lower()}s.<br>"
                "Adjust filters or click 'Reset Chart Filter'."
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
        showlegend=False,
        autosize=True,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_program_selector_options(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    """Build sorted dropdown options for the keyboard-accessible program detail selector."""
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    jurisdictions = sorted(filtered_df['Jurisdiction'].dropna().unique().tolist())
    return [{'label': j, 'value': j} for j in jurisdictions]


def build_dashboard_a11y_artifacts(filtered_df):
    """Build accessible text summaries and companion tables for Tab 1 charts."""
    total = len(filtered_df)
    if filtered_df.empty:
        empty_summary = html.P("No programs match the current filters.", className="small text-muted mb-1")
        empty_table = dbc.Table([html.Tbody([html.Tr([html.Td("No matching programs")])])], bordered=True, size="sm")
        return empty_summary, empty_table, empty_summary, empty_table, empty_summary, empty_table

    map_summary = html.P(
        f"Geographic distribution across {total} matching programs (avg opportunity score {filtered_df['Opportunity_Score'].mean():.1f}).",
        className="small text-muted mb-1",
    )
    map_rows = [
        html.Tr([
            html.Td(row['Jurisdiction']),
            html.Td(row['Status']),
            html.Td(f"{int(row['Cohort_Size']):,}" if pd.notna(row['Cohort_Size']) else "N/A"),
            html.Td(f"{row['Opportunity_Score']}"),
        ])
        for _, row in filtered_df.head(15).iterrows()
    ]
    map_table = dbc.Table(
        [
            html.Thead(html.Tr([html.Th("Jurisdiction"), html.Th("Status"), html.Th("Cohort Size"), html.Th("Opportunity")])),
            html.Tbody(map_rows),
        ],
        bordered=True,
        striped=True,
        size="sm",
    )

    funding_counts = filtered_df.groupby('Funding_Category').size().reset_index(name='Count').sort_values('Count', ascending=False)
    donut_summary = html.P(
        f"Funding distribution across {len(funding_counts)} funding categories totaling {total} programs.",
        className="small text-muted mb-1",
    )
    donut_rows = [
        html.Tr([html.Td(row['Funding_Category']), html.Td(str(row['Count'])), html.Td(f"{(row['Count'] / total) * 100:.1f}%")])
        for _, row in funding_counts.iterrows()
    ]
    donut_table = dbc.Table(
        [html.Thead(html.Tr([html.Th("Funding Category"), html.Th("Programs"), html.Th("Share")])), html.Tbody(donut_rows)],
        bordered=True,
        striped=True,
        size="sm",
    )

    matrix_summary = html.P(
        f"Strategic risk matrix comparing Structural Need and Launch Viability for {total} programs.",
        className="small text-muted mb-1",
    )
    matrix_rows = [
        html.Tr([
            html.Td(row['Jurisdiction']),
            html.Td(row['Status']),
            html.Td(str(row['Need_Index'])),
            html.Td(str(row['Viability_Score'])),
        ])
        for _, row in filtered_df.head(15).iterrows()
    ]
    matrix_table = dbc.Table(
        [
            html.Thead(html.Tr([html.Th("Jurisdiction"), html.Th("Status"), html.Th("Need Index"), html.Th("Viability")])),
            html.Tbody(matrix_rows),
        ],
        bordered=True,
        striped=True,
        size="sm",
    )
    return map_summary, map_table, donut_summary, donut_table, matrix_summary, matrix_table


def build_vendor_a11y_artifacts(filtered_df):
    """Build accessible text summary and companion table for Tab 2 intake vendor market share."""
    valid_df = filtered_df[
        filtered_df['Intake_Partner'].notna() &
        (~filtered_df['Intake_Partner'].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return (
            html.P("No verified intake providers match the current filters.", className="small text-muted mb-1"),
            dbc.Table([html.Tbody([html.Tr([html.Td("No matching intake providers")])])], bordered=True, size="sm"),
        )
    counts = valid_df.groupby('Intake_Partner').size().reset_index(name='Pilots').sort_values('Pilots', ascending=False)
    summary = html.P(
        f"Verified intake market share covering {len(valid_df)} pilots across {len(counts)} providers.",
        className="small text-muted mb-1",
    )
    rows = [html.Tr([html.Td(row['Intake_Partner']), html.Td(str(row['Pilots']))]) for _, row in counts.iterrows()]
    table = dbc.Table(
        [html.Thead(html.Tr([html.Th("Intake Partner"), html.Th("Verified Pilots")])), html.Tbody(rows)],
        bordered=True,
        striped=True,
        size="sm",
    )
    return summary, table


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df["Cohort_Size"].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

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
            "Matching Programs",
            f"{program_count}",
            f"of {TOTAL_PROGRAMS} total pilots",
            "bi-grid-1x2-fill",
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
            "Avg Opportunity Score",
            avg_opp_display,
            "weighted viability & need",
            "bi-graph-up-arrow",
            "info",
        ),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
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
                                        html.I(
                                            className=f"bi {icon} text-{accent} fs-5",
                                            **{"aria-hidden": "true"},
                                        ),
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
            xs=6,
            lg=3,
            className="mb-2 mb-lg-0",
        )
        for title, value, subtitle, icon, accent in cards
    ]


def get_active_filter_parts(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    """Return a list of (label, summary_text) pairs for active sidebar filters."""
    parts = []
    statuses = list(selected_statuses) if selected_statuses else []
    if set(statuses) != set(ALL_STATUSES):
        status_text = ", ".join(statuses) if statuses else "None selected"
        parts.append(("Status", status_text))

    demos = list(selected_demos) if selected_demos else []
    if demos and set(demos) != set(ALL_DEMOS):
        parts.append(("Demographic", ", ".join(demos)))

    if _is_populated(donut_funding):
        parts.append(("Funding", str(donut_funding)))
    else:
        funding = list(selected_funding) if selected_funding else []
        if funding and set(funding) != set(ALL_FUNDING):
            parts.append(("Funding", ", ".join(funding)))

    return parts


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
    parts = get_active_filter_parts(selected_statuses, selected_demos, selected_funding, donut_funding)
    active_filters = len(parts)
def build_active_filter_badge(
    selected_statuses, selected_demos, selected_funding, donut_funding, matching_count
):
    statuses = set(selected_statuses or [])
    demos = set(selected_demos or [])
    funding = set(selected_funding or [])

    active_filters = 0
    if statuses != set(ALL_STATUSES):
        active_filters += 1
    if demos != set(ALL_DEMOS):
        active_filters += 1
    if _is_populated(donut_funding) or funding != set(ALL_FUNDING):
        active_filters += 1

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


def build_tab2_filter_summary(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
    """Render read-only active filter summary content for Tab 2."""
    parts = get_active_filter_parts(selected_statuses, selected_demos, selected_funding, donut_funding)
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
            html.Strong("Active Filters from Strategic Forecast Matrix: ", className="me-2 text-dark"),
            *badges,
            html.Span(f"({matching_count} / {TOTAL_PROGRAMS} programs)", className="text-secondary small ms-1"),
        ],
        "light",
    )


def build_detail_content(loc_data: pd.Series, today: datetime.date | None = None) -> html.Div:
    """Build the offcanvas intelligence detail panel with provenance and verification freshness."""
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

    disb_text = loc_data.get("Disbursement_Monthly", "N/A")
    min_amt = loc_data.get("Monthly_Amount_Min")
    max_amt = loc_data.get("Monthly_Amount_Max")
    numeric_range_label = ""
    if pd.notna(min_amt) and pd.notna(max_amt):
        min_int, max_int = round(float(min_amt)), round(float(max_amt))
        if min_int == max_int:
            numeric_range_label = f" (${min_int:,}/mo recurring)"
        else:
            numeric_range_label = f" (${min_int:,}\u2013${max_int:,}/mo recurring)"

    verified_date = (
        ""
        if pd.isna(loc_data.get("Last_Verified_Date"))
        else str(loc_data.get("Last_Verified_Date")).strip()
    )
    record_stale = is_record_stale(verified_date, today=today)
    source_url = (
        "" if pd.isna(loc_data.get("Source_URL")) else str(loc_data.get("Source_URL")).strip()
    )
    eval_link = "" if pd.isna(loc_data.get("Eval_Link")) else str(loc_data.get("Eval_Link")).strip()
    eval_summary = (
        "" if pd.isna(loc_data.get("Eval_Summary")) else str(loc_data.get("Eval_Summary")).strip()
    )
    eff_score = loc_data.get("Effectiveness_Score")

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
                        loc_data["Timeline"],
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
                        f"{int(loc_data['Cohort_Size']):,}"
                        if pd.notna(loc_data["Cohort_Size"])
                        else "N/A",
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        html.I(
                            className="bi bi-cash-coin me-2 text-success", **{"aria-hidden": "true"}
                        ),
                        html.B("Monthly Disbursement: "),
                        f"{disb_text}{numeric_range_label}",
                    ],
                    className="mb-0",
                ),
            ],
            className="small text-muted mb-3 bg-light p-2 rounded border",
        )
    )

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
                dbc.Badge("Stale", color="danger", className="ms-1")
                if record_stale
                else dbc.Badge("Current", color="success", className="ms-1"),
            ],
            className="small text-dark mb-1",
        ),
    ]
    if _is_safe_http_url(source_url):
        provenance_children.append(
            html.P(
                [
                    html.B("Primary Source: "),
                    html.A(
                        source_url,
                        href=source_url,
                        target="_blank",
                        rel="noopener noreferrer",
                        className="text-break",
                    ),
                ],
                className="small mb-1",
            )
        )
    if _is_safe_http_url(eval_link):
        provenance_children.append(
            html.P(
                [
                    html.B("Evaluation Report: "),
                    html.A(
                        eval_link,
                        href=eval_link,
                        target="_blank",
                        rel="noopener noreferrer",
                        className="text-break",
                    ),
                ],
                className="small mb-1",
            )
        )
    else:
        provenance_children.append(
            html.P(
                [
                    html.B("Evaluation Report: "),
                    html.Span(
                        "No standalone evaluation report linked yet.", className="text-muted"
                    ),
                ],
                className="small mb-1",
            )
        )
    if pd.notna(eff_score):
        provenance_children.append(
            html.P(
                [html.B("Effectiveness Score: "), f"{float(eff_score):g}/100"],
                className="small text-dark mb-1",
            )
        )
    if eval_summary:
        provenance_children.append(
            html.P(eval_summary, className="small text-muted mb-0 bg-white p-2 rounded border mt-1")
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
                    [html.B("Intake Partner: "), loc_data["Intake_Partner"]],
                    className="small text-primary mb-1",
                ),
                html.P(
                    [html.B("Disbursement Partner: "), loc_data["Disbursement_Partner"]],
                    className="small text-success mb-2",
                ),
                html.P(
                    loc_data["Vendor_Rationale"],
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

    content_elements.extend(
        [
            semantic_heading(
                "Methodology & Framework Rationale",
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mt-4",
            ),
            html.Div(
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
                className="bg-white p-3 rounded border mb-3",
            ),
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

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} \u00d7 0.6) + Need ({loc_data.get('Need_Index', 0)} \u00d7 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend(
        [
            html.Div(
                [
                    semantic_heading(
                        [
                            html.I(className="bi bi-calculator me-2", **{"aria-hidden": "true"}),
                            f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100",
                        ],
                        level=3,
                        visual_level=6,
                        class_name="fw-bold text-primary mb-1",
                    ),
                    html.P(
                        html.I(dynamic_opp_math),
                        className="small fw-bold text-dark mb-0 bg-white p-2 rounded border",
                    ),
                ],
                className="bg-light p-3 rounded border mb-3",
            ),
        ]
    )

    return html.Div(content_elements)


def build_offcanvas_content(loc_data):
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
    timeline = loc_data.get("Timeline", "N/A") if _is_populated(loc_data.get("Timeline")) else "N/A"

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
                        str(disbursement_monthly),
                    ],
                    className="mb-0",
                ),
            ],
            className="small text-muted mb-3 bg-light p-2 rounded border",
        )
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
            eval_children.append(
                html.A(
                    [
                        html.I(
                            className="bi bi-box-arrow-up-right me-1", **{"aria-hidden": "true"}
                        ),
                        "View Official Evaluation Report",
                    ],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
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
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "Guaranteed Basic Income (GBI) Strategic Evaluation Engine"
app.title = "GBI Strategic Evaluation Engine"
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
</html>"""
server = app.server

ALL_JURISDICTION_OPTIONS = [
    {"label": j, "value": j} for j in sorted(df["Jurisdiction"].dropna().unique().tolist())
]

app.layout = dbc.Container(
    [
        html.A(
            "Skip to main content",
            href="#main-content",
            className="visually-hidden-focusable position-absolute top-0 start-0 m-2 p-2 bg-primary text-white rounded",
        ),
        dcc.Store(id="donut-funding-store", data=None),
        # GLOBAL HEADER
        html.Header(
            [
                dbc.Row(
app.layout = dbc.Container([
    # ACCESSIBLE SKIP LINK
    html.A(
        "Skip to main content",
        href="#main-content",
        className="visually-hidden-focusable position-absolute top-0 start-0 p-2 bg-primary text-white rounded",
    ),
    dcc.Store(id='donut-funding-store', data=None),
    dcc.Store(id='pinned-pilots-store', data=[]),
    dcc.Store(id='active-jurisdiction-store', data=None),
    dcc.Store(id='pin-limit-message-store', data=None),

    # GLOBAL HEADER
    html.Header(
        dbc.Row([
            dbc.Col([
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
            ], md=8),
            dbc.Col([
                build_freshness_badges(freshness_summary),
            ], md=4, className="d-flex justify-content-md-end align-items-start"),
        ])
    ),

    # PERSISTENT ACCESSIBLE LIVE REGIONS
    live_region("dashboard-status-live", politeness="polite"),
    live_region("dashboard-alert-live", politeness="assertive"),
    live_region("vendor-status-live", politeness="polite"),
    live_region("vendor-alert-live", politeness="assertive"),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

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
            # ---------------------------------------------------------
            # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
            # ---------------------------------------------------------
            html.Div(
                id="tab-1-panel",
                style={"display": "block"},
                children=[
                    dbc.Row([
                        # Left Control Panel
                        dbc.Col([
                            html.Aside(
                                dbc.Card([
                                    dbc.CardHeader(
                                        semantic_heading(
                                            [decorative_icon("bi bi-funnel me-2"), "Evaluation Filters"],
                                            level=2,
                                            visual_level=6,
                                            class_name="fw-bold text-white mb-0",
                                        ),
                                        className="bg-dark text-white",
                                    ),
                                    dbc.CardBody([
                                        html.Div([
                                            dbc.Badge(
                                                f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                                id='active-filter-badge',
                                                color="secondary",
                                                className="w-100 py-2 px-2 text-wrap fw-normal",
                                            )
                                        ], className="mb-3"),

                                        html.Label(
                                            "1. Forecast Overlay:",
                                            id="metric-toggle-label",
                                            htmlFor="metric-toggle",
                                            className="fw-bold mb-2 text-dark",
                                        ),
                                        dcc.Dropdown(
                                            id='metric-toggle',
                                            options=[
                                                {'label': 'Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                                {'label': 'Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                                {'label': 'Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                                {'label': 'Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'},
                                            ],
                                            value=DEFAULT_METRIC,
                                            clearable=False,
                                            className="mb-3",
                                        ),

                                html.Label(
                                    "Quick Jurisdiction Lookup:",
                                    id="jurisdiction-search-label",
                                    htmlFor='jurisdiction-search',
                                    className="fw-bold mb-1 text-dark",
                                ),
                                dcc.Dropdown(
                                    id='jurisdiction-search',
                                    options=build_jurisdiction_options(df),
                                    value=None,
                                    placeholder="Jump to a jurisdiction...",
                                    searchable=True,
                                    clearable=True,
                                    className="mb-3",
                                ),

                                html.Label(
                                    "1. Forecast Overlay:",
                                    id="metric-toggle-label",
                                    htmlFor="metric-toggle",
                                    className="fw-bold mb-2 text-dark",
                                ),
                                dcc.Dropdown(
                                    id='metric-toggle',
                                    options=[
                                        {'label': ' Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                        {'label': ' Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                        {'label': ' Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                        {'label': ' Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'}
                                    ],
                                    value=DEFAULT_METRIC, clearable=False, className="mb-3"
                                ),
                                        html.Fieldset(
                                            [
                                                html.Legend(
                                                    "2. Project Status:",
                                                    id="status-filter-legend",
                                                    className="fw-bold mb-2 text-dark fs-6",
                                                ),
                                                dcc.Checklist(
                                                    id='status-filter',
                                                    options=[{'label': s, 'value': s} for s in ALL_STATUSES],
                                                    value=ALL_STATUSES,
                                                    labelClassName="d-flex align-items-center mb-1 ps-1 text-dark",
                                                    inputClassName="me-2",
                                                    className="mb-3",
                                                ),
                                            ],
                                            className="border-0 p-0 m-0",
                                        ),

                                        html.Label(
                                            "3. Target Demographic:",
                                            id="demo-filter-label",
                                            htmlFor="demo-filter",
                                            className="fw-bold mb-2 text-dark",
                                        ),
                                        dcc.Dropdown(
                                            id='demo-filter',
                                            options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                            value=[],
                                            placeholder="All demographics",
                                            multi=True,
                                            className="mb-3",
                                        ),

                                        html.Label(
                                            "4. Funding Mechanism:",
                                            id="funding-filter-label",
                                            htmlFor="funding-filter",
                                            className="fw-bold mb-2 text-dark",
                                        ),
                                        dcc.Dropdown(
                                            id='funding-filter',
                                            options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                            value=[],
                                            placeholder="All funding mechanisms",
                                            multi=True,
                                            className="mb-3",
                                        ),
                                        dbc.Button(
                                            "Reset All Filters",
                                            id='reset-chart-btn',
                                            color="outline-primary",
                                            size="sm",
                                            className="w-100 mb-3",
                                        ),

                                        html.Hr(className="my-2"),
                                        html.Label(
                                            "5. Inspect Program (Keyboard):",
                                            id="program-selector-label",
                                            htmlFor="program-selector",
                                            className="fw-bold mb-2 text-dark small",
                                        ),
                                        dcc.Dropdown(
                                            id='program-selector',
                                            options=ALL_JURISDICTION_OPTIONS,
                                            placeholder="Select a jurisdiction...",
                                            className="mb-2",
                                        ),
                                        dbc.Button(
                                            "Open Program Details",
                                            id='open-details-btn',
                                            color="secondary",
                                            size="sm",
                                            className="w-100 mb-3",
                                        ),

                                html.Label(
                                    "5. Inspect Program (Keyboard):",
                                    id="program-selector-label",
                                    htmlFor="program-selector",
                                    className="fw-bold mb-2 text-dark",
                                ),
                                dcc.Dropdown(
                                    id='program-selector',
                                    options=ALL_JURISDICTION_OPTIONS,
                                    placeholder="Select a jurisdiction...",
                                    className="mb-2",
                                ),
                                dbc.Button(
                                    "Open Program Details",
                                    id='open-details-btn',
                                    color="primary",
                                    size="sm",
                                    className="w-100",
                                ),
                            ], className="bg-light")
                        ], className="shadow-sm border-0 rounded h-100 mt-4"),
                    ], **{"aria-label": "Evaluation Filters"}),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Tab 1 Filter-Reactive KPI Summary Banner
                    dbc.Row(
                        id='tab1-kpi-banner',
                        children=build_tab1_kpi_banner(df),
                        className="g-2 mt-4 mb-3",
                    ),

                    # Compact Pinned Comparison Tray
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.Div([
                                    decorative_icon("bi bi-pin-angle-fill text-primary me-2"),
                                    html.Span("Compare Tray", className="fw-bold small text-dark me-2"),
                                    dbc.Badge("0 / 4", id='pinned-count-badge', color="secondary", className="me-2"),
                                    html.Div(
                                        id='comparison-tray-chips',
                                        children=build_comparison_tray_chips([]),
                                        className="d-inline-flex flex-wrap align-items-center",
                                    ),
                                ], className="d-flex flex-wrap align-items-center gap-1"),
                                html.Div([
                                    dbc.Button(
                                        [decorative_icon("bi bi-layout-split me-1"), "Compare (0)"],
                                        id='open-compare-modal-btn',
                                        color="primary",
                                        size="sm",
                                        disabled=True,
                                        className="me-2",
                                    ),
                                    dbc.Button(
                                        "Clear",
                                        id='clear-pins-btn',
                                        color="outline-secondary",
                                        size="sm",
                                        disabled=True,
                                    ),
                                ], className="d-flex align-items-center flex-shrink-0"),
                            ], className="d-flex flex-wrap justify-content-between align-items-center gap-2"),
                            html.Div(id='comparison-tray-feedback'),
                        ], className="py-2 px-3")
                    ], id='comparison-tray-bar', className="shadow-sm border-0 rounded mb-3"),

                    # Map
                    dbc.Card([
                        dbc.CardBody([
                            accessible_graph_region(
                                dcc.Loading(
                                    id='loading-gbi-map',
                                    type='circle',
                                    color='#0f6b58',
                                    children=dcc.Graph(id='gbi-map', style={'height': '48vh', 'minHeight': '360px'}),
                                ),
                                region_label="Geographic Program Distribution Map",
                                summary_id="map-summary",
                                table_id="map-table",
                            )
                        ], className="p-2")
                    ], className="shadow-sm border-0 rounded overflow-hidden mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                                        html.Hr(className="my-2"),
                                        dbc.Button(
                                            [decorative_icon("bi bi-book me-2"), "Policy Terms & Acronym Glossary"],
                                            id="policy-glossary-toggle",
                                            color="link",
                                            size="sm",
                                            className="w-100 text-start px-0 fw-semibold text-decoration-none",
                                        ),
                                        dbc.Collapse(
                                            dbc.Card(
                                                dbc.CardBody(build_glossary_list(), className="p-2"),
                                                className="border bg-white mt-2",
                                            ),
                                            id="policy-glossary-collapse",
                                            is_open=False,
                                        ),
                                    ], className="bg-light")
                                ], className="shadow-sm border-0 rounded h-100 mt-4"),
                                **{"aria-label": "Evaluation Filters"},
                            ),
                        ], md=3),

                        # Right Multi-Chart Layout
                        dbc.Col([
                            # Active Filter Indicator Above Charts
                            html.Div([
                                dbc.Badge(
                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                    id='tab1-active-filter-badge',
                                    color="secondary",
                                    className="py-2 px-3 text-wrap fw-normal",
                                ),
                            ], className="d-flex align-items-center justify-content-between mt-4 mb-2"),

                            # Map
                            dbc.Card([
                                dbc.CardBody([
                                    accessible_graph_region(
                                        dcc.Loading(
                                            id='loading-gbi-map',
                                            type='circle',
                                            color='#0f6b58',
                                            children=dcc.Graph(id='gbi-map', style={'height': '48vh', 'minHeight': '360px'}),
                                        ),
                                        region_label="Geographic Program Distribution Map",
                                        summary_id="map-summary",
                                        table_id="map-table",
                                    )
                                ], className="p-2")
                            ], className="shadow-sm border-0 rounded overflow-hidden mb-4"),

                            # Comparative Analytics
                            dbc.Row([
                                dbc.Col([
                                    dbc.Card([
                                        dbc.CardBody([
                                            accessible_graph_region(
                                                dcc.Loading(
                                                    id='loading-funding-donut',
                                                    type='circle',
                                                    color='#0f6b58',
                                                    children=dcc.Graph(id='funding-donut', style={'height': '32vh', 'minHeight': '300px'}),
                                                ),
                                                region_label="Funding Mechanism Distribution Chart",
                                                summary_id="donut-summary",
                                                table_id="donut-table",
                                            )
                                        ], className="p-2")
                                    ], className="shadow-sm border-0 rounded")
                                ], md=4),

                                dbc.Col([
                                    dbc.Card([
                                        dbc.CardBody([
                                            accessible_graph_region(
                                                dcc.Loading(
                                                    id='loading-risk-matrix',
                                                    type='circle',
                                                    color='#0f6b58',
                                                    children=dcc.Graph(id='risk-matrix', style={'height': '36vh', 'minHeight': '320px'}),
                                                ),
                                                region_label="Strategic Evaluation Need vs. Pilot Viability Matrix",
                                                summary_id="matrix-summary",
                                                table_id="matrix-table",
                                            )
                                        ], className="p-2")
                                    ], className="shadow-sm border-0 rounded")
                                ], md=8),
                            ])
                        ], md=9)
                    ])
                ],
            ),

            # ---------------------------------------------------------
            # TAB 2: VENDOR MARKET SHARE
            # ---------------------------------------------------------
            html.Div(
                id="tab-market-panel",
                style={"display": "none"},
                children=[
                    # Read-only Active Filter Banner inheriting Tab 1 filters
                    dbc.Alert(
                        html.Div([
                            html.Div(
                                id='tab2-active-filter-summary',
                                children=build_tab2_filter_summary(ALL_STATUSES, [], [], None, TOTAL_PROGRAMS)[0],
                                className="d-flex flex-wrap align-items-center",
                            ),
                            dbc.Button(
                                "Reset All Filters",
                                id='tab2-reset-filters-btn',
                                color="outline-primary",
                                size="sm",
                                className="ms-md-3 mt-2 mt-md-0 flex-shrink-0",
                            ),
                        ], className="d-flex flex-column flex-md-row justify-content-between align-items-md-center"),
                        id='tab2-active-filter-banner',
                        color="light",
                        className="border shadow-sm mt-4 mb-0 py-2 px-3",
                    ),
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader(
                                    semantic_heading(
                                        [decorative_icon("bi bi-cpu me-2"), "Verified Intake Market Share"],
                                        level=2,
                                        visual_level=6,
                                        class_name="fw-bold text-white mb-0",
                                    ),
                                    className="bg-dark text-white",
                                ),
                                dbc.CardBody([
                                    html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                                    accessible_graph_region(
                                        dcc.Loading(
                                            id='loading-vendor-bar-chart',
                                            type='circle',
                                            color='#0f6b58',
                                            children=dcc.Graph(id='vendor-bar-chart', style={'height': '44vh', 'minHeight': '360px'}),
                                        ),
                                        region_label="Verified Intake Provider Market Share Chart",
                                        summary_id="vendor-summary",
                                        table_id="vendor-table",
                                    ),
                                ])
                            ], className="shadow-sm border-0 rounded mt-3 mb-4"),
                            dbc.Card([
                                dbc.CardHeader(
                                    semantic_heading(
                                        [decorative_icon("bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"],
                                        level=2,
                                        visual_level=6,
                                        class_name="fw-bold text-white mb-0",
                                    ),
                                    className="bg-dark text-white",
                                ),
                                dbc.CardBody([
                                    html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                                    accessible_graph_region(
                                        dcc.Loading(
                                            id='loading-disbursement-bar-chart',
                                            type='circle',
                                            color='#0f6b58',
                                            children=dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh', 'minHeight': '360px'}),
                                        ),
                                        region_label="Verified Disbursement Partner Market Share Chart",
                                        summary_id="disbursement-summary",
                                        table_id="disbursement-table",
                                    ),
                                ])
                            ], className="shadow-sm border-0 rounded mb-4"),
                        ], md=8),
                        dbc.Col([
                            dbc.Card([
                                dbc.CardHeader(
                                    semantic_heading(
                                        [decorative_icon("bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"],
                                        level=2,
                                        visual_level=6,
                                        class_name="fw-bold text-white mb-0",
                                    ),
                                    className="bg-secondary text-white",
                                ),
                                dbc.CardBody([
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
                                    html.Ul([
                                        html.Li([html.B("Why it wins: "), "Enterprise Compliance Software-as-a-Service (SaaS) provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                        html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                                    ], className="text-muted mb-2"),
                                    html.Hr(),

                                    semantic_heading("Private Philanthropic Capital", level=3, visual_level=6, class_name="fw-bold text-success"),
                                    html.Ul([
                                        html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                        html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                                    ], className="text-muted mb-2"),
                                    html.Hr(),

                                    semantic_heading("The Fintech Disbursement Layer", level=3, visual_level=6, class_name="fw-bold text-info"),
                                    html.Ul([
                                        html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                        html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                                    ], className="text-muted mb-0")
                                ])
                            ], className="shadow-sm border-0 rounded mt-3 mb-4")
                        ], md=4)
                    ])
                ],
            ),

            # ---------------------------------------------------------
            # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
            # ---------------------------------------------------------
            html.Div(
                id="tab-2-panel",
                style={"display": "none"},
                children=[
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    semantic_heading(
                                        [
                                            html.B("Complete Verified National Guaranteed Basic Income ("),
                                            _acronym_badge(
                                                "GBI",
                                                "acronym-gbi-tab3",
                                                "Guaranteed Basic Income: recurring, unconditional cash payments targeted to specific low-income or vulnerable populations.",
                                            ),
                                            html.B(") & Universal Basic Income ("),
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
                                    html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click or select any row to inspect full program intelligence.", className="text-muted small"),
                                    dbc.Button(
                                        "Open Selected Row Details",
                                        id="open-table-details-btn",
                                        color="outline-secondary",
                                        size="sm",
                                        className="mb-3",
                                    ),
                                    dash_table.DataTable(
                                        id='datatable-interactivity',
                                        columns=[
                                            {"name": "Jurisdiction", "id": "Jurisdiction"},
                                            {"name": "Status", "id": "Status"},
                                            {"name": "Intake Partner", "id": "Intake_Partner"},
                                            {"name": "Disbursement Partner", "id": "Disbursement_Partner"},
                                            {"name": "Funding", "id": "Funding_Category"},
                                            {"name": "Demographic", "id": "Demographic"},
                                            {"name": "Cohort Size", "id": "Cohort_Size", "type": "numeric"},
                                            {"name": "Monthly Disbursement", "id": "Disbursement_Monthly"},
                                            {"name": "Opportunity Score", "id": "Opportunity_Score", "type": "numeric"},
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
                                        style_table={'overflowX': 'auto'},
                                        style_cell={'fontFamily': 'system-ui', 'textAlign': 'left', 'padding': '10px'},
                                        style_data={'cursor': 'pointer'},
                                        style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'color': '#2c3e50'},
                                        style_data_conditional=[
                                            {'if': {'row_index': 'odd'}, 'backgroundColor': '#f9f9f9'}
                                        ]
                                    )
                                ])
                            ], className="shadow-sm border-0 rounded mt-4 mb-5")
                        ])
                    ])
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
            html.Div([
                html.Div([
                    dbc.Button(
                        [decorative_icon("bi bi-pin-angle me-1"), "Pin for Comparison"],
                        id="offcanvas-pin-btn",
                        color="outline-primary",
                        size="sm",
                        disabled=True,
                    ),
                    dbc.Badge("0 / 4 pinned", id="offcanvas-pin-count-badge", color="secondary", className="ms-2"),
                ], className="d-flex align-items-center justify-content-between"),
                html.Div(id="offcanvas-pin-feedback", className="mt-2"),
            ], id="offcanvas-pin-controls", className="mb-3 pb-2 border-bottom"),
            html.Div(id="offcanvas-content"),
        ],
    ),

    # Side-by-Side Comparison Modal
    dbc.Modal(
        [
            dbc.ModalHeader(
                dbc.ModalTitle([
                    decorative_icon("bi bi-layout-split me-2 text-primary"),
                    "Side-by-Side Pilot Comparison",
                ])
            ),
            dbc.ModalBody(id="comparison-modal-body"),
            dbc.ModalFooter([
                dbc.Button(
                    "Clear All Pins",
                    id="modal-clear-pins-btn",
                    color="outline-danger",
                    size="sm",
                    className="me-auto",
                ),
                dbc.Button(
                    "Close",
                    id="close-compare-modal-btn",
                    color="secondary",
                    size="sm",
                ),
            ]),
        ],
        id="comparison-modal",
        size="xl",
        scrollable=True,
        centered=True,
        is_open=False,
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})
app.layout = dbc.Container(
    [
        html.A(
            "Skip to main content",
            href="#main-content",
            className="visually-hidden-focusable btn btn-primary position-absolute top-0 start-0 m-2",
            style={"zIndex": 2000},
        ),
        dcc.Store(id="donut-funding-store", data=None),
        dcc.Store(
            id="shared-filter-store",
            data={
                "statuses": ALL_STATUSES,
                "demos": ALL_DEMOS,
                "funding": ALL_FUNDING,
                "donut_funding": None,
            },
        ),
        # GLOBAL HEADER
        html.Header(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                semantic_heading(
                                    [
                                        html.I(
                                            className="bi bi-bank me-2 text-primary",
                                            **{"aria-hidden": "true"},
                                        ),
                                        "GBI: Strategic Partnership & Evaluation Engine",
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
                                build_freshness_badges(freshness_summary),
                            ],
                            md=4,
                            className="d-flex justify-content-md-end align-items-start",
                        ),
                    ]
                ),
            ]
        ),
        # PERSISTENT ACCESSIBLE LIVE REGIONS
        live_region("dashboard-status-live", politeness="polite"),
        live_region("dashboard-alert-live", politeness="assertive"),
        live_region("vendor-status-live", politeness="polite"),
        live_region("vendor-alert-live", politeness="assertive"),
        # GLOBAL DYNAMIC KPI SUMMARY STRIP
        dbc.Row(id="kpi-summary-strip", children=build_kpi_cards(df), className="mb-3"),
        # DASHBOARD TABS NAVIGATION
        html.Nav(
            dbc.Tabs(
                [
                    dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1"),
                    dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market"),
                    dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2"),
                ],
                id="tabs",
                active_tab="tab-1",
                className="mt-2",
            ),
            **{"aria-label": "Dashboard sections"},
        ),
        # MAIN CONTENT LANDMARK WITH TAB PANELS
        html.Main(
            [
                # ---------------------------------------------------------
                # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
                # ---------------------------------------------------------
                html.Div(
                    id="tab-1-panel",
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
                                                                html.I(
                                                                    className="bi bi-funnel me-2",
                                                                    **{"aria-hidden": "true"},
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
                                                            html.Div(
                                                                [
                                                                    dbc.Badge(
                                                                        f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                                                        id="active-filter-badge",
                                                                        color="secondary",
                                                                        className="w-100 py-2 text-wrap fw-normal",
                                                                    )
                                                                ],
                                                                className="mb-3",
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
                                                                        "label": " Gap Analysis (Structural Need Index)",
                                                                        "value": "Need_Index",
                                                                    },
                                                                    {
                                                                        "label": " Launch Viability (Risk Score)",
                                                                        "value": "Viability_Score",
                                                                    },
                                                                    {
                                                                        "label": " Proactive Pipeline (Opportunity Score)",
                                                                        "value": "Opportunity_Score",
                                                                    },
                                                                    {
                                                                        "label": " Program Scale (Cohort Size Area)",
                                                                        "value": "Cohort_Size",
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
                                                                            {
                                                                                "label": f" {s}",
                                                                                "value": s,
                                                                            }
                                                                            for s in ALL_STATUSES
                                                                        ],
                                                                        value=ALL_STATUSES,
                                                                        labelStyle={
                                                                            "display": "block",
                                                                            "marginBottom": "5px",
                                                                            "color": "#2c3e50",
                                                                        },
                                                                        inputStyle={
                                                                            "marginRight": "8px"
                                                                        },
                                                                        className="mb-2",
                                                                    ),
                                                                ],
                                                                className="border-0 p-0 mb-3",
                                                            ),
                                                            html.Label(
                                                                "3. Target Demographic:",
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
                                                                value=ALL_DEMOS,
                                                                multi=True,
                                                                className="mb-3",
                                                            ),
                                                            html.Label(
                                                                "4. Funding Mechanism:",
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
                                                                value=ALL_FUNDING,
                                                                multi=True,
                                                                className="mb-2",
                                                            ),
                                                            dbc.Button(
                                                                "Reset Chart Filter",
                                                                id="reset-chart-btn",
                                                                color="outline-primary",
                                                                size="sm",
                                                                className="w-100 mb-3",
                                                            ),
                                                            html.Hr(className="my-2"),
                                                            html.Label(
                                                                "Inspect Program Details (Keyboard):",
                                                                id="program-selector-label",
                                                                htmlFor="program-selector",
                                                                className="fw-bold mb-1 text-dark small",
                                                            ),
                                                            dcc.Dropdown(
                                                                id="program-selector",
                                                                options=[
                                                                    {"label": j, "value": j}
                                                                    for j in sorted(
                                                                        df["Jurisdiction"].unique()
                                                                    )
                                                                ],
                                                                placeholder="Select a jurisdiction...",
                                                                className="mb-2",
                                                            ),
                                                            dbc.Button(
                                                                "Open Program Details",
                                                                id="open-details-btn",
                                                                color="primary",
                                                                size="sm",
                                                                className="w-100",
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
                                        # Map
                                        dbc.Card(
                                            [
                                                dbc.CardBody(
                                                    [
                                                        html.Div(
                                                            [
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
                                                                )
                                                            ],
                                                            role="region",
                                                            **{
                                                                "aria-label": "Geographic map of guaranteed income programs"
                                                            },
                                                        )
                                                    ],
                                                    className="p-0",
                                                )
                                            ],
                                            className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4",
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
                                                                                        "height": "38vh",
                                                                                        "minHeight": "300px",
                                                                                    },
                                                                                    className="flex-grow-1",
                                                                                ),
                                                                            ),
                                                                            region_label="Funding Mechanism Distribution Chart",
                                                                            summary_id="donut-summary",
                                                                            table_id="donut-table",
                                                                        )
                                                                    ],
                                                                    className="p-2 d-flex flex-column",
                                                                        html.Div(
                                                                            [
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
                                                                                )
                                                                            ],
                                                                            role="region",
                                                                            **{
                                                                                "aria-label": "Funding distribution donut chart"
                                                                            },
                                                                        )
                                                                    ],
                                                                    className="p-1",
                                                                )
                                                            ],
                                                            className="shadow-sm border-0 rounded h-100",
                                                        )
                                                    ],
                                                    md=4,
                                                    className="mb-4 mb-md-0",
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
                                                                                        "height": "38vh",
                                                                                        "minHeight": "320px",
                                                                                    },
                                                                                    className="flex-grow-1",
                                                                                ),
                                                                            ),
                                                                            region_label="Strategic Evaluation Need vs. Pilot Viability Matrix",
                                                                            summary_id="matrix-summary",
                                                                            table_id="matrix-table",
                                                                        )
                                                                    ],
                                                                    className="p-2 d-flex flex-column",
                                                                        html.Div(
                                                                            [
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
                                                                                )
                                                                            ],
                                                                            role="region",
                                                                            **{
                                                                                "aria-label": "Strategic evaluation need versus viability scatter chart"
                                                                            },
                                                                        )
                                                                    ],
                                                                    className="p-1",
                                                                )
                                                            ],
                                                            className="shadow-sm border-0 rounded h-100",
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
                    style={"display": "none"},
                    children=[
                        dbc.Row(
                            [
                                dbc.Col(
                                    [
                                        dbc.Card(
                                            [
                                                dbc.CardHeader(
                                                    semantic_heading(
                                                        [
                                                            html.I(
                                                                className="bi bi-cpu me-2",
                                                                **{"aria-hidden": "true"},
                                                            ),
                                                            "Verified Intake Market Share",
                                                        ],
                                                        id="vendor-chart-header",
                                                        level=2,
                                                        visual_level=6,
                                                        class_name="fw-bold text-white mb-0",
                                                    ),
                                                    className="bg-dark text-white",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        html.P(
                                                            "Analyzing verified technology platforms managing municipal guaranteed income pilot intake.",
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
                                                                        "width": "100%",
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
                                            className="shadow-sm border-0 rounded mt-4 mb-4",
                                        ),
                                        dbc.Card(
                                            [
                                                dbc.CardHeader(
                                                    semantic_heading(
                                                        [
                                                            decorative_icon(
                                                                "bi bi-credit-card-2-front me-2"
                                                            ),
                                                            "Verified Disbursement Partner Share",
                                                        ],
                                                        level=2,
                                                        visual_level=6,
                                                        class_name="fw-bold text-white mb-0",
                                                    ),
                                                    className="bg-dark text-white",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        html.P(
                                                            "Comparing verified fintech and disbursement partners executing direct cash transfers.",
                                                            className="text-muted small mb-2",
                                                        ),
                                                        accessible_graph_region(
                                                            dcc.Loading(
                                                                id="loading-disbursement-bar-chart",
                                                                type="circle",
                                                                color="#0f6b58",
                                                                children=dcc.Graph(
                                                                    id="disbursement-bar-chart",
                                                                    style={
                                                                        "width": "100%",
                                                                        "minHeight": "360px",
                                                                    },
                                                        html.Div(
                                                            [
                                                                html.P(
                                                                    "Analyzing verified technology platforms managing municipal guaranteed income pilot intake.",
                                                                    id="vendor-chart-subtitle",
                                                                    className="text-muted small mb-0",
                                                                ),
                                                                html.Div(
                                                                    [
                                                                        html.Span(
                                                                            "Partner Layer:",
                                                                            className="small fw-semibold text-dark me-2",
                                                                        ),
                                                                        dbc.RadioItems(
                                                                            id="partner-layer-selector",
                                                                            options=[
                                                                                {
                                                                                    "label": "Intake Partner",
                                                                                    "value": "Intake_Partner",
                                                                                },
                                                                                {
                                                                                    "label": "Disbursement Partner",
                                                                                    "value": "Disbursement_Partner",
                                                                                },
                                                                            ],
                                                                            value="Intake_Partner",
                                                                            inline=True,
                                                                            className="btn-group",
                                                                            inputClassName="btn-check",
                                                                            labelClassName="btn btn-sm btn-outline-primary",
                                                                            labelCheckedClassName="active",
                                                                        ),
                                                                    ],
                                                                    className="d-flex align-items-center flex-wrap gap-1",
                                                                ),
                                                            ],
                                                            className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3",
                                                        ),
                                                        html.Div(
                                                            [
                                                                dcc.Loading(
                                                                    id="loading-vendor-bar-chart",
                                                                    type="circle",
                                                                    color="#0f6b58",
                                                                    children=dcc.Graph(
                                                                        id="vendor-bar-chart",
                                                                        style={
                                                                            "height": "55vh",
                                                                            "minHeight": "360px",
                                                                        },
                                                                    ),
                                                                )
                                                            ],
                                                            role="region",
                                                            **{
                                                                "aria-label": "Verified partner market share bar chart"
                                                            },
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="shadow-sm border-0 rounded mt-4 mb-4",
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
                                                            html.I(
                                                                className="bi bi-journal-text me-2",
                                                                **{"aria-hidden": "true"},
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
                                                            "Public Treasury Funds (ARPA)",
                                                            level=3,
                                                            visual_level=6,
                                                            class_name="fw-bold text-primary",
                                                        ),
                                                        html.Ul(
                                                            [
                                                                html.Li(
                                                                    [
                                                                        html.B("Why it wins: "),
                                                                        "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks.",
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
                                            className="shadow-sm border-0 rounded mt-4 mb-4",
                                        )
                                    ],
                                    md=4,
                                ),
                            ]
                        )
                    ],
                ),
                # ---------------------------------------------------------
                # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
                # ---------------------------------------------------------
                html.Div(
                    id="tab-2-panel",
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
                                                            html.B(
                                                                "Complete Verified National Pilot Database"
                                                            ),
                                                            id="directory-table-heading",
                                                            level=2,
                                                            visual_level=5,
                                                        ),
                                                        html.P(
                                                            "Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.",
                                                            className="text-muted small mb-3",
                                                        ),
                                                        html.Div(
                                                            [
                                                                dbc.Badge(
                                                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                                                    id="directory-filter-badge",
                                                                    color="secondary",
                                                                    className="py-2 px-3 fw-normal text-wrap",
                                                                ),
                                                                dbc.Button(
                                                                    [
                                                                        html.I(
                                                                            className="bi bi-arrow-counterclockwise me-1",
                                                                            **{
                                                                                "aria-hidden": "true"
                                                                            },
                                                                        ),
                                                                        "Reset All Filters",
                                                                    ],
                                                                    id="directory-reset-btn",
                                                                    color="outline-primary",
                                                                    size="sm",
                                                                ),
                                                            ],
                                                            className="d-flex flex-wrap justify-content-between align-items-center gap-2 mb-3 p-2 bg-light rounded border",
                                                        ),
                                                        dash_table.DataTable(
                                                            id="datatable-interactivity",
                                                            columns=[
                                                                {
                                                                    "name": "Jurisdiction",
                                                                    "id": "Jurisdiction",
                                                                },
                                                                {"name": "Status", "id": "Status"},
                                                                {
                                                                    "name": "Timeline",
                                                                    "id": "Timeline",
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
                                                            ],
                                                            data=build_table_records(df),
                                                            row_selectable="single",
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
                                                                "fontFamily": 'var(--bs-body-font-family, "Lato", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif)',
                                                                "fontSize": "0.9rem",
                                                                "color": "var(--bs-body-color, #212529)",
                                                                "backgroundColor": "var(--bs-body-bg, #ffffff)",
                                                                "borderColor": "var(--bs-border-color, #dee2e6)",
                                                                "textAlign": "left",
                                                                "padding": "10px",
                                                                "minWidth": "120px",
                                                                "whiteSpace": "normal",
                                                                "height": "auto",
                                                            },
                                                            style_cell_conditional=[
                                                                {
                                                                    "if": {
                                                                        "column_id": "Jurisdiction"
                                                                    },
                                                                    "minWidth": "200px",
                                                                    "fontWeight": "600",
                                                                },
                                                                {
                                                                    "if": {"column_id": "Timeline"},
                                                                    "minWidth": "150px",
                                                                },
                                                                {
                                                                    "if": {
                                                                        "column_id": "Disbursement_Monthly"
                                                                    },
                                                                    "minWidth": "160px",
                                                                },
                                                                {
                                                                    "if": {
                                                                        "column_id": "Opportunity_Score"
                                                                    },
                                                                    "minWidth": "130px",
                                                                    "textAlign": "right",
                                                                },
                                                                {
                                                                    "if": {
                                                                        "column_id": "Effectiveness_Score"
                                                                    },
                                                                    "minWidth": "140px",
                                                                    "textAlign": "right",
                                                                },
                                                                {
                                                                    "if": {
                                                                        "column_id": "Cohort_Size"
                                                                    },
                                                                    "minWidth": "110px",
                                                                    "textAlign": "right",
                                                                },
                                                            ],
                                                            style_data={"cursor": "pointer"},
                                                            style_header={
                                                                "fontFamily": 'var(--bs-body-font-family, "Lato", -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif)',
                                                                "backgroundColor": "var(--bs-light, #ecf0f1)",
                                                                "fontWeight": "bold",
                                                                "color": "var(--bs-dark, #2c3e50)",
                                                                "borderBottom": "2px solid var(--bs-border-color, #dee2e6)",
                                                            },
                                                            style_data_conditional=[
                                                                {
                                                                    "if": {"row_index": "odd"},
                                                                    "backgroundColor": "var(--bs-tertiary-bg, #f8f9fa)",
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
            id="main-content",
            tabIndex="-1",
        ),
        # Offcanvas Side Panel
        dbc.Offcanvas(
            id="offcanvas-details",
            title="Program Intelligence Details",
            is_open=False,
            placement="end",
            style={"width": "min(480px, 100vw)", "maxWidth": "100vw"},
            children=[html.Div(id="offcanvas-content")],
        ),
    ],
    fluid=True,
    style={"backgroundColor": "#f8f9fa", "minHeight": "100vh"},
)


# ---------------------------------------------------------
# 3. Callbacks & Interactivity
# ---------------------------------------------------------


@app.callback(
    [Output("tab-1-panel", "style"),
     Output("tab-market-panel", "style"),
     Output("tab-2-panel", "style")],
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
    Output("policy-glossary-collapse", "is_open"),
    [Input("policy-glossary-toggle", "n_clicks")],
    [State("policy-glossary-collapse", "is_open")],
    prevent_initial_call=True,
)
def toggle_policy_glossary(n_clicks, is_open):
    if not n_clicks:
        return is_open
    return not is_open
@app.callback(
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks'),
     Input('tab2-reset-filters-btn', 'n_clicks')],
@app.callback(
    [
        Output("metric-toggle", "value"),
        Output("status-filter", "value"),
        Output("demo-filter", "value"),
        Output("funding-filter", "value"),
        Output("funding-donut", "clickData"),
    ],
    [Input("reset-chart-btn", "n_clicks"), Input("directory-reset-btn", "n_clicks")],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks, directory_reset_clicks=None):
    if not reset_clicks and not directory_reset_clicks:
def reset_all_filters(reset_clicks, tab2_reset_clicks=None):
    if not reset_clicks and not tab2_reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, [], [], None


@app.callback(
    Output('funding-filter', 'value', allow_duplicate=True),
    [Input('funding-donut', 'clickData')],
    [State('funding-filter', 'value')],
    prevent_initial_call=True,
)
def sync_funding_from_donut(donut_click, current_funding):
    if not isinstance(donut_click, dict):
        return dash.no_update
    points = donut_click.get('points') or []
    if not points or not isinstance(points[0], dict):
        return dash.no_update
    clicked_category = points[0].get('label')
    if not clicked_category or list(current_funding or []) == [clicked_category]:
        return dash.no_update
    return [clicked_category]


def sync_funding_filter(donut_click, reset_clicks, current_funding):
    """Helper syncing funding-filter from donut click or reset trigger."""
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update
    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    if trigger_id == 'reset-chart-btn' and reset_clicks:
        return []
    if trigger_id == 'funding-donut':
        return sync_funding_from_donut(donut_click, current_funding)
    return dash.no_update


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color'),
     Output('tab1-active-filter-badge', 'children'),
     Output('tab1-active-filter-badge', 'color'),
     Output('tab2-active-filter-summary', 'children'),
     Output('tab2-active-filter-banner', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')]
)
def update_kpi_and_badges_callback(selected_statuses, selected_demos, selected_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, None, len(filtered_df)
    )
    tab2_summary, tab2_color = build_tab2_filter_summary(
        selected_statuses, selected_demos, selected_funding, None, len(filtered_df)
    )
    return (
        kpi_children,
        badge_text,
        badge_color,
        badge_text,
        badge_color,
        tab2_summary,
        tab2_color,
    )


def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    Output("donut-funding-store", "data"),
    [
        Input("funding-donut", "clickData"),
        Input("funding-filter", "value"),
        Input("reset-chart-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    triggered_prop = ctx.triggered_id
def sync_donut_selection(donut_click, selected_funding, reset_clicks, directory_reset_clicks=None):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None

    if triggered_prop == "funding-donut" and isinstance(donut_click, dict):
        points = donut_click.get("points") or []
        if points and isinstance(points[0], dict) and points[0].get("label"):
            return points[0]["label"]
    return None


@app.callback(
    Output("shared-filter-store", "data"),
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
    ],
)
def sync_shared_filter_state(selected_statuses, selected_demos, selected_funding, donut_funding):
    return {
        "statuses": list(selected_statuses) if selected_statuses else [],
        "demos": list(selected_demos) if selected_demos else [],
        "funding": list(selected_funding) if selected_funding else [],
        "donut_funding": donut_funding if _is_populated(donut_funding) else None,
    }


@app.callback(
    [
        Output("kpi-summary-strip", "children"),
        Output("active-filter-badge", "children"),
        Output("active-filter-badge", "color"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
    ],
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


def sync_funding_filter(donut_click, reset_clicks, current_funding):
    triggered_prop = ctx.triggered_id

    if triggered_prop == "reset-chart-btn":
        return ALL_FUNDING

    if triggered_prop == "funding-donut" and isinstance(donut_click, dict):
        points = donut_click.get("points") or []
        if points and isinstance(points[0], dict) and points[0].get("label"):
            label = points[0]["label"]
            if current_funding == [label]:
                return dash.no_update
            return [label]

    return dash.no_update


def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
def render_vendor_chart(
    active_tab,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    partner_column="Intake_Partner",
):
    if active_tab != "tab-market":
        return dash.no_update, dash.no_update, dash.no_update

    layer = partner_column if partner_column in PARTNER_LAYER_CONFIG else "Intake_Partner"
    cfg = PARTNER_LAYER_CONFIG[layer]

    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    valid_df = filtered_df[
        filtered_df[layer].notna()
        & (~filtered_df[layer].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    fig = build_partner_bar_chart(
        filtered_df,
        column="Intake_Partner",
        title="Verified Market Share: Guaranteed Income Intake Providers",
        partner_label="Intake Partner",
        color_sequence=[INTAKE_BAR_COLOR],
    )
    if valid_df.empty:
        alert_msg = (
            "No verified intake providers match the current filters "
            "(all matching programs have Unknown or Pending RFP intake partners)."
            if not filtered_df.empty
            else "No verified intake providers match the current filters."
        column=layer,
        title=cfg["title"],
        partner_label=cfg["partner_label"],
        color_sequence=cfg["color_sequence"],
    )
    if valid_df.empty:
        empty_noun = (
            "intake providers" if layer == "Intake_Partner" else f"{cfg['partner_label'].lower()}s"
        )
        return (
            fig,
            "",
            alert_msg,
            f"No verified {empty_noun} match the current filters.",
        )

    provider_count = valid_df[layer].nunique()
    status_msg = (
        f"Vendor market share chart updated: showing {len(valid_df)} verified pilots "
        f"across {provider_count} {cfg['partner_label'].lower()}s."
    )
    return fig, status_msg, ""


@app.callback(
    [Output('vendor-summary', 'children'),
     Output('vendor-table', 'children'),
     Output('disbursement-summary', 'children'),
     Output('disbursement-table', 'children')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')],
    [
        Output("vendor-summary", "children"),
        Output("vendor-table", "children"),
        Output("disbursement-summary", "children"),
        Output("disbursement-table", "children"),
    ],
    [
        Input("tabs", "active_tab"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
    ],
)
def update_vendor_a11y_summary(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding=None
):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )

    valid_intake = filtered_df[
        filtered_df["Intake_Partner"].notna()
        & (~filtered_df["Intake_Partner"].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    intake_counts = (
        valid_intake.groupby("Intake_Partner")
        .size()
        .reset_index(name="Program Count")
        .sort_values(by=["Program Count", "Intake_Partner"], ascending=[False, True])
        if not valid_intake.empty
        else pd.DataFrame(columns=["Intake_Partner", "Program Count"])
    )
    intake_summary = render_summary_text(
        f"Showing {len(valid_intake)} verified pilots across {len(intake_counts)} intake providers."
        if not valid_intake.empty
        else "No verified intake providers match the current filters."
    )
    intake_table = render_accessible_table(
        intake_counts,
        caption="Verified Intake Providers",
        columns=[("Intake_Partner", "Intake Partner"), ("Program Count", "Verified Pilots")],
    )

    valid_disb = filtered_df[
        filtered_df["Disbursement_Partner"].notna()
        & (
            ~filtered_df["Disbursement_Partner"]
            .astype(str)
            .str.strip()
            .isin(EXCLUDED_PARTNERS | {""})
        )
    ]
    disb_counts = (
        valid_disb.groupby("Disbursement_Partner")
        .size()
        .reset_index(name="Program Count")
        .sort_values(by=["Program Count", "Disbursement_Partner"], ascending=[False, True])
        if not valid_disb.empty
        else pd.DataFrame(columns=["Disbursement_Partner", "Program Count"])
    )
    disb_summary = render_summary_text(
        f"Showing {len(valid_disb)} verified pilots across {len(disb_counts)} disbursement partners."
        if not valid_disb.empty
        else "No verified disbursement partners match the current filters."
    )
    disb_table = render_accessible_table(
        disb_counts,
        caption="Verified Disbursement Partners",
        columns=[
            ("Disbursement_Partner", "Disbursement Partner"),
            ("Program Count", "Verified Pilots"),
        ],
    )

    return intake_summary, intake_table, disb_summary, disb_table


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure'),
     Output('vendor-status-live', 'children'),
     Output('vendor-alert-live', 'children')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')]
)
def _render_vendor_charts_callback(active_tab, selected_statuses, selected_demos, selected_funding):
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
    layer = partner_layer if partner_layer in PARTNER_LAYER_CONFIG else "Intake_Partner"
    cfg = PARTNER_LAYER_CONFIG[layer]
    header = [html.I(className=cfg["icon"], **{"aria-hidden": "true"}), cfg["header"]]
    subtitle = cfg["subtitle"]

    state = filter_state or {}
    statuses = state.get("statuses", ALL_STATUSES)
    demos = state.get("demos", ALL_DEMOS)
    funding = state.get("funding", ALL_FUNDING)
    donut_funding = state.get("donut_funding")

    fig, status_msg, alert_msg = render_vendor_chart(
        active_tab,
        statuses,
        demos,
        funding,
        donut_funding=donut_funding,
        partner_column=layer,
def _render_vendor_charts_callback(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
):
    fig_intake, fig_disbursement = render_vendor_charts(
        active_tab, selected_statuses, selected_demos, selected_funding
    )
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding)
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    valid_intake = filtered_df[
        filtered_df["Intake_Partner"].notna()
        & (~filtered_df["Intake_Partner"].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {""}))
    ]
    if valid_intake.empty:
        status_msg = ""
        alert_msg = (
            "No verified intake providers match the current filters "
            "(all matching programs have Unknown or Pending RFP intake partners)."
            if not filtered_df.empty
            else "No verified intake providers match the current filters."
        )
    else:
        status_msg = (
            f"Vendor market share chart updated: showing {len(valid_intake)} verified pilots "
            f"across {valid_intake['Intake_Partner'].nunique()} intake providers."
        )
        alert_msg = ""
    return fig_intake, fig_disbursement, status_msg, alert_msg
    return fig, header, subtitle, status_msg, alert_msg


def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding=None):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
def render_vendor_charts(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column="Intake_Partner",
        title="Verified Market Share: Guaranteed Income Intake Providers",
        partner_label="Intake Partner",
        color_sequence=[INTAKE_BAR_COLOR],
        title=PARTNER_LAYER_CONFIG["Intake_Partner"]["title"],
        partner_label=PARTNER_LAYER_CONFIG["Intake_Partner"]["partner_label"],
        color_sequence=PARTNER_LAYER_CONFIG["Intake_Partner"]["color_sequence"],
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column="Disbursement_Partner",
        title="Verified Market Share: Fintech & Disbursement Partners",
        partner_label="Disbursement Partner",
        color_sequence=[DISBURSEMENT_BAR_COLOR],
        title=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["title"],
        partner_label=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["partner_label"],
        color_sequence=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["color_sequence"],
    )
    return fig_intake, fig_disbursement


def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding=None):
@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    [Output("datatable-interactivity", "data"), Output("datatable-interactivity", "page_current")],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
    ],
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    return build_table_records(filtered_df), 0


@app.callback(
    [Output('map-summary', 'children'),
     Output('map-table', 'children'),
     Output('donut-summary', 'children'),
     Output('donut-table', 'children'),
     Output('matrix-summary', 'children'),
     Output('matrix-table', 'children'),
     Output('program-selector', 'options')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')],
    [
        Output("datatable-interactivity", "data"),
        Output("datatable-interactivity", "page_current"),
        Output("directory-filter-badge", "children"),
        Output("directory-filter-badge", "color"),
    ],
    [Input("shared-filter-store", "data")],
)
def sync_directory_from_filter_store(filter_state):
    state = filter_state or {}
    statuses = state.get("statuses", ALL_STATUSES)
    demos = state.get("demos", ALL_DEMOS)
    funding = state.get("funding", ALL_FUNDING)
    donut_funding = state.get("donut_funding")
    records, page = update_directory_table(statuses, demos, funding, donut_funding)
    badge_text, badge_color = build_active_filter_badge(
        statuses, demos, funding, donut_funding, len(records)
    )
    return records, page, badge_text, badge_color


def sync_funding_filter(donut_click, reset_clicks, current_funding):
    ctx = dash.callback_context
    triggered = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None
    if triggered == "reset-chart-btn" and reset_clicks:
        return ALL_FUNDING
    if triggered == "funding-donut" and isinstance(donut_click, dict):
        points = donut_click.get("points") or []
        if points and isinstance(points[0], dict) and points[0].get("label"):
            label = points[0]["label"]
            if current_funding == [label]:
                return dash.no_update
            return [label]
    return dash.no_update


def build_dashboard_a11y_summaries(filtered_df, selected_metric=DEFAULT_METRIC):
    """Build accessible text summaries and companion tables for Tab 1 charts."""
    metric = selected_metric or DEFAULT_METRIC
    metric_label = METRIC_LEGEND_LABELS.get(metric, metric)
    count = len(filtered_df)
    map_summary = html.P(
        f"Map showing {count} guaranteed income programs colored by {metric_label}."
    )
    map_table = dbc.Table.from_dataframe(
        filtered_df[["Jurisdiction", "Status", metric]].head(10),
        striped=True,
        bordered=True,
        hover=True,
        size="sm",
    )

    funding_counts = filtered_df.groupby("Funding_Category").size().reset_index(name="Programs")
    donut_summary = html.P(
        f"Funding distribution across {len(funding_counts)} funding categories covering {count} programs."
    )
    donut_table = dbc.Table.from_dataframe(
        funding_counts, striped=True, bordered=True, hover=True, size="sm"
    )

    matrix_summary = html.P(
        f"Strategic evaluation scatter plot comparing Structural Need and Launch Viability for {count} programs."
    )
    matrix_table = dbc.Table.from_dataframe(
        filtered_df[
            ["Jurisdiction", "Status", "Need_Index", "Viability_Score", "Cohort_Size"]
        ].head(10),
        striped=True,
        bordered=True,
        hover=True,
        size="sm",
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
    summary = html.P(
        f"{cfg['partner_label']} share across {len(valid_df)} verified pilots and {len(counts)} providers."
    )
    table = dbc.Table.from_dataframe(counts, striped=True, bordered=True, hover=True, size="sm")
    return summary, table


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure'),
     Output('tab1-kpi-banner', 'children'),
     Output('jurisdiction-search', 'options'),
     Output('dashboard-status-live', 'children'),
     Output('dashboard-alert-live', 'children')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value')]
    [
        Output("gbi-map", "figure"),
        Output("funding-donut", "figure"),
        Output("risk-matrix", "figure"),
        Output("dashboard-status-live", "children"),
        Output("dashboard-alert-live", "children"),
    ],
    [
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("donut-funding-store", "data"),
        Input("reset-chart-btn", "n_clicks"),
    ],
)
def _update_dashboards_callback(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    reset_clicks=None,
):
    fig_map, fig_donut, fig_matrix, status_msg, alert_msg = update_dashboards(
def _update_dashboards_callback(selected_metric, selected_statuses, selected_demos, selected_funding):
    return update_dashboards(
        selected_metric,
        selected_statuses,
        selected_demos,
        selected_funding,
        donut_funding,
        reset_clicks,
    )
    effective_donut = donut_funding
    if isinstance(donut_funding, dict):
        points = donut_funding.get('points') or []
        effective_donut = points[0].get('label') if points and isinstance(points[0], dict) else None
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, effective_donut)
    return (
        fig_map,
        fig_donut,
        fig_matrix,
        build_tab1_kpi_banner(filtered_df),
        build_jurisdiction_options(filtered_df),
        status_msg,
        alert_msg,
        donut_funding=None,
        reset_clicks=0,
    )


def update_dashboards(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=_UNSET,
    reset_clicks=_UNSET,
):
    return_program_options = donut_funding is _UNSET and reset_clicks is _UNSET
    include_live_status = reset_clicks is not _UNSET
    include_program_options = donut_funding is _UNSET and reset_clicks is _UNSET
    selected_metric = selected_metric or DEFAULT_METRIC
    effective_donut = None if donut_funding is _UNSET else donut_funding
    if isinstance(effective_donut, dict):
        points = effective_donut.get("points") or []
        effective_donut = points[0].get("label") if points and isinstance(points[0], dict) else None

    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, effective_donut)
    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, effective_donut
    )
    current_label = METRIC_LEGEND_LABELS.get(selected_metric, "Value")
    program_options = [
        {"label": j, "value": j} for j in sorted(filtered_df["Jurisdiction"].unique())
    ]

    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        if include_live_status:
            return (
                fig_map,
                fig_donut,
                fig_matrix,
                "",
                "No programs match the current filter selection. Strategic evaluation charts are empty.",
            )
        if return_program_options:
            return fig_map, fig_donut, fig_matrix, program_options
        return fig_map, fig_donut, fig_matrix

    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)
    map_custom_data = ['Status', 'Cohort_Size', 'Opportunity_Score', 'Need_Index', 'Viability_Score']

    if selected_metric == "Cohort_Size":
        filtered_df["Visual_Size"] = np.sqrt(filtered_df["Cohort_Size"].replace(0, 10)) + 4
        size_col = "Visual_Size"
        color_col = "Cohort_Size"
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ["Status", "Cohort_Size"]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    elif selected_metric == 'Need_Index':
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds"
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[3]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    elif selected_metric == 'Viability_Score':
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Viridis"
        max_map_size = 20
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[4]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Plasma"
        max_map_size = 20
        color_scale = (
            "Reds"
            if selected_metric == "Need_Index"
            else "Viridis"
            if selected_metric == "Viability_Score"
            else "Plasma"
        )
        max_map_size = 20
        map_custom_data = ["Status", "Cohort_Size", selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df,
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
        marker={"opacity": 0.85},
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        autosize=True,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    # 2. Donut Chart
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
        margin={"r": 10, "t": 40, "l": 10, "b": 40},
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

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', symbol='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size', 'Status', 'Opportunity_Score'],
        title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_map=STATUS_COLOR_MAP,
        symbol_map=STATUS_SYMBOL_MAP,
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_matrix.update_traces(
        marker=dict(line=dict(color='#222222', width=1.5), opacity=0.9),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Status: %{customdata[2]}<br>"
            "Structural Need: %{x}<br>"
            "Launch Viability: %{y}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[3]}<extra></extra>"
        )
    status_color_map = {
        "Active Pilot": "#005a9c",
        "Target Opportunity": "#c43e00",
        "Completed": "#007256",
        "Banned / Blocked": "#6b3fa0",
    }
    status_symbol_map = {
        "Active Pilot": "circle",
        "Target Opportunity": "diamond",
        "Completed": "square",
        "Banned / Blocked": "triangle-up",
    }
    filtered_df.loc[:, "Bubble_Size"] = filtered_df["Cohort_Size"].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df,
        x="Need_Index",
        y="Viability_Score",
        color="Status",
        symbol="Status",
        size="Bubble_Size",
        hover_name="Jurisdiction",
        custom_data=["Jurisdiction", "Cohort_Size"],
        title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={
            "Need_Index": "Structural Need (0-100)",
            "Viability_Score": "Launch Viability (0-100)",
        },
        color_discrete_map=STATUS_COLOR_MAP,
        symbol_map=STATUS_SYMBOL_MAP,
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
        color_discrete_map=status_color_map,
        symbol_map=status_symbol_map,
    )
    fig_matrix.update_traces(
        marker={"line": {"width": 1.5, "color": "#222222"}, "opacity": 0.9},
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>",
    )
    fig_matrix.update_layout(
        autosize=True,
        margin={"r": 20, "t": 40, "l": 20, "b": 50},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.22, "xanchor": "center", "x": 0.5},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        legend={"orientation": "h", "yanchor": "top", "y": -0.28, "xanchor": "center", "x": 0.5},
    )

    if include_live_status:
        status_msg = (
            f"Dashboard updated ({current_label}): showing {len(filtered_df)} programs "
            f"across {filtered_df['Funding_Category'].nunique()} funding categories."
        )
        return fig_map, fig_donut, fig_matrix, status_msg, ""

    if return_program_options:
        return fig_map, fig_donut, fig_matrix, program_options

    return fig_map, fig_donut, fig_matrix


@app.callback(
    Output("program-selector", "options"),
    [Input("shared-filter-store", "data")],
)
def sync_program_selector_options(filter_state):
    state = filter_state or {}
    filtered_df = filter_dataframe(
        state.get("statuses", ALL_STATUSES),
        state.get("demos", ALL_DEMOS),
        state.get("funding", ALL_FUNDING),
        state.get("donut_funding"),
    )
    return [{"label": j, "value": j} for j in sorted(filtered_df["Jurisdiction"].unique())]


def display_selected_jurisdiction(selected_jurisdiction, is_open):
    return fig_map, fig_donut, fig_matrix


def display_selected_jurisdiction(selected_jurisdiction, is_open=False):
    """Open the offcanvas detail drawer for a keyboard-selected jurisdiction."""
    if not _is_populated(selected_jurisdiction):
        return is_open, dash.no_update
    matching_rows = df[df["Jurisdiction"] == selected_jurisdiction]
    if matching_rows.empty:
        return is_open, dash.no_update
    return True, build_offcanvas_content(matching_rows.iloc[0])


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
    if trigger_id == 'gbi-map' and isinstance(map_click, dict):
        points = map_click.get('points') or []
        if points and isinstance(points[0], dict):
            loc_name = points[0].get('hovertext')
    elif trigger_id == 'risk-matrix' and isinstance(matrix_click, dict):
        points = matrix_click.get('points') or []
        if points and isinstance(points[0], dict):
            customdata = points[0].get('customdata') or []
            if customdata:
                loc_name = customdata[0]
    elif trigger_id == 'datatable-interactivity' and isinstance(active_cell, dict):
        loc_name = active_cell.get('row_id')
        if not loc_name:
            rows = derived_viewport_data if derived_viewport_data is not None else table_data
            row_idx = active_cell.get('row')
            if isinstance(rows, list) and isinstance(row_idx, int):
                if derived_viewport_data is not None:
                    if 0 <= row_idx < len(rows) and isinstance(rows[row_idx], dict):
                        loc_name = rows[row_idx].get('Jurisdiction')
                else:
                    absolute_idx = (page_current or 0) * (page_size or 15) + row_idx
                    if 0 <= absolute_idx < len(rows) and isinstance(rows[absolute_idx], dict):
                        loc_name = rows[absolute_idx].get('Jurisdiction')
    elif trigger_id == 'jurisdiction-search' and _is_populated(jurisdiction_search):
        loc_name = str(jurisdiction_search).strip()
    return loc_name


@app.callback(
    [Output("offcanvas-details", "is_open"), Output("offcanvas-content", "children")],
    [Input("gbi-map", "clickData"),
     Input("risk-matrix", "clickData"),
     Input("datatable-interactivity", "active_cell")],
    [State("offcanvas-details", "is_open"),
     State("datatable-interactivity", "derived_viewport_data"),
     State("datatable-interactivity", "data")]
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

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].rsplit('.', 1)[0]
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

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)


@app.callback(
    [
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
    ],
    [Input("open-details-btn", "n_clicks"), Input("datatable-interactivity", "selected_rows")],
    [
        State("offcanvas-details", "is_open"),
        State("program-selector", "value"),
        State("datatable-interactivity", "derived_virtual_data"),
        State("datatable-interactivity", "data"),
    ],
    prevent_initial_call=True,
)
def _keyboard_program_details_callback(
    open_btn_clicks,
    selected_rows,
    is_open,
    selected_program,
    derived_virtual_data,
    table_data,
):
    rows = derived_virtual_data if isinstance(derived_virtual_data, list) else table_data
    return display_keyboard_program_details(
        open_btn_clicks=open_btn_clicks,
        selected_rows=selected_rows,
        open_table_btn_clicks=None,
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
    trigger_id = ctx.triggered_id
    if not trigger_id:
        return is_open, dash.no_update

    loc_name = None
    if trigger_id == "open-details-btn" and open_btn_clicks and _is_populated(selected_program):
        loc_name = selected_program
    elif trigger_id in ("datatable-interactivity", "open-table-details-btn") and selected_rows:
        row_idx = selected_rows[0]
        if (
            isinstance(table_data, list)
            and isinstance(row_idx, int)
            and 0 <= row_idx < len(table_data)
        ):
            loc_name = table_data[row_idx].get("Jurisdiction")

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update
    return True, build_offcanvas_content(matching_rows.iloc[0])


@app.callback(
    [Output("offcanvas-details", "is_open", allow_duplicate=True),
     Output("offcanvas-content", "children", allow_duplicate=True)],
    [Input("jurisdiction-search", "value")],
    prevent_initial_call=True,
)
def open_offcanvas_from_search(jurisdiction_search):
    if not _is_populated(jurisdiction_search):
        return dash.no_update, dash.no_update

    matching_rows = df[df['Jurisdiction'] == str(jurisdiction_search).strip()]
    if matching_rows.empty:
        return dash.no_update, dash.no_update

    return True, build_offcanvas_content(matching_rows.iloc[0])


@app.callback(
    Output("active-jurisdiction-store", "data"),
    [Input("gbi-map", "clickData"),
     Input("risk-matrix", "clickData"),
     Input("datatable-interactivity", "active_cell"),
     Input("jurisdiction-search", "value"),
     Input("open-details-btn", "n_clicks"),
     Input("datatable-interactivity", "selected_rows"),
     Input("open-table-details-btn", "n_clicks")],
    [State("datatable-interactivity", "derived_viewport_data"),
     State("datatable-interactivity", "data"),
     State("active-jurisdiction-store", "data"),
     State("program-selector", "value")],
    [Output("offcanvas-details", "is_open"), Output("offcanvas-content", "children")],
    [
        Input("gbi-map", "clickData"),
        Input("risk-matrix", "clickData"),
        Input("datatable-interactivity", "active_cell"),
    ],
    [
        State("offcanvas-details", "is_open"),
        State("datatable-interactivity", "derived_virtual_data"),
        State("datatable-interactivity", "data"),
    ],
)
def sync_active_jurisdiction(
    map_click,
    matrix_click,
    active_cell=None,
    is_open=False,
    derived_virtual_data=None,
    jurisdiction_search=None,
    open_btn_clicks=None,
    selected_rows=None,
    open_table_btn_clicks=None,
    derived_viewport_data=None,
    table_data=None,
    active_jurisdiction=None,
    selected_program=None,
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    trigger_id = ctx.triggered_id
    if not trigger_id:
    ctx = dash.callback_context
    if not ctx.triggered:
        return active_jurisdiction
        return is_open, dash.no_update

    loc_name = None
    if trigger_id == "gbi-map" and isinstance(map_click, dict):
        points = map_click.get("points") or []
        if points and isinstance(points[0], dict):
            loc_name = points[0].get("hovertext")
    elif trigger_id == "risk-matrix" and isinstance(matrix_click, dict):
        points = matrix_click.get("points") or []
        if points and isinstance(points[0], dict):
            customdata = points[0].get("customdata") or []
            if customdata:
                loc_name = customdata[0]
    elif trigger_id == "datatable-interactivity" and isinstance(active_cell, dict):
        loc_name = active_cell.get("row_id")
        if not loc_name:
            rows = derived_virtual_data if isinstance(derived_virtual_data, list) else table_data
            row_idx = active_cell.get("row")
            if isinstance(rows, list) and isinstance(row_idx, int):
                absolute_idx = (page_current or 0) * (page_size or 15) + row_idx
                if 0 <= absolute_idx < len(rows) and isinstance(rows[absolute_idx], dict):
                    loc_name = rows[absolute_idx].get("Jurisdiction")

    trigger_id = ctx.triggered[0]['prop_id'].rsplit('.', 1)[0]
    if trigger_id == 'open-details-btn' and _is_populated(selected_program):
        loc_name = selected_program
    elif trigger_id in {'datatable-interactivity', 'open-table-details-btn'} and ctx.triggered[0]['prop_id'].endswith(('selected_rows', 'n_clicks')):
        loc_name = None
        if selected_rows and isinstance(table_data, list):
            row_idx = selected_rows[0]
            if isinstance(row_idx, int) and 0 <= row_idx < len(table_data):
                loc_name = table_data[row_idx].get('Jurisdiction')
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
    return matching_rows.iloc[0]['Jurisdiction']


@app.callback(
    [Output('pinned-pilots-store', 'data'),
     Output('pin-limit-message-store', 'data')],
    [Input('offcanvas-pin-btn', 'n_clicks'),
     Input({'type': 'unpin-chip-btn', 'index': ALL}, 'n_clicks'),
     Input({'type': 'modal-unpin-btn', 'index': ALL}, 'n_clicks'),
     Input('clear-pins-btn', 'n_clicks'),
     Input('modal-clear-pins-btn', 'n_clicks')],
    [State('active-jurisdiction-store', 'data'),
     State('pinned-pilots-store', 'data')],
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
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update, dash.no_update

    triggered_item = ctx.triggered[0]
    if not triggered_item.get('value'):
        return dash.no_update, dash.no_update

    raw_id = triggered_item['prop_id'].rsplit('.', 1)[0]
    if raw_id in ('clear-pins-btn', 'modal-clear-pins-btn'):
        return update_pinned_pilots_list(pinned_pilots, 'clear')

    if raw_id == 'offcanvas-pin-btn':
        if not active_jurisdiction:
            return dash.no_update, dash.no_update
        return update_pinned_pilots_list(pinned_pilots, 'toggle', active_jurisdiction)

    if raw_id.startswith('{'):
        try:
            parsed = json.loads(raw_id)
        except ValueError:
            return dash.no_update, dash.no_update
        if parsed.get('type') in ('unpin-chip-btn', 'modal-unpin-btn'):
            return update_pinned_pilots_list(pinned_pilots, 'remove', parsed.get('index'))

    return dash.no_update, dash.no_update


@app.callback(
    [Output('offcanvas-pin-btn', 'children'),
     Output('offcanvas-pin-btn', 'color'),
     Output('offcanvas-pin-btn', 'disabled'),
     Output('offcanvas-pin-count-badge', 'children'),
     Output('offcanvas-pin-feedback', 'children'),
     Output('pinned-count-badge', 'children'),
     Output('pinned-count-badge', 'color'),
     Output('comparison-tray-chips', 'children'),
     Output('comparison-tray-feedback', 'children'),
     Output('open-compare-modal-btn', 'children'),
     Output('open-compare-modal-btn', 'disabled'),
     Output('clear-pins-btn', 'disabled'),
     Output('comparison-modal-body', 'children')],
    [Input('pinned-pilots-store', 'data'),
     Input('active-jurisdiction-store', 'data'),
     Input('pin-limit-message-store', 'data')],
)
def sync_pinned_comparison_ui(pinned_pilots, active_jurisdiction, limit_message):
    pinned = list(pinned_pilots or [])
    count = len(pinned)
    is_pinned = bool(active_jurisdiction and active_jurisdiction in pinned)

    if is_pinned:
        btn_children = [decorative_icon("bi bi-pin-angle-fill me-1"), "Unpin from Comparison"]
        btn_color = "outline-danger"
    else:
        btn_children = [decorative_icon("bi bi-pin-angle me-1"), "Pin for Comparison"]
        btn_color = "outline-primary"

    btn_disabled = not bool(active_jurisdiction)
    offcanvas_badge = f"{count} / {MAX_PINNED_PILOTS} pinned"
    tray_badge_text = f"{count} / {MAX_PINNED_PILOTS}"
    tray_badge_color = "primary" if count >= 2 else "secondary"

    feedback_alert = (
        dbc.Alert(
            [decorative_icon("bi bi-exclamation-triangle-fill me-1"), limit_message],
            color="warning",
            className="py-1 px-2 mb-0 small",
        )
        if limit_message
        else None
    )
    tray_feedback = (
        dbc.Alert(
            [decorative_icon("bi bi-exclamation-triangle-fill me-1"), limit_message],
            color="warning",
            className="py-1 px-2 mt-2 mb-0 small",
        )
        if limit_message
        else None
    )

    compare_btn_children = [decorative_icon("bi bi-layout-split me-1"), f"Compare ({count})"]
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
    )


@app.callback(
    Output('comparison-modal', 'is_open'),
    [Input('open-compare-modal-btn', 'n_clicks'),
     Input('close-compare-modal-btn', 'n_clicks'),
     Input('pinned-pilots-store', 'data')],
    [State('comparison-modal', 'is_open')],
    prevent_initial_call=True,
)
def toggle_comparison_modal(open_clicks, close_clicks, pinned_pilots, is_open):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    pinned = list(pinned_pilots or [])
    if trigger_id == 'open-compare-modal-btn' and open_clicks:
        return len(pinned) >= 2
    if trigger_id == 'close-compare-modal-btn' and close_clicks:
        return False
    if trigger_id == 'pinned-pilots-store' and len(pinned) < 2:
        return False
    return is_open

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == "__main__":
    app.run(debug=is_debug_enabled())
