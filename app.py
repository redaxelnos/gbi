import datetime
import os
from urllib.parse import urlparse

import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from a11y_helpers import live_region, semantic_heading

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, 'gbi_master_database.csv')
STALE_THRESHOLD_DAYS = 180

REQUIRED_COLUMNS = (
    'Jurisdiction',
    'Lat',
    'Lon',
    'Status',
    'Need_Index',
    'Viability_Score',
    'Funding_Category',
    'Funding_Detail',
    'Demographic',
    'Intake_Partner',
    'Disbursement_Partner',
    'Vendor_Rationale',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Monthly_Amount_Min',
    'Monthly_Amount_Max',
    'Timeline',
    'Need_Math',
    'Viability_Math',
    'Rationale',
    'Eval_Link',
    'Last_Verified_Date',
    'Source_URL',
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

    for num_col in ('Need_Index', 'Viability_Score', 'Cohort_Size', 'Monthly_Amount_Min', 'Monthly_Amount_Max'):
        dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors='coerce')

    dataframe['Opportunity_Score'] = (
        (dataframe['Viability_Score'] * 0.6) + (dataframe['Need_Index'] * 0.4)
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

    for raw_val in dataframe['Last_Verified_Date']:
        text = '' if pd.isna(raw_val) else str(raw_val).strip()
        try:
            verified_date = datetime.date.fromisoformat(text)
            parsed_dates.append(verified_date)
            if (ref_date - verified_date).days > stale_threshold_days:
                stale_count += 1
        except ValueError:
            stale_count += 1

    latest_date = max(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    oldest_date = min(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    return {
        'latest_date': latest_date,
        'oldest_date': oldest_date,
        'stale_count': stale_count,
        'total_count': len(dataframe),
        'stale_threshold_days': stale_threshold_days,
    }


def is_record_stale(
    verified_date_value,
    today: datetime.date | None = None,
    stale_threshold_days: int = STALE_THRESHOLD_DAYS,
) -> bool:
    """Return True if a single record's Last_Verified_Date is invalid or exceeds the staleness threshold."""
    ref_date = today or datetime.date.today()
    text = '' if pd.isna(verified_date_value) else str(verified_date_value).strip()
    try:
        verified_date = datetime.date.fromisoformat(text)
    except ValueError:
        return True
    return (ref_date - verified_date).days > stale_threshold_days


def build_freshness_badges(summary: dict) -> html.Div:
    """Render header badges displaying dataset verification freshness and staleness status."""
    stale_count = summary['stale_count']
    threshold = summary['stale_threshold_days']
    latest_date = summary['latest_date']
    total_count = summary['total_count']

    badges = [
        dbc.Badge(
            [
                html.I(className="bi bi-patch-check-fill me-1"),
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
                    html.I(className="bi bi-exclamation-triangle-fill me-1"),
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
                    html.I(className="bi bi-clock-history me-1"),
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

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return str(int(num)) if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_detail_content(loc_data: pd.Series, today: datetime.date | None = None) -> html.Div:
    """Build the offcanvas intelligence detail panel with provenance and verification freshness."""
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    disb_text = loc_data.get('Disbursement_Monthly', 'N/A')
    min_amt = loc_data.get('Monthly_Amount_Min')
    max_amt = loc_data.get('Monthly_Amount_Max')
    numeric_range_label = ""
    if pd.notna(min_amt) and pd.notna(max_amt):
        min_int, max_int = int(round(float(min_amt))), int(round(float(max_amt)))
        if min_int == max_int:
            numeric_range_label = f" (${min_int:,}/mo recurring)"
        else:
            numeric_range_label = f" (${min_int:,}–${max_int:,}/mo recurring)"

    verified_date = '' if pd.isna(loc_data.get('Last_Verified_Date')) else str(loc_data.get('Last_Verified_Date')).strip()
    record_stale = is_record_stale(verified_date, today=today)
    source_url = '' if pd.isna(loc_data.get('Source_URL')) else str(loc_data.get('Source_URL')).strip()
    eval_link = '' if pd.isna(loc_data.get('Eval_Link')) else str(loc_data.get('Eval_Link')).strip()
    eval_summary = '' if pd.isna(loc_data.get('Eval_Summary')) else str(loc_data.get('Eval_Summary')).strip()
    eff_score = loc_data.get('Effectiveness_Score')

    content_elements = [
        semantic_heading(loc_data['Jurisdiction'], level=2, visual_level=4, class_name="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), f"{int(loc_data['Cohort_Size']):,}" if pd.notna(loc_data['Cohort_Size']) else "N/A"], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), f"{disb_text}{numeric_range_label}"], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    provenance_children = [
        semantic_heading([html.I(className="bi bi-shield-check me-2"), "Verified Provenance & Evaluation"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
        html.P([
            html.B("Last Verified: "),
            verified_date or "Unknown",
            " ",
            dbc.Badge("Stale", color="danger", className="ms-1") if record_stale else dbc.Badge("Current", color="success", className="ms-1"),
        ], className="small text-dark mb-1"),
    ]
    if _is_safe_http_url(source_url):
        provenance_children.append(
            html.P([
                html.B("Primary Source: "),
                html.A(source_url, href=source_url, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    if _is_safe_http_url(eval_link):
        provenance_children.append(
            html.P([
                html.B("Evaluation Report: "),
                html.A(eval_link, href=eval_link, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    else:
        provenance_children.append(
            html.P([html.B("Evaluation Report: "), html.Span("No standalone evaluation report linked yet.", className="text-muted")], className="small mb-1")
        )
    if pd.notna(eff_score):
        provenance_children.append(
            html.P([html.B("Effectiveness Score: "), f"{float(eff_score):g}/100"], className="small text-dark mb-1")
        )
    if eval_summary:
        provenance_children.append(
            html.P(eval_summary, className="small text-muted mb-0 bg-white p-2 rounded border mt-1")
        )

    content_elements.append(
        html.Div(provenance_children, className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], level=3, visual_level=6, class_name="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        semantic_heading("Methodology & Framework Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        semantic_heading("Policy Evaluation Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            semantic_heading([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], level=3, visual_level=6, class_name="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return html.Div(content_elements)


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        semantic_heading(loc_data['Jurisdiction'], level=2, visual_level=4, class_name="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], level=3, visual_level=6, class_name="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                semantic_heading([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            semantic_heading([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        semantic_heading("Methodology & Framework Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        semantic_heading("Policy Evaluation Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        semantic_heading([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], level=3, visual_level=6, class_name="fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)


# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            semantic_heading(
                [html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"],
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
    ]),

    # PERSISTENT ACCESSIBLE LIVE REGIONS
    live_region("dashboard-status-live", politeness="polite"),
    live_region("dashboard-alert-live", politeness="assertive"),
    live_region("vendor-status-live", politeness="polite"),
    live_region("vendor-alert-live", politeness="assertive"),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

    # DASHBOARD TABS
    dbc.Tabs([

        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-funnel me-2"), "Evaluation Filters"],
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
                                    className="w-100 py-2 text-wrap fw-normal",
                                )
                            ], className="mb-3"),

                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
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

                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                value=ALL_STATUSES,
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),

                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                value=ALL_DEMOS,
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                value=ALL_FUNDING,
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"],
                                level=2,
                                visual_level=6,
                                class_name="fw-bold text-white mb-0",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"],
                                level=2,
                                visual_level=6,
                                class_name="fw-bold text-white mb-0",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"],
                                level=2,
                                visual_level=6,
                                class_name="fw-bold text-white mb-0",
                            ),
                            className="bg-secondary text-white",
                        ),
                        dbc.CardBody([
                            semantic_heading("Public Treasury Funds (ARPA)", level=3, visual_level=6, class_name="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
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
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            semantic_heading(html.B("Complete Verified National Pilot Database"), level=2, visual_level=5),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})


# ---------------------------------------------------------
# 3. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab != 'tab-market':
        return dash.no_update, dash.no_update, dash.no_update

    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding)
    valid_df = filtered_df[
        filtered_df['Intake_Partner'].notna() &
        (~filtered_df['Intake_Partner'].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    fig = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    if valid_df.empty:
        return (
            fig,
            "",
            "No verified intake providers match the current filters.",
        )

    provider_count = valid_df['Intake_Partner'].nunique()
    status_msg = (
        f"Vendor market share chart updated: showing {len(valid_df)} verified pilots "
        f"across {provider_count} intake providers."
    )
    return fig, status_msg, ""


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure'),
     Output('vendor-status-live', 'children'),
     Output('vendor-alert-live', 'children')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def _render_vendor_charts_callback(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    fig_intake, fig_disbursement = render_vendor_charts(
        active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
    )
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    valid_intake = filtered_df[
        filtered_df['Intake_Partner'].notna() &
        (~filtered_df['Intake_Partner'].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_intake.empty:
        status_msg = ""
        alert_msg = "No verified intake providers match the current filters."
    else:
        status_msg = (
            f"Vendor market share chart updated: showing {len(valid_intake)} verified pilots "
            f"across {valid_intake['Intake_Partner'].nunique()} intake providers."
        )
        alert_msg = ""
    return fig_intake, fig_disbursement, status_msg, alert_msg


def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure'),
     Output('dashboard-status-live', 'children'),
     Output('dashboard-alert-live', 'children')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data'),
     Input('reset-chart-btn', 'n_clicks')]
)
def update_dashboards(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
    reset_clicks=_UNSET,
):
    include_live_status = reset_clicks is not _UNSET
    selected_metric = selected_metric or DEFAULT_METRIC
    effective_donut = donut_funding
    if isinstance(donut_funding, dict):
        points = donut_funding.get('points') or []
        effective_donut = points[0].get('label') if points and isinstance(points[0], dict) else None

    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, effective_donut)
    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')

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
        return fig_map, fig_donut, fig_matrix

    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_matrix.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    if include_live_status:
        status_msg = (
            f"Dashboard updated ({current_label}): showing {len(filtered_df)} programs "
            f"across {filtered_df['Funding_Category'].nunique()} funding categories."
        )
        return fig_map, fig_donut, fig_matrix, status_msg, ""

    return fig_map, fig_donut, fig_matrix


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)


def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from a11y_helpers import (
    accessible_graph_region,
    decorative_icon,
    render_accessible_table,
    render_summary_text,
)

CSV_FILENAME = 'gbi_master_database.csv'

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        autosize=True,
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 44, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        autosize=True,
        showlegend=False,
        margin={"r": 20, "t": 44, "l": 20, "b": 20},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.H4(value, className=f"fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H6([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H6([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H6([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ])
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

    # DASHBOARD TABS
    dbc.Tabs([

        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Div([
                                dbc.Badge(
                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                    id='active-filter-badge',
                                    color="secondary",
                                    className="w-100 py-2 text-wrap fw-normal",
                                )
                            ], className="mb-3"),

                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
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

                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                value=ALL_STATUSES,
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),

                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                value=ALL_DEMOS,
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                value=ALL_FUNDING,
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh', 'minHeight': '360px'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh', 'minHeight': '300px'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh', 'minHeight': '320px'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh', 'minHeight': '360px'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh', 'minHeight': '360px'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "min(480px, 100vw)", "maxWidth": "100vw"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0
df_table = df[['Jurisdiction', 'Status', 'Funding_Category', 'Intake_Partner', 'Disbursement_Partner', 'Demographic', 'Cohort_Size', 'Opportunity_Score']].copy()

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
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
</html>"""
server = app.server

app.layout = dbc.Container([
    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([decorative_icon("bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-4"),
        ])
    ]),

    # DASHBOARD TABS
    dbc.Tabs([
        
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='metric-toggle',
                                options=[
                                    {'label': ' Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                    {'label': ' Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                    {'label': ' Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                    {'label': ' Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'}
                                ],
                                value='Opportunity_Score', clearable=False, className="mb-3"
                            ),
                            
                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in df['Status'].unique()],
                                value=df['Status'].unique().tolist(),
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),
                            
                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in df['Demographic'].unique()],
                                value=df['Demographic'].unique().tolist(),
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            html.Label("4. Funding Mechanism:", htmlFor="funding-filter", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in df['Funding_Category'].unique()],
                                value=df['Funding_Category'].unique().tolist(),
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-3"),
                            html.Hr(),
                            html.Label("5. Inspect Jurisdiction Dossier (Keyboard Selector):", htmlFor="jurisdiction-detail-selector", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='jurisdiction-detail-selector',
                                options=[{'label': j, 'value': j} for j in sorted(df['Jurisdiction'].unique())],
                                placeholder="Select a jurisdiction to open details...",
                                clearable=True,
                                className="mb-2"
                            ),

                            html.Hr(),
                            html.Label("5. Inspect Program Details (Keyboard Accessible):", htmlFor="program-selector", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='program-selector',
                                options=[{'label': j, 'value': j} for j in sorted(df['Jurisdiction'].unique())],
                                value=None,
                                placeholder="Select a jurisdiction...",
                                searchable=True,
                                clearable=True,
                                className="mb-2"
                            ),
                            dbc.Button("Open Details", id='open-details-btn', color="primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([
                            accessible_graph_region(
                                dcc.Graph(id='gbi-map', style={'height': '48vh'}),
                                region_label="National Guaranteed Basic Income Pilots Geographic Map",
                                summary_id="gbi-map-summary",
                                table_id="gbi-map-table",
                                summary_title="Geographic Map Summary",
                            )
                        ], className="p-2")
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    accessible_graph_region(
                                        dcc.Graph(id='funding-donut', style={'height': '32vh'}),
                                        region_label="Funding Source Distribution Donut Chart",
                                        summary_id="funding-donut-summary",
                                        table_id="funding-donut-table",
                                        summary_title="Funding Distribution Summary",
                                    )
                                ], className="p-2")
                            ], className="shadow-sm border-0 rounded mb-4")
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),
                        
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    accessible_graph_region(
                                        dcc.Graph(id='risk-matrix', style={'height': '36vh'}),
                                        region_label="Strategic Evaluation Need versus Pilot Viability Scatter Plot",
                                        summary_id="risk-matrix-summary",
                                        table_id="risk-matrix-table",
                                        summary_title="Need vs. Viability Matrix Summary",
                                    )
                                ], className="p-2")
                            ], className="shadow-sm border-0 rounded mb-4")
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            accessible_graph_region(
                                dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'}),
                                region_label="Verified Intake Partner Market Share Bar Chart",
                                summary_id="vendor-bar-summary",
                                table_id="vendor-bar-table",
                                summary_title="Intake Partner Market Share Summary",
                            )
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
                            html.P("Search, sort, select any row with keyboard or mouse to inspect Program Intelligence Details, and export program parameters.", className="text-muted small"),
                            dbc.Button("Open Selected Program Details", id='open-table-details-btn', color="primary", size="sm", className="mb-3"),
                            dash_table.DataTable(
                                id='datatable-interactivity',
                                columns=[
                                    {"name": "Jurisdiction", "id": "Jurisdiction"},
                                    {"name": "Status", "id": "Status"},
                                    {"name": "Intake Partner", "id": "Intake_Partner"},
                                    {"name": "Disbursement Partner", "id": "Disbursement_Partner"},
                                    {"name": "Funding", "id": "Funding_Category"},
                                    {"name": "Demographic", "id": "Demographic"},
                                    {"name": "Cohort Size", "id": "Cohort_Size", "type": "numeric"}
                                ],
                                data=df_table.to_dict('records'),
                                row_selectable="single",
                                selected_rows=[],
                                filter_action="native",
                                sort_action="native",
                                sort_mode="multi",
                                page_action="native",
                                page_current= 0,
                                page_size= 15,
                                style_table={'overflowX': 'auto'},
                                style_cell={'fontFamily': 'system-ui', 'textAlign': 'left', 'padding': '10px'},
                                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'color': '#2c3e50'},
                                style_data_conditional=[
                                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f9f9f9'}
                                ]
                            )
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-5")
                ])
            ])
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        is_open=False, placement="end", keyboard=True, style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('vendor-bar-summary', 'children'),
     Output('vendor-bar-table', 'children')],
    Output('vendor-bar-chart', 'figure'),
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        filtered_df = df[
            (df['Status'].isin(selected_statuses)) &
            (df['Demographic'].isin(selected_demos)) &
            (df['Funding_Category'].isin(selected_funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')

        vendor_table_df = vendor_counts.sort_values(by='Program Count', ascending=False).copy()
        total_verified = int(vendor_table_df['Program Count'].sum()) if not vendor_table_df.empty else 0
        if total_verified > 0:
            vendor_table_df['Share'] = (vendor_table_df['Program Count'] / total_verified * 100.0).round(1)
            top_partners = ", ".join(
                f"{row['Intake_Partner']} ({int(row['Program Count'])}, {row['Share']:.1f}%)"
                for _, row in vendor_table_df.head(3).iterrows()
            )
            vendor_summary = render_summary_text(
                f"Showing {total_verified} verified pilot program(s) across {len(vendor_table_df)} intake partner(s). "
                f"Top providers: {top_partners}."
            )
        else:
            vendor_table_df['Share'] = []
            vendor_summary = render_summary_text("No verified intake partner records match the current filters.")

        vendor_table = render_accessible_table(
            vendor_table_df,
            caption="Verified Intake Partner Market Share",
            columns=[
                ('Intake_Partner', 'Intake Partner'),
                ('Program Count', 'Verified Pilots'),
                ('Share', 'Share (%)'),
            ],
            formatters={'Share': lambda v: f"{float(v):.1f}%"},
            empty_message="No verified intake partners match the current filters.",
        )
        return fig, vendor_summary, vendor_table
    return dash.no_update, dash.no_update, dash.no_update
        return fig
    return dash.no_update

@app.callback(
    Output('funding-filter', 'value'),
    [Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')],
    [State('funding-filter', 'value')],
    prevent_initial_call=True,
)
def sync_funding_filter(donut_click, reset_clicks, current_funding):
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update

    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0]
    all_categories = df['Funding_Category'].unique().tolist()

    if triggered_prop == 'reset-chart-btn':
        if current_funding == all_categories:
            return dash.no_update
        return all_categories

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict):
            clicked_category = points[0].get('label')
            if clicked_category and clicked_category in all_categories:
                if current_funding == [clicked_category]:
                    return dash.no_update
                return [clicked_category]

    return dash.no_update


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
     Output('risk-matrix', 'figure'),
     Output('gbi-map-summary', 'children'),
     Output('gbi-map-table', 'children'),
     Output('funding-donut-summary', 'children'),
     Output('funding-donut-table', 'children'),
     Output('risk-matrix-summary', 'children'),
     Output('risk-matrix-table', 'children'),
     Output('jurisdiction-detail-selector', 'options')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_click, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    active_funding = selected_funding
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding

    filtered_df = df[
        (df['Status'].isin(selected_statuses)) &
        (df['Demographic'].isin(selected_demos)) &
     Output('program-selector', 'options')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding):
    active_statuses = selected_statuses or []
    active_demos = selected_demos or []
    active_funding = selected_funding or []

    filtered_df = df[
        (df['Status'].isin(active_statuses)) &
        (df['Demographic'].isin(active_demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()

    legend_labels = {
        'Need_Index': 'Structural Need Index (0-100)',
        'Viability_Score': 'Launch Viability Score (0-100)',
        'Opportunity_Score': 'Opportunity Score (0-100)',
        'Cohort_Size': 'Program Scale (Cohort Size)'
    }
    
    current_label = legend_labels.get(selected_metric, 'Value')

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10))
        filtered_df['Visual_Size'] = filtered_df['Visual_Size'] + 4 
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size' 
        color_scale = "Viridis"
        max_map_size = 35
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        hover_name='Jurisdiction', custom_data=['Status', 'Cohort_Size', 'Opportunity_Score'],
        color_continuous_scale=color_scale, size_max=max_map_size, 
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        autosize=True,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovertemplate="<b>%{hovertext}</b><br>Status: %{customdata[0]}<br>Cohort Size: %{customdata[1]}<br>Opportunity Score: %{customdata[2]}<extra></extra>"
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
        filtered_df, names='Funding_Category', hole=0.6, 
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='percent+label',
        textposition='auto',
        title="Funding Distribution (Click or Filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        autosize=True,
        margin={"r": 10, "t": 36, "l": 10, "b": 40},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_matrix.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        autosize=True,
        margin={"r": 16, "t": 36, "l": 16, "b": 40},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix
        margin={"r": 10, "t": 40, "l": 10, "b": 100}, 
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    if not filtered_df.empty:
        filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100) 
        fig_matrix = px.scatter(
            filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
            custom_data=['Jurisdiction'], title="Strategic Evaluation: Need vs. Pilot Viability",
            labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig_matrix.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{marker.size}<extra></extra>")
    else:
        fig_matrix = px.scatter(title="Strategic Evaluation: Need vs. Pilot Viability")
        
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    # 4. Accessible Summaries & Companion Tables
    if not filtered_df.empty:
        sorted_map_df = filtered_df.sort_values(by=selected_metric, ascending=False)
        top_loc = sorted_map_df.iloc[0]
        total_cohort = int(filtered_df['Cohort_Size'].sum())
        map_summary = render_summary_text(
            f"Displaying {len(filtered_df)} jurisdiction(s) overlaid by {current_label} "
            f"(combined cohort size: {total_cohort:,}). "
            f"Highest {current_label}: {top_loc['Jurisdiction']} ({top_loc[selected_metric]}). "
            f"Use the 'Inspect Jurisdiction Dossier' keyboard selector in the filter panel to open any jurisdiction's full dossier."
        )
    else:
        sorted_map_df = filtered_df
        map_summary = render_summary_text("No jurisdictions match the current filter criteria.")

    map_table = render_accessible_table(
        sorted_map_df,
        caption="Filtered Jurisdictions Mapped by Selected Overlay",
        columns=[
            ('Jurisdiction', 'Jurisdiction'),
            ('Status', 'Status'),
            ('Funding_Category', 'Funding'),
            ('Cohort_Size', 'Cohort Size'),
            ('Need_Index', 'Need'),
            ('Viability_Score', 'Viability'),
            ('Opportunity_Score', 'Opportunity'),
        ],
        formatters={'Cohort_Size': lambda v: f"{int(v):,}" if pd.notna(v) else "0"},
        max_rows=50,
    )

    funding_counts = filtered_df.groupby('Funding_Category').size().reset_index(name='Programs') if not filtered_df.empty else pd.DataFrame(columns=['Funding_Category', 'Programs'])
    if not funding_counts.empty:
        funding_counts = funding_counts.sort_values(by='Programs', ascending=False)
        total_programs = int(funding_counts['Programs'].sum())
        funding_counts['Share'] = (funding_counts['Programs'] / total_programs * 100.0).round(1)
        breakdown_str = ", ".join(
            f"{row['Funding_Category']}: {int(row['Programs'])} ({row['Share']:.1f}%)"
            for _, row in funding_counts.iterrows()
        )
        donut_summary = render_summary_text(
            f"Funding breakdown across {total_programs} program(s): {breakdown_str}. "
            f"Use the Funding Mechanism filter control to filter by category using the keyboard."
        )
    else:
        funding_counts['Share'] = []
        donut_summary = render_summary_text("No funding distribution records match the current filters.")

    donut_table = render_accessible_table(
        funding_counts,
        caption="Funding Source Distribution",
        columns=[
            ('Funding_Category', 'Funding Source'),
            ('Programs', 'Programs'),
            ('Share', 'Share (%)'),
        ],
        formatters={'Share': lambda v: f"{float(v):.1f}%"},
        max_rows=20,
    )

    if not filtered_df.empty:
        avg_need = filtered_df['Need_Index'].mean()
        avg_viability = filtered_df['Viability_Score'].mean()
        status_counts = filtered_df['Status'].value_counts()
        status_str = ", ".join(f"{status}: {count}" for status, count in status_counts.items())
        matrix_summary = render_summary_text(
            f"Plotting {len(filtered_df)} program(s) by Structural Need vs. Launch Viability "
            f"(average Need: {avg_need:.1f}, average Viability: {avg_viability:.1f}). "
            f"Status distribution — {status_str}."
        )
        sorted_matrix_df = filtered_df.sort_values(by='Opportunity_Score', ascending=False)
    else:
        matrix_summary = render_summary_text("No programs match the current filters for the Need vs. Viability matrix.")
        sorted_matrix_df = filtered_df

    matrix_table = render_accessible_table(
        sorted_matrix_df,
        caption="Strategic Evaluation: Need vs. Pilot Viability",
        columns=[
            ('Jurisdiction', 'Jurisdiction'),
            ('Status', 'Status'),
            ('Need_Index', 'Structural Need'),
            ('Viability_Score', 'Launch Viability'),
            ('Opportunity_Score', 'Opportunity Score'),
            ('Cohort_Size', 'Cohort Size'),
        ],
        formatters={'Cohort_Size': lambda v: f"{int(v):,}" if pd.notna(v) else "0"},
        max_rows=50,
    )

    jurisdiction_options = [
        {'label': f"{row['Jurisdiction']} ({row['Status']})", 'value': row['Jurisdiction']}
        for _, row in sorted_matrix_df.iterrows()
    ]

    return (
        fig_map,
        fig_donut,
        fig_matrix,
        map_summary,
        map_table,
        donut_summary,
        donut_table,
        matrix_summary,
        matrix_table,
        jurisdiction_options,
    )


def build_jurisdiction_details(loc_data):
    program_options = [
        {'label': j, 'value': j}
        for j in sorted(filtered_df['Jurisdiction'].unique())
    ]

    return fig_map, fig_donut, fig_matrix, program_options

def _render_program_details(loc_name, is_open):
    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    status_color = "warning" if loc_data['Status'] == "Target Opportunity" else "success" if "Active Pilot" in loc_data['Status'] else "secondary" if "Completed" in loc_data['Status'] else "danger"

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr()
    ]

    content_elements.append(
        html.Div([
            html.P([decorative_icon("bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([decorative_icon("bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([decorative_icon("bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([decorative_icon("bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0")
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3")
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            html.H6([decorative_icon("bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.Em(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return html.Div(content_elements)
            html.H6([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return True, html.Div(content_elements)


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    [Input("gbi-map", "clickData"), Input("risk-matrix", "clickData")],
    [State("offcanvas-details", "is_open")]
)
def display_click_data(map_click, matrix_click, is_open):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_jurisdiction_details(matching_rows.iloc[0])


@app.callback(
    [Output("offcanvas-details", "is_open", allow_duplicate=True),
     Output("offcanvas-content", "children", allow_duplicate=True)],
    [Input("jurisdiction-detail-selector", "value")],
    [State("offcanvas-details", "is_open")],
    prevent_initial_call=True,
)
def display_selected_jurisdiction(selected_jurisdiction, is_open):
    if not selected_jurisdiction:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == selected_jurisdiction]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_jurisdiction_details(matching_rows.iloc[0])
    return _render_program_details(loc_name, is_open)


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
        State("program-selector", "value"),
        State("datatable-interactivity", "data"),
    ],
    prevent_initial_call=True,
)
def display_keyboard_program_details(
    open_btn_clicks,
    selected_rows,
    open_table_btn_clicks,
    is_open,
    selected_program,
    table_data,
):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    loc_name = None
    if trigger_id == 'open-details-btn' and open_btn_clicks:
        loc_name = selected_program
    elif trigger_id in ('datatable-interactivity', 'open-table-details-btn'):
        if selected_rows and isinstance(selected_rows, list):
            row_idx = selected_rows[0]
            rows_source = table_data if isinstance(table_data, list) else df_table.to_dict('records')
            if isinstance(row_idx, int) and 0 <= row_idx < len(rows_source):
                loc_name = rows_source[row_idx].get('Jurisdiction')

    return _render_program_details(loc_name, is_open)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
import datetime
import os
import dash
from dash import dcc, html, Input, Output, State, dash_table
from dash.dash_table.Format import Format, Scheme, Symbol
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, 'gbi_master_database.csv')
STALE_THRESHOLD_DAYS = 180

REQUIRED_COLUMNS = (
    'Jurisdiction',
    'Lat',
    'Lon',
    'Status',
    'Need_Index',
    'Viability_Score',
    'Funding_Category',
    'Funding_Detail',
    'Demographic',
    'Intake_Partner',
    'Disbursement_Partner',
    'Vendor_Rationale',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Monthly_Amount_Min',
    'Monthly_Amount_Max',
    'Timeline',
    'Need_Math',
    'Viability_Math',
    'Rationale',
    'Eval_Link',
    'Last_Verified_Date',
    'Source_URL',
)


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

    for num_col in ('Need_Index', 'Viability_Score', 'Cohort_Size', 'Monthly_Amount_Min', 'Monthly_Amount_Max'):
        dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors='coerce')

    dataframe['Opportunity_Score'] = (
        (dataframe['Viability_Score'] * 0.6) + (dataframe['Need_Index'] * 0.4)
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

    for raw_val in dataframe['Last_Verified_Date']:
        text = '' if pd.isna(raw_val) else str(raw_val).strip()
        try:
            verified_date = datetime.date.fromisoformat(text)
            parsed_dates.append(verified_date)
            if (ref_date - verified_date).days > stale_threshold_days:
                stale_count += 1
        except ValueError:
            stale_count += 1

    latest_date = max(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    oldest_date = min(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    return {
        'latest_date': latest_date,
        'oldest_date': oldest_date,
        'stale_count': stale_count,
        'total_count': len(dataframe),
        'stale_threshold_days': stale_threshold_days,
    }


def is_record_stale(
    verified_date_value,
    today: datetime.date | None = None,
    stale_threshold_days: int = STALE_THRESHOLD_DAYS,
) -> bool:
    """Return True if a single record's Last_Verified_Date is invalid or exceeds the staleness threshold."""
    ref_date = today or datetime.date.today()
    text = '' if pd.isna(verified_date_value) else str(verified_date_value).strip()
    try:
        verified_date = datetime.date.fromisoformat(text)
    except ValueError:
        return True
    return (ref_date - verified_date).days > stale_threshold_days


def build_freshness_badges(summary: dict) -> html.Div:
    """Render header badges displaying dataset verification freshness and staleness status."""
    stale_count = summary['stale_count']
    threshold = summary['stale_threshold_days']
    latest_date = summary['latest_date']
    total_count = summary['total_count']

    badges = [
        dbc.Badge(
            [
                html.I(className="bi bi-patch-check-fill me-1"),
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
                    html.I(className="bi bi-exclamation-triangle-fill me-1"),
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
                    html.I(className="bi bi-clock-history me-1"),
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
# 1. Read-Only Master Directory Load (CSV Single Source of Truth)
# ---------------------------------------------------------
df = load_dataset(CSV_FILENAME)
freshness_summary = compute_freshness_summary(df)

df_table = df[
    [
        'Jurisdiction',
        'Status',
        'Funding_Category',
        'Intake_Partner',
        'Disbursement_Partner',
        'Demographic',
        'Cohort_Size',
        'Disbursement_Monthly',
        'Monthly_Amount_Min',
        'Monthly_Amount_Max',
        'Last_Verified_Date',
        'Opportunity_Score',
    ]
].copy()
df_table_records = df_table.where(pd.notna(df_table), None).to_dict('records')

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ], md=8),
        dbc.Col([
            build_freshness_badges(freshness_summary),
        ], md=4, className="d-flex justify-content-md-end align-items-start"),
    ], className="align-items-center"),

    # DASHBOARD TABS
    dbc.Tabs([
        
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='metric-toggle',
                                options=[
                                    {'label': ' Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                    {'label': ' Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                    {'label': ' Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                    {'label': ' Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'}
                                ],
                                value='Opportunity_Score', clearable=False, className="mb-3"
                            ),
                            
                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in df['Status'].unique()],
                                value=df['Status'].unique().tolist(),
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),
                            
                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in df['Demographic'].unique()],
                                value=df['Demographic'].unique().tolist(),
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in df['Funding_Category'].unique()],
                                value=df['Funding_Category'].unique().tolist(),
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),
                        
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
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
                                    {
                                        "name": "Monthly Min ($)",
                                        "id": "Monthly_Amount_Min",
                                        "type": "numeric",
                                        "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_prefix="$").group(True),
                                    },
                                    {
                                        "name": "Monthly Max ($)",
                                        "id": "Monthly_Amount_Max",
                                        "type": "numeric",
                                        "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_prefix="$").group(True),
                                    },
                                    {"name": "Last Verified", "id": "Last_Verified_Date"},
                                ],
                                data=df_table_records,
                                filter_action="native",
                                sort_action="native",
                                sort_mode="multi",
                                page_action="native",
                                page_current= 0,
                                page_size= 15,
                                style_table={'overflowX': 'auto'},
                                style_cell={
                                    'fontFamily': 'system-ui',
                                    'fontSize': '13px',
                                    'textAlign': 'left',
                                    'padding': '6px 8px',
                                    'whiteSpace': 'normal',
                                    'height': 'auto',
                                },
                                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'color': '#2c3e50'},
                                style_data_conditional=[
                                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f9f9f9'}
                                ]
                            )
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-5")
                ])
            ])
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    Output('vendor-bar-chart', 'figure'),
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        filtered_df = df[
            (df['Status'].isin(selected_statuses)) &
            (df['Demographic'].isin(selected_demos)) &
            (df['Funding_Category'].isin(selected_funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
    return dash.no_update

@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_click, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    active_funding = selected_funding
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding

    filtered_df = df[
        (df['Status'].isin(selected_statuses)) &
        (df['Demographic'].isin(selected_demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()

    legend_labels = {
        'Need_Index': 'Structural Need Index (0-100)',
        'Viability_Score': 'Launch Viability Score (0-100)',
        'Opportunity_Score': 'Opportunity Score (0-100)',
        'Cohort_Size': 'Program Scale (Cohort Size)'
    }
    
    current_label = legend_labels.get(selected_metric, 'Value')

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10))
        filtered_df['Visual_Size'] = filtered_df['Visual_Size'] + 4 
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size' 
        color_scale = "Viridis"
        max_map_size = 35
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=['Status', 'Cohort_Size', 'Opportunity_Score'],
        color_continuous_scale=color_scale, size_max=max_map_size, 
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate="<b>%{hovertext}</b><br>Status: %{customdata[0]}<br>Cohort Size: %{customdata[1]}<br>Opportunity Score: %{customdata[2]}<extra></extra>"
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6, 
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100}, 
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    if not filtered_df.empty:
        filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100) 
        fig_matrix = px.scatter(
            filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
            custom_data=['Jurisdiction'], title="Strategic Evaluation: Need vs. Pilot Viability",
            labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig_matrix.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{marker.size}<extra></extra>")
    else:
        fig_matrix = px.scatter(title="Strategic Evaluation: Need vs. Pilot Viability")
        
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix

def build_detail_content(loc_data: pd.Series, today: datetime.date | None = None) -> html.Div:
    """Build the offcanvas intelligence detail panel for a selected jurisdiction."""
    status_color = (
        "warning" if loc_data['Status'] == "Target Opportunity"
        else "success" if "Active Pilot" in loc_data['Status']
        else "secondary" if "Completed" in loc_data['Status']
        else "danger"
    )

    disb_text = loc_data.get('Disbursement_Monthly', 'N/A')
    min_amt = loc_data.get('Monthly_Amount_Min')
    max_amt = loc_data.get('Monthly_Amount_Max')
    numeric_range_label = ""
    if pd.notna(min_amt) and pd.notna(max_amt):
        min_int, max_int = int(round(float(min_amt))), int(round(float(max_amt)))
        if min_int == max_int:
            numeric_range_label = f" (${min_int:,}/mo recurring)"
        else:
            numeric_range_label = f" (${min_int:,}–${max_int:,}/mo recurring)"

    verified_date = '' if pd.isna(loc_data.get('Last_Verified_Date')) else str(loc_data.get('Last_Verified_Date')).strip()
    record_stale = is_record_stale(verified_date, today=today)
    source_url = '' if pd.isna(loc_data.get('Source_URL')) else str(loc_data.get('Source_URL')).strip()
    eval_link = '' if pd.isna(loc_data.get('Eval_Link')) else str(loc_data.get('Eval_Link')).strip()
    eval_summary = '' if pd.isna(loc_data.get('Eval_Summary')) else str(loc_data.get('Eval_Summary')).strip()
    eff_score = loc_data.get('Effectiveness_Score')

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), f"{int(loc_data['Cohort_Size']):,}" if pd.notna(loc_data['Cohort_Size']) else "N/A"], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), f"{disb_text}{numeric_range_label}"], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    provenance_children = [
        html.H6([html.I(className="bi bi-shield-check me-2"), "Verified Provenance & Evaluation"], className="fw-bold text-dark mb-2"),
        html.P([
            html.B("Last Verified: "),
            verified_date or "Unknown",
            " ",
            dbc.Badge("Stale", color="danger", className="ms-1") if record_stale else dbc.Badge("Current", color="success", className="ms-1"),
        ], className="small text-dark mb-1"),
    ]
    if source_url:
        provenance_children.append(
            html.P([
                html.B("Primary Source: "),
                html.A(source_url, href=source_url, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    if eval_link:
        provenance_children.append(
            html.P([
                html.B("Evaluation Report: "),
                html.A(eval_link, href=eval_link, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    else:
        provenance_children.append(
            html.P([html.B("Evaluation Report: "), html.Span("No standalone evaluation report linked yet.", className="text-muted")], className="small mb-1")
        )
    if pd.notna(eff_score):
        provenance_children.append(
            html.P([html.B("Effectiveness Score: "), f"{float(eff_score):g}/100"], className="small text-dark mb-1")
        )
    if eval_summary:
        provenance_children.append(
            html.P(eval_summary, className="small text-muted mb-0 bg-white p-2 rounded border mt-1")
        )

    content_elements.append(
        html.Div(provenance_children, className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            html.H6([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return html.Div(content_elements)


@app.callback(
    [Output("offcanvas-details", "is_open"), Output("offcanvas-content", "children")],
    [Input("gbi-map", "clickData"), Input("risk-matrix", "clickData")],
    [State("offcanvas-details", "is_open")]
)
def display_click_data(map_click, matrix_click, is_open):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    loc_name = None
    if trigger_id == 'gbi-map' and map_click:
        loc_name = map_click['points'][0].get('hovertext')
    elif trigger_id == 'risk-matrix' and matrix_click:
        loc_name = matrix_click['points'][0].get('customdata')[0]

    if not loc_name:
        return is_open, dash.no_update

    loc_data = df[df['Jurisdiction'] == loc_name].iloc[0]
    return True, build_detail_content(loc_data)

if __name__ == '__main__':
    app.run(debug=True)
    
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

CSV_FILENAME = 'gbi_master_database.csv'

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H2(loc_data['Jurisdiction'], className="h4 text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H3([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="h6 fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H3([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="h6 fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H3([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="h6 fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H3([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="h6 fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H3("Methodology & Framework Rationale", className="h6 fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H3("Policy Evaluation Rationale", className="h6 fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H3([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="h6 fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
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
</html>"""
server = app.server

app.layout = dbc.Container([
    html.A("Skip to main content", href="#main-content", className="visually-hidden-focusable"),

    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    html.Header([
        dbc.Row([
            dbc.Col([
                html.H1([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="h2 mt-4 fw-bold text-dark"),
                html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
            ])
        ]),
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    html.Section(
        dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),
        **{"aria-label": "Key performance indicators"},
    ),

    # DASHBOARD TABS NAVIGATION
    html.Nav(
        dbc.Tabs([
            dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1"),
            dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market"),
            dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2"),
        ], id="tabs", active_tab="tab-1", className="mt-2"),
        **{"aria-label": "Dashboard sections"},
    ),

    # MAIN CONTENT PANELS
    html.Main([
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        html.Div(id="tab-1-panel", style={"display": "block"}, children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    html.Aside([
                        dbc.Card([
                            dbc.CardHeader(
                                html.H2([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="h6 fw-bold mb-0"),
                                className="bg-dark text-white",
                            ),
                            dbc.CardBody([
                                html.Div([
                                    dbc.Badge(
                                        f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                        id='active-filter-badge',
                                        color="secondary",
                                        className="w-100 py-2 text-wrap fw-normal",
                                    )
                                ], className="mb-3"),

                                html.Label("1. Forecast Overlay:", id="metric-toggle-label", htmlFor="metric-toggle", className="fw-bold mb-2 text-dark"),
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

                                html.Fieldset([
                                    html.Legend("2. Project Status:", id="status-filter-legend", className="fw-bold mb-2 text-dark fs-6 float-none"),
                                    dcc.Checklist(
                                        id='status-filter',
                                        options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                        value=ALL_STATUSES,
                                        labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                        inputStyle={'marginRight': '8px'},
                                    ),
                                ], className="border-0 p-0 mb-3"),

                                html.Label("3. Target Demographic:", id="demo-filter-label", htmlFor="demo-filter", className="fw-bold mb-2 text-dark"),
                                dcc.Dropdown(
                                    id='demo-filter',
                                    options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                    value=ALL_DEMOS,
                                    multi=True, className="mb-3"
                                ),

                                html.Label("4. Funding Mechanism:", id="funding-filter-label", htmlFor="funding-filter", className="fw-bold mb-2 text-dark"),
                                dcc.Dropdown(
                                    id='funding-filter',
                                    options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                    value=ALL_FUNDING,
                                    multi=True, className="mb-2"
                                ),
                                dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                            ], className="bg-light")
                        ], className="shadow-sm border-0 rounded h-100 mt-4"),
                    ], **{"aria-label": "Evaluation Filters"}, className="h-100"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        html.Div(id="tab-market-panel", style={"display": "none"}, children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="h6 fw-bold mb-0"),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="h6 fw-bold mb-0"),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="h6 fw-bold mb-0"),
                            className="bg-secondary text-white",
                        ),
                        dbc.CardBody([
                            html.H3("Public Treasury Funds (ARPA)", className="h6 fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H3("Private Philanthropic Capital", className="h6 fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H3("The Fintech Disbursement Layer", className="h6 fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        html.Div(id="tab-2-panel", style={"display": "none"}, children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H2("Complete Verified National Pilot Database", id="directory-table-heading", className="h5 fw-bold"),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="main-content", tabIndex="-1"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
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
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_matrix.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from a11y_helpers import live_region, semantic_heading

CSV_FILENAME = 'gbi_master_database.csv'

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.H4(value, className=f"fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H6([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H6([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H6([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            semantic_heading(
                [html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"],
                level=1,
                visual_level=2,
                class_name="mt-4 fw-bold text-dark",
            ),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-4"),
        ])
    ]),

    # PERSISTENT ACCESSIBLE LIVE REGIONS
    live_region("dashboard-status-live", politeness="polite"),
    live_region("dashboard-alert-live", politeness="assertive"),
    live_region("vendor-status-live", politeness="polite"),
    live_region("vendor-alert-live", politeness="assertive"),
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ])
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

    # DASHBOARD TABS
    dbc.Tabs([

        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-funnel me-2"), "Evaluation Filters"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.Div([
                                dbc.Badge(
                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                    id='active-filter-badge',
                                    color="secondary",
                                    className="w-100 py-2 text-wrap fw-normal",
                                )
                            ], className="mb-3"),

                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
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

                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                value=ALL_STATUSES,
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),

                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                value=ALL_DEMOS,
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                value=ALL_FUNDING,
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-secondary text-white",
                        ),
                        dbc.CardBody([
                            semantic_heading("Public Treasury Funds (ARPA)", level=3, visual_level=6, class_name="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            semantic_heading("Private Philanthropic Capital", level=3, visual_level=6, class_name="fw-bold text-success"),

                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            semantic_heading("The Fintech Disbursement Layer", level=3, visual_level=6, class_name="fw-bold text-info"),

                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            semantic_heading("National GBI/UBI Directory", level=2, class_name="visually-hidden"),
                            semantic_heading("Complete Verified National Pilot Database", level=3, visual_level=5, class_name="fw-bold"),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('vendor-status-live', 'children'),
     Output('vendor-alert-live', 'children')],
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        statuses = selected_statuses or []
        demos = selected_demos or []
        funding = selected_funding or []
        filtered_df = df[
            (df['Status'].isin(statuses)) &
            (df['Demographic'].isin(demos)) &
            (df['Funding_Category'].isin(funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        if vendor_counts.empty:
            fig = px.bar(title='Verified Market Share: Guaranteed Income Intake Providers')
            fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig, "", "No verified intake providers match the selected filters."

        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        status_msg = (
            f"Vendor market share chart updated: {len(filtered_df)} verified pilots "
            f"across {len(vendor_counts)} intake providers."
        )
        return fig, status_msg, ""
    return dash.no_update, dash.no_update, dash.no_update
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure'),
     Output('dashboard-status-live', 'children'),
     Output('dashboard-alert-live', 'children')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    statuses = selected_statuses or []
    demos = selected_demos or []
    active_funding = selected_funding or []
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding or []

    filtered_df = df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()
    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    status_color_map = {
        'Active Pilot': '#005A9C',
        'Target Opportunity': '#B84000',
        'Completed': '#007256',
        'Banned / Blocked': '#6A3D9A',
    }
    status_symbol_map = {
        'Active Pilot': 'circle',
        'Target Opportunity': 'diamond',
        'Completed': 'square',
        'Banned / Blocked': 'triangle-up',
    }
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', symbol='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_map=status_color_map,
        symbol_map=status_symbol_map,
        color_discrete_sequence=['#005A9C', '#B84000', '#007256', '#6A3D9A']
    )
    fig_matrix.update_traces(
        marker=dict(line=dict(width=1.5, color='#222222'), opacity=0.9),
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    if filtered_df.empty:
        status_msg = ""
        alert_msg = "No programs match the current filter selection. Strategic evaluation charts are empty."
    else:
        status_msg = (
            f"Dashboard updated ({current_label}): showing {len(filtered_df)} programs "
            f"across {filtered_df['Funding_Category'].nunique()} funding categories."
        )
        alert_msg = ""

    return fig_map, fig_donut, fig_matrix, status_msg, alert_msg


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    status_color = "warning" if loc_data['Status'] == "Target Opportunity" else "success" if "Active Pilot" in loc_data['Status'] else "secondary" if "Completed" in loc_data['Status'] else "danger"

    content_elements = [
        semantic_heading(loc_data['Jurisdiction'], level=2, visual_level=4, class_name="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr()
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], level=3, visual_level=6, class_name="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        semantic_heading("Methodology & Framework Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0")
        ], className="bg-white p-3 rounded border mb-3"),

        semantic_heading("Policy Evaluation Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3")
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            semantic_heading([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], level=3, visual_level=6, class_name="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return True, html.Div(content_elements)
    return True, build_offcanvas_content(loc_data)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from a11y_helpers import (
    accessible_graph_region,
    decorative_icon,
    render_accessible_table,
    render_summary_text,
)

CSV_FILENAME = 'gbi_master_database.csv'

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        autosize=True,
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 44, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        autosize=True,
        showlegend=False,
        margin={"r": 20, "t": 44, "l": 20, "b": 20},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.H4(value, className=f"fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H6([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H6([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H6([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ])
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

    # DASHBOARD TABS
    dbc.Tabs([

        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Div([
                                dbc.Badge(
                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                    id='active-filter-badge',
                                    color="secondary",
                                    className="w-100 py-2 text-wrap fw-normal",
                                )
                            ], className="mb-3"),

                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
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

                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                value=ALL_STATUSES,
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),

                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                value=ALL_DEMOS,
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                value=ALL_FUNDING,
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh', 'minHeight': '360px'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh', 'minHeight': '300px'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh', 'minHeight': '320px'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh', 'minHeight': '360px'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh', 'minHeight': '360px'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "min(480px, 100vw)", "maxWidth": "100vw"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0
df_table = df[['Jurisdiction', 'Status', 'Funding_Category', 'Intake_Partner', 'Disbursement_Partner', 'Demographic', 'Cohort_Size', 'Opportunity_Score']].copy()

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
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
</html>"""
server = app.server

app.layout = dbc.Container([
    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([decorative_icon("bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-4"),
        ])
    ]),

    # DASHBOARD TABS
    dbc.Tabs([
        
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='metric-toggle',
                                options=[
                                    {'label': ' Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                    {'label': ' Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                    {'label': ' Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                    {'label': ' Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'}
                                ],
                                value='Opportunity_Score', clearable=False, className="mb-3"
                            ),
                            
                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in df['Status'].unique()],
                                value=df['Status'].unique().tolist(),
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),
                            
                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in df['Demographic'].unique()],
                                value=df['Demographic'].unique().tolist(),
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            html.Label("4. Funding Mechanism:", htmlFor="funding-filter", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in df['Funding_Category'].unique()],
                                value=df['Funding_Category'].unique().tolist(),
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-3"),
                            html.Hr(),
                            html.Label("5. Inspect Jurisdiction Dossier (Keyboard Selector):", htmlFor="jurisdiction-detail-selector", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='jurisdiction-detail-selector',
                                options=[{'label': j, 'value': j} for j in sorted(df['Jurisdiction'].unique())],
                                placeholder="Select a jurisdiction to open details...",
                                clearable=True,
                                className="mb-2"
                            ),

                            html.Hr(),
                            html.Label("5. Inspect Program Details (Keyboard Accessible):", htmlFor="program-selector", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='program-selector',
                                options=[{'label': j, 'value': j} for j in sorted(df['Jurisdiction'].unique())],
                                value=None,
                                placeholder="Select a jurisdiction...",
                                searchable=True,
                                clearable=True,
                                className="mb-2"
                            ),
                            dbc.Button("Open Details", id='open-details-btn', color="primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([
                            accessible_graph_region(
                                dcc.Graph(id='gbi-map', style={'height': '48vh'}),
                                region_label="National Guaranteed Basic Income Pilots Geographic Map",
                                summary_id="gbi-map-summary",
                                table_id="gbi-map-table",
                                summary_title="Geographic Map Summary",
                            )
                        ], className="p-2")
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    accessible_graph_region(
                                        dcc.Graph(id='funding-donut', style={'height': '32vh'}),
                                        region_label="Funding Source Distribution Donut Chart",
                                        summary_id="funding-donut-summary",
                                        table_id="funding-donut-table",
                                        summary_title="Funding Distribution Summary",
                                    )
                                ], className="p-2")
                            ], className="shadow-sm border-0 rounded mb-4")
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),
                        
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([
                                    accessible_graph_region(
                                        dcc.Graph(id='risk-matrix', style={'height': '36vh'}),
                                        region_label="Strategic Evaluation Need versus Pilot Viability Scatter Plot",
                                        summary_id="risk-matrix-summary",
                                        table_id="risk-matrix-table",
                                        summary_title="Need vs. Viability Matrix Summary",
                                    )
                                ], className="p-2")
                            ], className="shadow-sm border-0 rounded mb-4")
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            accessible_graph_region(
                                dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'}),
                                region_label="Verified Intake Partner Market Share Bar Chart",
                                summary_id="vendor-bar-summary",
                                table_id="vendor-bar-table",
                                summary_title="Intake Partner Market Share Summary",
                            )
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([decorative_icon("bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
                            html.P("Search, sort, select any row with keyboard or mouse to inspect Program Intelligence Details, and export program parameters.", className="text-muted small"),
                            dbc.Button("Open Selected Program Details", id='open-table-details-btn', color="primary", size="sm", className="mb-3"),
                            dash_table.DataTable(
                                id='datatable-interactivity',
                                columns=[
                                    {"name": "Jurisdiction", "id": "Jurisdiction"},
                                    {"name": "Status", "id": "Status"},
                                    {"name": "Intake Partner", "id": "Intake_Partner"},
                                    {"name": "Disbursement Partner", "id": "Disbursement_Partner"},
                                    {"name": "Funding", "id": "Funding_Category"},
                                    {"name": "Demographic", "id": "Demographic"},
                                    {"name": "Cohort Size", "id": "Cohort_Size", "type": "numeric"}
                                ],
                                data=df_table.to_dict('records'),
                                row_selectable="single",
                                selected_rows=[],
                                filter_action="native",
                                sort_action="native",
                                sort_mode="multi",
                                page_action="native",
                                page_current= 0,
                                page_size= 15,
                                style_table={'overflowX': 'auto'},
                                style_cell={'fontFamily': 'system-ui', 'textAlign': 'left', 'padding': '10px'},
                                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'color': '#2c3e50'},
                                style_data_conditional=[
                                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f9f9f9'}
                                ]
                            )
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-5")
                ])
            ])
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        is_open=False, placement="end", keyboard=True, style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('vendor-bar-summary', 'children'),
     Output('vendor-bar-table', 'children')],
    Output('vendor-bar-chart', 'figure'),
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        filtered_df = df[
            (df['Status'].isin(selected_statuses)) &
            (df['Demographic'].isin(selected_demos)) &
            (df['Funding_Category'].isin(selected_funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')

        vendor_table_df = vendor_counts.sort_values(by='Program Count', ascending=False).copy()
        total_verified = int(vendor_table_df['Program Count'].sum()) if not vendor_table_df.empty else 0
        if total_verified > 0:
            vendor_table_df['Share'] = (vendor_table_df['Program Count'] / total_verified * 100.0).round(1)
            top_partners = ", ".join(
                f"{row['Intake_Partner']} ({int(row['Program Count'])}, {row['Share']:.1f}%)"
                for _, row in vendor_table_df.head(3).iterrows()
            )
            vendor_summary = render_summary_text(
                f"Showing {total_verified} verified pilot program(s) across {len(vendor_table_df)} intake partner(s). "
                f"Top providers: {top_partners}."
            )
        else:
            vendor_table_df['Share'] = []
            vendor_summary = render_summary_text("No verified intake partner records match the current filters.")

        vendor_table = render_accessible_table(
            vendor_table_df,
            caption="Verified Intake Partner Market Share",
            columns=[
                ('Intake_Partner', 'Intake Partner'),
                ('Program Count', 'Verified Pilots'),
                ('Share', 'Share (%)'),
            ],
            formatters={'Share': lambda v: f"{float(v):.1f}%"},
            empty_message="No verified intake partners match the current filters.",
        )
        return fig, vendor_summary, vendor_table
    return dash.no_update, dash.no_update, dash.no_update
        return fig
    return dash.no_update

@app.callback(
    Output('funding-filter', 'value'),
    [Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')],
    [State('funding-filter', 'value')],
    prevent_initial_call=True,
)
def sync_funding_filter(donut_click, reset_clicks, current_funding):
    ctx = dash.callback_context
    if not ctx.triggered:
        return dash.no_update

    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0]
    all_categories = df['Funding_Category'].unique().tolist()

    if triggered_prop == 'reset-chart-btn':
        if current_funding == all_categories:
            return dash.no_update
        return all_categories

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict):
            clicked_category = points[0].get('label')
            if clicked_category and clicked_category in all_categories:
                if current_funding == [clicked_category]:
                    return dash.no_update
                return [clicked_category]

    return dash.no_update


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
     Output('risk-matrix', 'figure'),
     Output('gbi-map-summary', 'children'),
     Output('gbi-map-table', 'children'),
     Output('funding-donut-summary', 'children'),
     Output('funding-donut-table', 'children'),
     Output('risk-matrix-summary', 'children'),
     Output('risk-matrix-table', 'children'),
     Output('jurisdiction-detail-selector', 'options')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_click, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    active_funding = selected_funding
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding

    filtered_df = df[
        (df['Status'].isin(selected_statuses)) &
        (df['Demographic'].isin(selected_demos)) &
     Output('program-selector', 'options')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding):
    active_statuses = selected_statuses or []
    active_demos = selected_demos or []
    active_funding = selected_funding or []

    filtered_df = df[
        (df['Status'].isin(active_statuses)) &
        (df['Demographic'].isin(active_demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()

    legend_labels = {
        'Need_Index': 'Structural Need Index (0-100)',
        'Viability_Score': 'Launch Viability Score (0-100)',
        'Opportunity_Score': 'Opportunity Score (0-100)',
        'Cohort_Size': 'Program Scale (Cohort Size)'
    }
    
    current_label = legend_labels.get(selected_metric, 'Value')

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10))
        filtered_df['Visual_Size'] = filtered_df['Visual_Size'] + 4 
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size' 
        color_scale = "Viridis"
        max_map_size = 35
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        hover_name='Jurisdiction', custom_data=['Status', 'Cohort_Size', 'Opportunity_Score'],
        color_continuous_scale=color_scale, size_max=max_map_size, 
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        autosize=True,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        hovertemplate="<b>%{hovertext}</b><br>Status: %{customdata[0]}<br>Cohort Size: %{customdata[1]}<br>Opportunity Score: %{customdata[2]}<extra></extra>"
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
        filtered_df, names='Funding_Category', hole=0.6, 
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='percent+label',
        textposition='auto',
        title="Funding Distribution (Click or Filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        autosize=True,
        margin={"r": 10, "t": 36, "l": 10, "b": 40},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_sequence=px.colors.qualitative.Plotly
    )
    fig_matrix.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        autosize=True,
        margin={"r": 16, "t": 36, "l": 16, "b": 40},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix
        margin={"r": 10, "t": 40, "l": 10, "b": 100}, 
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    if not filtered_df.empty:
        filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100) 
        fig_matrix = px.scatter(
            filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
            custom_data=['Jurisdiction'], title="Strategic Evaluation: Need vs. Pilot Viability",
            labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig_matrix.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{marker.size}<extra></extra>")
    else:
        fig_matrix = px.scatter(title="Strategic Evaluation: Need vs. Pilot Viability")
        
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    # 4. Accessible Summaries & Companion Tables
    if not filtered_df.empty:
        sorted_map_df = filtered_df.sort_values(by=selected_metric, ascending=False)
        top_loc = sorted_map_df.iloc[0]
        total_cohort = int(filtered_df['Cohort_Size'].sum())
        map_summary = render_summary_text(
            f"Displaying {len(filtered_df)} jurisdiction(s) overlaid by {current_label} "
            f"(combined cohort size: {total_cohort:,}). "
            f"Highest {current_label}: {top_loc['Jurisdiction']} ({top_loc[selected_metric]}). "
            f"Use the 'Inspect Jurisdiction Dossier' keyboard selector in the filter panel to open any jurisdiction's full dossier."
        )
    else:
        sorted_map_df = filtered_df
        map_summary = render_summary_text("No jurisdictions match the current filter criteria.")

    map_table = render_accessible_table(
        sorted_map_df,
        caption="Filtered Jurisdictions Mapped by Selected Overlay",
        columns=[
            ('Jurisdiction', 'Jurisdiction'),
            ('Status', 'Status'),
            ('Funding_Category', 'Funding'),
            ('Cohort_Size', 'Cohort Size'),
            ('Need_Index', 'Need'),
            ('Viability_Score', 'Viability'),
            ('Opportunity_Score', 'Opportunity'),
        ],
        formatters={'Cohort_Size': lambda v: f"{int(v):,}" if pd.notna(v) else "0"},
        max_rows=50,
    )

    funding_counts = filtered_df.groupby('Funding_Category').size().reset_index(name='Programs') if not filtered_df.empty else pd.DataFrame(columns=['Funding_Category', 'Programs'])
    if not funding_counts.empty:
        funding_counts = funding_counts.sort_values(by='Programs', ascending=False)
        total_programs = int(funding_counts['Programs'].sum())
        funding_counts['Share'] = (funding_counts['Programs'] / total_programs * 100.0).round(1)
        breakdown_str = ", ".join(
            f"{row['Funding_Category']}: {int(row['Programs'])} ({row['Share']:.1f}%)"
            for _, row in funding_counts.iterrows()
        )
        donut_summary = render_summary_text(
            f"Funding breakdown across {total_programs} program(s): {breakdown_str}. "
            f"Use the Funding Mechanism filter control to filter by category using the keyboard."
        )
    else:
        funding_counts['Share'] = []
        donut_summary = render_summary_text("No funding distribution records match the current filters.")

    donut_table = render_accessible_table(
        funding_counts,
        caption="Funding Source Distribution",
        columns=[
            ('Funding_Category', 'Funding Source'),
            ('Programs', 'Programs'),
            ('Share', 'Share (%)'),
        ],
        formatters={'Share': lambda v: f"{float(v):.1f}%"},
        max_rows=20,
    )

    if not filtered_df.empty:
        avg_need = filtered_df['Need_Index'].mean()
        avg_viability = filtered_df['Viability_Score'].mean()
        status_counts = filtered_df['Status'].value_counts()
        status_str = ", ".join(f"{status}: {count}" for status, count in status_counts.items())
        matrix_summary = render_summary_text(
            f"Plotting {len(filtered_df)} program(s) by Structural Need vs. Launch Viability "
            f"(average Need: {avg_need:.1f}, average Viability: {avg_viability:.1f}). "
            f"Status distribution — {status_str}."
        )
        sorted_matrix_df = filtered_df.sort_values(by='Opportunity_Score', ascending=False)
    else:
        matrix_summary = render_summary_text("No programs match the current filters for the Need vs. Viability matrix.")
        sorted_matrix_df = filtered_df

    matrix_table = render_accessible_table(
        sorted_matrix_df,
        caption="Strategic Evaluation: Need vs. Pilot Viability",
        columns=[
            ('Jurisdiction', 'Jurisdiction'),
            ('Status', 'Status'),
            ('Need_Index', 'Structural Need'),
            ('Viability_Score', 'Launch Viability'),
            ('Opportunity_Score', 'Opportunity Score'),
            ('Cohort_Size', 'Cohort Size'),
        ],
        formatters={'Cohort_Size': lambda v: f"{int(v):,}" if pd.notna(v) else "0"},
        max_rows=50,
    )

    jurisdiction_options = [
        {'label': f"{row['Jurisdiction']} ({row['Status']})", 'value': row['Jurisdiction']}
        for _, row in sorted_matrix_df.iterrows()
    ]

    return (
        fig_map,
        fig_donut,
        fig_matrix,
        map_summary,
        map_table,
        donut_summary,
        donut_table,
        matrix_summary,
        matrix_table,
        jurisdiction_options,
    )


def build_jurisdiction_details(loc_data):
    program_options = [
        {'label': j, 'value': j}
        for j in sorted(filtered_df['Jurisdiction'].unique())
    ]

    return fig_map, fig_donut, fig_matrix, program_options

def _render_program_details(loc_name, is_open):
    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    status_color = "warning" if loc_data['Status'] == "Target Opportunity" else "success" if "Active Pilot" in loc_data['Status'] else "secondary" if "Completed" in loc_data['Status'] else "danger"

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr()
    ]

    content_elements.append(
        html.Div([
            html.P([decorative_icon("bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([decorative_icon("bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([decorative_icon("bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([decorative_icon("bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0")
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3")
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            html.H6([decorative_icon("bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.Em(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return html.Div(content_elements)
            html.H6([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return True, html.Div(content_elements)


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    [Input("gbi-map", "clickData"), Input("risk-matrix", "clickData")],
    [State("offcanvas-details", "is_open")]
)
def display_click_data(map_click, matrix_click, is_open):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_jurisdiction_details(matching_rows.iloc[0])


@app.callback(
    [Output("offcanvas-details", "is_open", allow_duplicate=True),
     Output("offcanvas-content", "children", allow_duplicate=True)],
    [Input("jurisdiction-detail-selector", "value")],
    [State("offcanvas-details", "is_open")],
    prevent_initial_call=True,
)
def display_selected_jurisdiction(selected_jurisdiction, is_open):
    if not selected_jurisdiction:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == selected_jurisdiction]
    if matching_rows.empty:
        return is_open, dash.no_update

    return True, build_jurisdiction_details(matching_rows.iloc[0])
    return _render_program_details(loc_name, is_open)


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
        State("program-selector", "value"),
        State("datatable-interactivity", "data"),
    ],
    prevent_initial_call=True,
)
def display_keyboard_program_details(
    open_btn_clicks,
    selected_rows,
    open_table_btn_clicks,
    is_open,
    selected_program,
    table_data,
):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    loc_name = None
    if trigger_id == 'open-details-btn' and open_btn_clicks:
        loc_name = selected_program
    elif trigger_id in ('datatable-interactivity', 'open-table-details-btn'):
        if selected_rows and isinstance(selected_rows, list):
            row_idx = selected_rows[0]
            rows_source = table_data if isinstance(table_data, list) else df_table.to_dict('records')
            if isinstance(row_idx, int) and 0 <= row_idx < len(rows_source):
                loc_name = rows_source[row_idx].get('Jurisdiction')

    return _render_program_details(loc_name, is_open)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
import datetime
import os
import dash
from dash import dcc, html, Input, Output, State, dash_table
from dash.dash_table.Format import Format, Scheme, Symbol
import dash_bootstrap_components as dbc
import plotly.express as px
import pandas as pd
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, 'gbi_master_database.csv')
STALE_THRESHOLD_DAYS = 180

REQUIRED_COLUMNS = (
    'Jurisdiction',
    'Lat',
    'Lon',
    'Status',
    'Need_Index',
    'Viability_Score',
    'Funding_Category',
    'Funding_Detail',
    'Demographic',
    'Intake_Partner',
    'Disbursement_Partner',
    'Vendor_Rationale',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Monthly_Amount_Min',
    'Monthly_Amount_Max',
    'Timeline',
    'Need_Math',
    'Viability_Math',
    'Rationale',
    'Eval_Link',
    'Last_Verified_Date',
    'Source_URL',
)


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

    for num_col in ('Need_Index', 'Viability_Score', 'Cohort_Size', 'Monthly_Amount_Min', 'Monthly_Amount_Max'):
        dataframe[num_col] = pd.to_numeric(dataframe[num_col], errors='coerce')

    dataframe['Opportunity_Score'] = (
        (dataframe['Viability_Score'] * 0.6) + (dataframe['Need_Index'] * 0.4)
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

    for raw_val in dataframe['Last_Verified_Date']:
        text = '' if pd.isna(raw_val) else str(raw_val).strip()
        try:
            verified_date = datetime.date.fromisoformat(text)
            parsed_dates.append(verified_date)
            if (ref_date - verified_date).days > stale_threshold_days:
                stale_count += 1
        except ValueError:
            stale_count += 1

    latest_date = max(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    oldest_date = min(parsed_dates).isoformat() if parsed_dates else 'Unknown'
    return {
        'latest_date': latest_date,
        'oldest_date': oldest_date,
        'stale_count': stale_count,
        'total_count': len(dataframe),
        'stale_threshold_days': stale_threshold_days,
    }


def is_record_stale(
    verified_date_value,
    today: datetime.date | None = None,
    stale_threshold_days: int = STALE_THRESHOLD_DAYS,
) -> bool:
    """Return True if a single record's Last_Verified_Date is invalid or exceeds the staleness threshold."""
    ref_date = today or datetime.date.today()
    text = '' if pd.isna(verified_date_value) else str(verified_date_value).strip()
    try:
        verified_date = datetime.date.fromisoformat(text)
    except ValueError:
        return True
    return (ref_date - verified_date).days > stale_threshold_days


def build_freshness_badges(summary: dict) -> html.Div:
    """Render header badges displaying dataset verification freshness and staleness status."""
    stale_count = summary['stale_count']
    threshold = summary['stale_threshold_days']
    latest_date = summary['latest_date']
    total_count = summary['total_count']

    badges = [
        dbc.Badge(
            [
                html.I(className="bi bi-patch-check-fill me-1"),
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
                    html.I(className="bi bi-exclamation-triangle-fill me-1"),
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
                    html.I(className="bi bi-clock-history me-1"),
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
# 1. Read-Only Master Directory Load (CSV Single Source of Truth)
# ---------------------------------------------------------
df = load_dataset(CSV_FILENAME)
freshness_summary = compute_freshness_summary(df)

df_table = df[
    [
        'Jurisdiction',
        'Status',
        'Funding_Category',
        'Intake_Partner',
        'Disbursement_Partner',
        'Demographic',
        'Cohort_Size',
        'Disbursement_Monthly',
        'Monthly_Amount_Min',
        'Monthly_Amount_Max',
        'Last_Verified_Date',
        'Opportunity_Score',
    ]
].copy()
df_table_records = df_table.where(pd.notna(df_table), None).to_dict('records')

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ], md=8),
        dbc.Col([
            build_freshness_badges(freshness_summary),
        ], md=4, className="d-flex justify-content-md-end align-items-start"),
    ], className="align-items-center"),

    # DASHBOARD TABS
    dbc.Tabs([
        
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='metric-toggle',
                                options=[
                                    {'label': ' Gap Analysis (Structural Need Index)', 'value': 'Need_Index'},
                                    {'label': ' Launch Viability (Risk Score)', 'value': 'Viability_Score'},
                                    {'label': ' Proactive Pipeline (Opportunity Score)', 'value': 'Opportunity_Score'},
                                    {'label': ' Program Scale (Cohort Size Area)', 'value': 'Cohort_Size'}
                                ],
                                value='Opportunity_Score', clearable=False, className="mb-3"
                            ),
                            
                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in df['Status'].unique()],
                                value=df['Status'].unique().tolist(),
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),
                            
                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in df['Demographic'].unique()],
                                value=df['Demographic'].unique().tolist(),
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in df['Funding_Category'].unique()],
                                value=df['Funding_Category'].unique().tolist(),
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),
                        
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilots.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '50vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="fw-bold bg-secondary text-white"),
                        dbc.CardBody([
                            html.H6("Public Treasury Funds (ARPA)", className="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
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
                                    {
                                        "name": "Monthly Min ($)",
                                        "id": "Monthly_Amount_Min",
                                        "type": "numeric",
                                        "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_prefix="$").group(True),
                                    },
                                    {
                                        "name": "Monthly Max ($)",
                                        "id": "Monthly_Amount_Max",
                                        "type": "numeric",
                                        "format": Format(precision=0, scheme=Scheme.fixed, symbol=Symbol.yes, symbol_prefix="$").group(True),
                                    },
                                    {"name": "Last Verified", "id": "Last_Verified_Date"},
                                ],
                                data=df_table_records,
                                filter_action="native",
                                sort_action="native",
                                sort_mode="multi",
                                page_action="native",
                                page_current= 0,
                                page_size= 15,
                                style_table={'overflowX': 'auto'},
                                style_cell={
                                    'fontFamily': 'system-ui',
                                    'fontSize': '13px',
                                    'textAlign': 'left',
                                    'padding': '6px 8px',
                                    'whiteSpace': 'normal',
                                    'height': 'auto',
                                },
                                style_header={'backgroundColor': '#f8f9fa', 'fontWeight': 'bold', 'color': '#2c3e50'},
                                style_data_conditional=[
                                    {'if': {'row_index': 'odd'}, 'backgroundColor': '#f9f9f9'}
                                ]
                            )
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-5")
                ])
            ])
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    Output('vendor-bar-chart', 'figure'),
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        filtered_df = df[
            (df['Status'].isin(selected_statuses)) &
            (df['Demographic'].isin(selected_demos)) &
            (df['Funding_Category'].isin(selected_funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        return fig
    return dash.no_update

@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_click, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    active_funding = selected_funding
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding

    filtered_df = df[
        (df['Status'].isin(selected_statuses)) &
        (df['Demographic'].isin(selected_demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()

    legend_labels = {
        'Need_Index': 'Structural Need Index (0-100)',
        'Viability_Score': 'Launch Viability Score (0-100)',
        'Opportunity_Score': 'Opportunity Score (0-100)',
        'Cohort_Size': 'Program Scale (Cohort Size)'
    }
    
    current_label = legend_labels.get(selected_metric, 'Value')

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10))
        filtered_df['Visual_Size'] = filtered_df['Visual_Size'] + 4 
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size' 
        color_scale = "Viridis"
        max_map_size = 35
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=['Status', 'Cohort_Size', 'Opportunity_Score'],
        color_continuous_scale=color_scale, size_max=max_map_size, 
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate="<b>%{hovertext}</b><br>Status: %{customdata[0]}<br>Cohort Size: %{customdata[1]}<br>Opportunity Score: %{customdata[2]}<extra></extra>"
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6, 
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100}, 
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    if not filtered_df.empty:
        filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100) 
        fig_matrix = px.scatter(
            filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
            custom_data=['Jurisdiction'], title="Strategic Evaluation: Need vs. Pilot Viability",
            labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
            color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig_matrix.update_traces(hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{marker.size}<extra></extra>")
    else:
        fig_matrix = px.scatter(title="Strategic Evaluation: Need vs. Pilot Viability")
        
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix

def build_detail_content(loc_data: pd.Series, today: datetime.date | None = None) -> html.Div:
    """Build the offcanvas intelligence detail panel for a selected jurisdiction."""
    status_color = (
        "warning" if loc_data['Status'] == "Target Opportunity"
        else "success" if "Active Pilot" in loc_data['Status']
        else "secondary" if "Completed" in loc_data['Status']
        else "danger"
    )

    disb_text = loc_data.get('Disbursement_Monthly', 'N/A')
    min_amt = loc_data.get('Monthly_Amount_Min')
    max_amt = loc_data.get('Monthly_Amount_Max')
    numeric_range_label = ""
    if pd.notna(min_amt) and pd.notna(max_amt):
        min_int, max_int = int(round(float(min_amt))), int(round(float(max_amt)))
        if min_int == max_int:
            numeric_range_label = f" (${min_int:,}/mo recurring)"
        else:
            numeric_range_label = f" (${min_int:,}–${max_int:,}/mo recurring)"

    verified_date = '' if pd.isna(loc_data.get('Last_Verified_Date')) else str(loc_data.get('Last_Verified_Date')).strip()
    record_stale = is_record_stale(verified_date, today=today)
    source_url = '' if pd.isna(loc_data.get('Source_URL')) else str(loc_data.get('Source_URL')).strip()
    eval_link = '' if pd.isna(loc_data.get('Eval_Link')) else str(loc_data.get('Eval_Link')).strip()
    eval_summary = '' if pd.isna(loc_data.get('Eval_Summary')) else str(loc_data.get('Eval_Summary')).strip()
    eff_score = loc_data.get('Effectiveness_Score')

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), f"{int(loc_data['Cohort_Size']):,}" if pd.notna(loc_data['Cohort_Size']) else "N/A"], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), f"{disb_text}{numeric_range_label}"], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    provenance_children = [
        html.H6([html.I(className="bi bi-shield-check me-2"), "Verified Provenance & Evaluation"], className="fw-bold text-dark mb-2"),
        html.P([
            html.B("Last Verified: "),
            verified_date or "Unknown",
            " ",
            dbc.Badge("Stale", color="danger", className="ms-1") if record_stale else dbc.Badge("Current", color="success", className="ms-1"),
        ], className="small text-dark mb-1"),
    ]
    if source_url:
        provenance_children.append(
            html.P([
                html.B("Primary Source: "),
                html.A(source_url, href=source_url, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    if eval_link:
        provenance_children.append(
            html.P([
                html.B("Evaluation Report: "),
                html.A(eval_link, href=eval_link, target="_blank", rel="noopener noreferrer", className="text-break"),
            ], className="small mb-1")
        )
    else:
        provenance_children.append(
            html.P([html.B("Evaluation Report: "), html.Span("No standalone evaluation report linked yet.", className="text-muted")], className="small mb-1")
        )
    if pd.notna(eff_score):
        provenance_children.append(
            html.P([html.B("Effectiveness Score: "), f"{float(eff_score):g}/100"], className="small text-dark mb-1")
        )
    if eval_summary:
        provenance_children.append(
            html.P(eval_summary, className="small text-muted mb-0 bg-white p-2 rounded border mt-1")
        )

    content_elements.append(
        html.Div(provenance_children, className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            html.H6([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], className="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return html.Div(content_elements)


@app.callback(
    [Output("offcanvas-details", "is_open"), Output("offcanvas-content", "children")],
    [Input("gbi-map", "clickData"), Input("risk-matrix", "clickData")],
    [State("offcanvas-details", "is_open")]
)
def display_click_data(map_click, matrix_click, is_open):
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
    loc_name = None
    if trigger_id == 'gbi-map' and map_click:
        loc_name = map_click['points'][0].get('hovertext')
    elif trigger_id == 'risk-matrix' and matrix_click:
        loc_name = matrix_click['points'][0].get('customdata')[0]

    if not loc_name:
        return is_open, dash.no_update

    loc_data = df[df['Jurisdiction'] == loc_name].iloc[0]
    return True, build_detail_content(loc_data)

if __name__ == '__main__':
    app.run(debug=True)
    
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np

CSV_FILENAME = 'gbi_master_database.csv'

# Colorblind-safe (Okabe-Ito / Tol inspired) palette with >= 5.20:1 contrast on #ffffff
ACCESSIBLE_CHART_PALETTE = [
    '#005a9c',
    '#c43e00',
    '#007256',
    '#6b3fa0',
    '#8a5a00',
    '#a61c5c',
    '#2c3e50',
    '#4f6d1a',
]

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_layout(
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H2(loc_data['Jurisdiction'], className="h4 text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H3([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="h6 fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H3([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="h6 fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H3([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="h6 fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H3([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="h6 fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H3("Methodology & Framework Rationale", className="h6 fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H3("Policy Evaluation Rationale", className="h6 fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H3([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="h6 fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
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
</html>"""
server = app.server

app.layout = dbc.Container([
    html.A("Skip to main content", href="#main-content", className="visually-hidden-focusable"),

    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    html.Header([
        dbc.Row([
            dbc.Col([
                html.H1([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="h2 mt-4 fw-bold text-dark"),
                html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
            ])
        ]),
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    html.Section(
        dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),
        **{"aria-label": "Key performance indicators"},
    ),

    # DASHBOARD TABS NAVIGATION
    html.Nav(
        dbc.Tabs([
            dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1"),
            dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market"),
            dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2"),
        ], id="tabs", active_tab="tab-1", className="mt-2"),
        **{"aria-label": "Dashboard sections"},
    ),

    # MAIN CONTENT PANELS
    html.Main([
        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        html.Div(id="tab-1-panel", style={"display": "block"}, children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    html.Aside([
                        dbc.Card([
                            dbc.CardHeader(
                                html.H2([html.I(className="bi bi-funnel me-2"), "Evaluation Filters"], className="h6 fw-bold mb-0"),
                                className="bg-dark text-white",
                            ),
                            dbc.CardBody([
                                html.Div([
                                    dbc.Badge(
                                        f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                        id='active-filter-badge',
                                        color="secondary",
                                        className="w-100 py-2 text-wrap fw-normal",
                                    )
                                ], className="mb-3"),

                                html.Label("1. Forecast Overlay:", id="metric-toggle-label", htmlFor="metric-toggle", className="fw-bold mb-2 text-dark"),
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

                                html.Fieldset([
                                    html.Legend("2. Project Status:", id="status-filter-legend", className="fw-bold mb-2 text-dark fs-6 float-none"),
                                    dcc.Checklist(
                                        id='status-filter',
                                        options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                        value=ALL_STATUSES,
                                        labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                        inputStyle={'marginRight': '8px'},
                                    ),
                                ], className="border-0 p-0 mb-3"),

                                html.Label("3. Target Demographic:", id="demo-filter-label", htmlFor="demo-filter", className="fw-bold mb-2 text-dark"),
                                dcc.Dropdown(
                                    id='demo-filter',
                                    options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                    value=ALL_DEMOS,
                                    multi=True, className="mb-3"
                                ),

                                html.Label("4. Funding Mechanism:", id="funding-filter-label", htmlFor="funding-filter", className="fw-bold mb-2 text-dark"),
                                dcc.Dropdown(
                                    id='funding-filter',
                                    options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                    value=ALL_FUNDING,
                                    multi=True, className="mb-2"
                                ),
                                dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                            ], className="bg-light")
                        ], className="shadow-sm border-0 rounded h-100 mt-4"),
                    ], **{"aria-label": "Evaluation Filters"}, className="h-100"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        html.Div(id="tab-market-panel", style={"display": "none"}, children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"], className="h6 fw-bold mb-0"),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="h6 fw-bold mb-0"),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            html.H2([html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"], className="h6 fw-bold mb-0"),
                            className="bg-secondary text-white",
                        ),
                        dbc.CardBody([
                            html.H3("Public Treasury Funds (ARPA)", className="h6 fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H3("Private Philanthropic Capital", className="h6 fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),

                            html.H3("The Fintech Disbursement Layer", className="h6 fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        html.Div(id="tab-2-panel", style={"display": "none"}, children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.H2("Complete Verified National Pilot Database", id="directory-table-heading", className="h5 fw-bold"),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="main-content", tabIndex="-1"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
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
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0

@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=ACCESSIBLE_CHART_PALETTE
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none',
        marker=dict(line=dict(color='#ffffff', width=2))
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE
    )
    fig_matrix.update_traces(
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    return fig_map, fig_donut, fig_matrix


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
import os
from urllib.parse import urlparse
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import plotly.express as px
import plotly.graph_objects as go
import pandas as pd
import numpy as np
from a11y_helpers import live_region, semantic_heading

CSV_FILENAME = 'gbi_master_database.csv'

# ---------------------------------------------------------
# 1. 100% Fact-Checked & Verified Master Directory
# ---------------------------------------------------------
full_data = [
    # WASHINGTON
    {
        'Jurisdiction': 'King County, WA (GRIT)', 'Lat': 47.6062, 'Lon': -122.3321, 'Status': 'Active Pilot',
        'Need_Index': 70, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'King County Regional Funds & United Way PNW', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'United Way PNW',
        'Vendor_Rationale': 'ARPA-backed regional funds required strict federal eligibility screening handled by an enterprise platform.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Housing Cost Burden (32) + Cost of Living (23) + Cliff Risk (15) = 70',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Regional coalition pilot specifically targeting housing displacement in King County.',
        'Deployment_Playbook': 'WHO: King County Human Services. WHAT: Scale regional cross-agency safety-net exemptions. WHEN: Q4 2026.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Tacoma, WA (GRIT 1.0 & 2.0)', 'Lat': 47.2529, 'Lon': -122.4443, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'City of Tacoma & Mayors for a Guaranteed Income', 'Demographic': 'Families / ALICE',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Centralized intake for multi-city pilots to standardize academic RCT data.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Jun 2023',
        'Need_Math': 'ALICE Population Gap (34) + Housing Cost (24) + Cliff Risk (16) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted ALICE households navigating benefits cliffs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. 100% of participants maintained or improved housing stability.',
        'Eval_Link': 'https://www.uwpc.org/grit'
    },
    # RHODE ISLAND (Fact-Checked Providence Update)
    {
        'Jurisdiction': 'Providence, RI (Guaranteed Income)', 'Lat': 41.8240, 'Lon': -71.4128, 'Status': 'Completed',
        'Need_Index': 82, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Private Philanthropy & City ARPA Extension', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Amos House', 'Disbursement_Partner': 'Commercial Fintech',
        'Vendor_Rationale': 'Administered by local CBO Amos House and evaluated by UPenn CGIR.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Apr 2023',
        'Need_Math': 'Urban Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Providence pilot successfully concluded after 18 months, proving significant economic stability gains for low-income residents.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 92, 'Eval_Summary': 'Evaluated by UPenn CGIR. Demonstrated a 46% average increase in income volatility cushioning and high spending in food and retail.',
        'Eval_Link': 'https://www.penncgir.org/providence-gi-providence-ri'
    },
    # MISSOURI
    {
        'Jurisdiction': 'St. Louis, MO (STL GBI)', 'Lat': 38.6270, 'Lon': -90.1994, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 68, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of St. Louis ARPA Allocation ($5M via Mayor Tishaura Jones)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'FORWARD', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Enterprise SaaS selected to prevent ARPA fraud and handle multi-agency duplication checks; specialized fintech provided unbanked access.',
        'Cohort_Size': 540, 'Disbursement_Monthly': '$500', 'Timeline': 'Dec 2023 – Present',
        'Need_Math': 'Child Poverty (38) + Housing Cost (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Scrutiny (-20) - Waiver Gaps (-12) = 68',
        'Rationale': 'Targeting parents/guardians with children enrolled in St. Louis Public Schools.',
        'Deployment_Playbook': 'WHO: St. Louis Mayor. WHAT: Fortify public reporting to defend pilot legitimacy against state preemption bills. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # ILLINOIS
    {
        'Jurisdiction': 'Cook County, IL (Promise)', 'Lat': 41.8159, 'Lon': -87.8778, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': '$7.5M Permanent County Budget Line (Originally $42M ARPA)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Enterprise software (AidKit) procured for federal-grade compliance dashboards, routing capital through GiveDirectly.',
        'Cohort_Size': 3250, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2025 – Present (Permanent)',
        'Need_Math': 'Child Poverty (35) + Housing Cost (27) + Cliff Risk (20) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Permanent Budget (+4) = 92',
        'Rationale': 'Transitioned from $42M ARPA pilot to become the first permanent county-level UBI program in the US.',
        'Deployment_Playbook': 'WHO: Bureau of Economic Dev. WHAT: Provide long-term SaaS compliance tracking as permanent funding scales.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Chicago, IL (Resilient Communities)', 'Lat': 41.8781, 'Lon': -87.6298, 'Status': 'Completed',
        'Need_Index': 84, 'Viability_Score': 88, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Municipal Allocation ($31.5M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit / YWCA', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'City utilized AidKit and trusted local nonprofits for intake to overcome government distrust, while GiveDirectly executed the massive $31M ARPA payout.',
        'Cohort_Size': 5000, 'Disbursement_Monthly': '$500', 'Timeline': 'Apr 2022 – Apr 2023',
        'Need_Math': 'Pandemic Impact (40) + Housing Cost (24) + Cliff Risk (20) = 84',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'One of the largest municipal cash assistance pilots in modern US history.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Evaluated by the UChicago Inclusive Economy Lab. Food insecurity dropped by 14 percentage points.',
        'Eval_Link': 'https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/'
    },
    {
        'Jurisdiction': 'Evanston, IL (GI Pilot)', 'Lat': 42.0451, 'Lon': -87.6877, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 90, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal ARPA Funds & Northwestern University', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Evanston / Northwestern', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'City prioritized a local academic partnership with Northwestern University to track program outcomes.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2023',
        'Need_Math': 'Socioeconomic Disparity (25) + Housing Cost (25) + Cliff Risk (15) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted low-income residents, young adults, and seniors; supported by Northwestern research.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Demonstrated immediate reduction in financial stress and sustained utility payment compliance.',
        'Eval_Link': 'https://www.cityofevanston.org/'
    },
    # CALIFORNIA
    {
        'Jurisdiction': 'Stockton, CA (SEED)', 'Lat': 37.9577, 'Lon': -121.2908, 'Status': 'Completed',
        'Need_Index': 78, 'Viability_Score': 95, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Economic Security Project & Private Philanthropy', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Economic Security Project', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Philanthropic model optimized for speed and academic tracking without Treasury reporting.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$500', 'Timeline': 'Feb 2019 – Feb 2021',
        'Need_Math': 'Historic Poverty Baseline (35) + Housing Cost (25) + Cliff Risk (18) = 78',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-5) = 95',
        'Rationale': 'Landmark demonstration proving cash transfers increased full-time employment.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 94,
        'Eval_Summary': 'Evaluated by the Stanford Basic Income Lab. Full-time employment rose by 12%; 40% of funds spent on food.',
        'Eval_Link': 'https://sbilab.stanford.edu/research/stockton-economic-empowerment-demonstration-seed'
    },
    {
        'Jurisdiction': 'Los Angeles County, CA (Breathe)', 'Lat': 34.0522, 'Lon': -118.2437, 'Status': 'Active Pilot',
        'Need_Index': 86, 'Viability_Score': 94, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'County General Fund & Federal ARPA mix', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Complex academic RCT required AidKit\'s highly customizable intake routing and secure data handling.',
        'Cohort_Size': 1000, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jan 2022 – Present',
        'Need_Math': 'Foster Instability (38) + Housing Cost (30) + Cliff Risk (18) = 86',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-6) = 94',
        'Rationale': 'Multi-year public pilot targeting transition-age foster youth and low-income families.',
        'Deployment_Playbook': 'WHO: County Supervisors. WHAT: Expand longitudinal tracking for youth employment outcomes.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'San Francisco, CA (Abundant Birth)', 'Lat': 37.7749, 'Lon': -122.4194, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 93, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'SF Dept of Public Health & Private Donors', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'SF Dept of Public Health', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house public health intake ensured seamless integration with Medi-Cal exemption protocols.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2020 – Present',
        'Need_Math': 'Racial Birth Disparities (39) + Housing Cost (29) + Cliff Risk (20) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-7) = 93',
        'Rationale': 'Provides $1,000/month to expectant mothers to combat systemic maternal health inequities.',
        'Deployment_Playbook': 'WHO: SF Dept of Public Health. WHAT: Expand statewide Medi-Cal exemption integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Compton, CA (Compton Pledge)', 'Lat': 33.8958, 'Lon': -118.2201, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (JFI)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Private trust-based platform selected explicitly to protect undocumented participants from government data-sharing.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$600', 'Timeline': '2020 – 2022',
        'Need_Math': 'Racial Wealth Disparity (38) + Housing Cost (28) + Cliff Risk (22) = 88',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the largest privately funded pilots in California, explicitly including undocumented residents.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated increased household spending on health care and nutrition; sustained credit score stability.',
        'Eval_Link': 'https://comptonpledge.org/'
    },
    {
        'Jurisdiction': 'Santa Clara County, CA', 'Lat': 37.3541, 'Lon': -121.9552, 'Status': 'Active Pilot',
        'Need_Index': 82, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'County General Fund ($1.2M)', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'County Social Services', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Direct integration with county foster care databases allowed for secure in-house municipal intake.',
        'Cohort_Size': 72, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Jun 2020 – Present',
        'Need_Math': 'Foster Aging Out Risk (38) + High Housing Cost (30) + Cliff Risk (14) = 82',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'First county-funded basic income pilot in the US supporting youth transitioning out of foster care.',
        'Deployment_Playbook': 'WHO: County Board. WHAT: Scale to older foster alumni.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Oakland, CA (Oakland Resilient)', 'Lat': 37.8044, 'Lon': -122.2712, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Blue Meridian)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Trust-based model explicitly targeted families of color and undocumented groups without leveraging government tracking.',
        'Cohort_Size': 600, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2023',
        'Need_Math': 'Urban Wealth Gap (35) + Housing Burden (30) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': '100% privately funded pilot aimed at eliminating the racial wealth gap in East Oakland.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Demonstrated massive gains in food security and a reduction in predatory payday loan usage.',
        'Eval_Link': 'https://oaklandresilientfamilies.org/'
    },
    {
        'Jurisdiction': 'San Diego, CA (For Every Child)', 'Lat': 32.7157, 'Lon': -117.1611, 'Status': 'Completed',
        'Need_Index': 80, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Jewish Family Service', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local non-profits vetted families directly through existing social safety net pipelines to reduce friction.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Child Poverty (32) + Housing Burden (28) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'Targeted families in border zip codes suffering from extreme housing cost burdens.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by UC San Diego. 100% of participants stayed housed despite rent increases in the metro area.',
        'Eval_Link': 'https://www.sandiegoforeverychild.org/'
    },
    # COLORADO
    {
        'Jurisdiction': 'Denver, CO (Basic Income Project)', 'Lat': 39.7392, 'Lon': -104.9903, 'Status': 'Completed',
        'Need_Index': 74, 'Viability_Score': 88, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy & Impact Charitable ($10.8M+ distributed)', 'Demographic': 'Unhoused / At-Risk',
        'Intake_Partner': 'Denver Basic Income Project', 'Disbursement_Partner': 'Impact Charitable',
        'Vendor_Rationale': 'Rigorous randomized controlled trial tracking unhoused populations, fiscal sponsorship managed via Impact Charitable.',
        'Cohort_Size': 800, 'Disbursement_Monthly': '$500 - $1,000 tiered', 'Timeline': 'July 2021 – Dec 2023',
        'Need_Math': 'Unhoused Density (35) + Housing Cost (29) + Cliff Risk (10) = 74',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First and largest project in the US studying guaranteed income for individuals experiencing homelessness.',
        'Deployment_Playbook': None,
        'Effectiveness_Score': 94, 'Eval_Summary': 'Evaluated by DU Center for Housing and Homelessness Research. Demonstrated dramatic increase in stable housing and major public healthcare cost savings.',
        'Eval_Link': 'https://www.denverbasicincomeproject.org/'
    },
    # MICHIGAN
    {
        'Jurisdiction': 'Flint, MI (Rx Kids)', 'Lat': 43.0125, 'Lon': -83.6875, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 90, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'State Appropriation, Mott Foundation, & Local Hospitals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'Clinical hospital data securely integrated directly with a national intermediary to trigger prenatal disbursements instantly.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,500 prenatal + $500/mo', 'Timeline': 'Jan 2024 – Present',
        'Need_Math': 'Infant Mortality / Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'America’s first citywide Rx Kids prescription for poverty, providing cash to every pregnant mother in Flint.',
        'Deployment_Playbook': 'WHO: Hurley Medical Center. WHAT: Scale automated clinical data sharing and infant health metrics tracking.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Ann Arbor, MI (Gro(w)th)', 'Lat': 42.2808, 'Lon': -83.7430, 'Status': 'Active Pilot',
        'Need_Index': 60, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Ann Arbor ARPA Funds + UM Poverty Solutions', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'ARPA funds required highly structured identity and income verification for volatile gig-worker revenue streams.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$528', 'Timeline': 'Jan 2023 – Present',
        'Need_Math': 'Entrepreneurial Need (25) + Housing Cost (25) + Cliff Risk (10) = 60',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeting low-income entrepreneurs and gig workers to test cash stabilization effects on small business survival.',
        'Deployment_Playbook': 'WHO: City Administrator. WHAT: Provide micro-business revenue tracking integrations.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MARYLAND & VA
    {
        'Jurisdiction': 'Baltimore, MD (Young Families)', 'Lat': 39.2904, 'Lon': -76.6122, 'Status': 'Active Pilot',
        'Need_Index': 92, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Allocation ($4.8M)', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Municipal ARPA compliance necessitated automated identity verification and duplication checks for young parents.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (25) + Cliff Risk (27) = 92',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeting young parents facing deep poverty; ARPA allocations backed by city leadership.',
        'Deployment_Playbook': 'WHO: Mayor’s Office. WHAT: Provide capacity-building for longitudinal tracking as cohort expands.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Alexandria, VA (ARISE)', 'Lat': 38.8048, 'Lon': -77.0469, 'Status': 'Completed',
        'Need_Index': 72, 'Viability_Score': 85, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA Funds', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'City utilized structured application workflows to navigate local state laws regarding public cash assistance.',
        'Cohort_Size': 170, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – 2024',
        'Need_Math': 'Urban Poverty (28) + Housing Cost (25) + Cliff Risk (19) = 72',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-10) = 85',
        'Rationale': 'Targeted low-income working households heavily impacted by regional cost of living increases.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Evaluated by local agencies. Demonstrated sustained housing stability and improved emergency savings.',
        'Eval_Link': 'https://www.alexandriava.gov/'
    },
    # NEW YORK
    {
        'Jurisdiction': 'New York City, NY (Bridge Project)', 'Lat': 40.7128, 'Lon': -74.0060, 'Status': 'Active Pilot',
        'Need_Index': 89, 'Viability_Score': 91, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'The Monarch Foundation (Private Endowment)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'AidKit', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Private foundation utilized enterprise SaaS to rapidly scale and verify cohorts across multiple boroughs.',
        'Cohort_Size': 1200, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Sep 2021 – Present',
        'Need_Math': 'Maternal Poverty (39) + Housing Cost (30) + Cliff Risk (20) = 89',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'First multi-year pilot exclusively focusing on pregnant mothers and infants in high-poverty neighborhoods.',
        'Deployment_Playbook': 'WHO: Monarch Foundation. WHAT: Share multi-year infant health outcomes data with municipal health agencies.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Hudson, NY (Spark+Wave)', 'Lat': 42.2529, 'Lon': -73.79, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 90, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Spark+Wave Philanthropic Fund', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Philanthropic trust-based model circumventing traditional stringent poverty verifications.',
        'Cohort_Size': 25, 'Disbursement_Monthly': '$500', 'Timeline': '2020 – 2025',
        'Need_Math': 'Small City Poverty (31) + Housing Cost (25) + Cliff Risk (20) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-10) = 90',
        'Rationale': 'One of the earliest small-city universal basic income experiments in New York State.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Enabled recipients to pursue higher education, secure stable vehicle transportation, and improve overall household solvency.',
        'Eval_Link': 'https://www.sparkhudson.org/'
    },
    {
        'Jurisdiction': 'Ulster County, NY (Resilience)', 'Lat': 41.9270, 'Lon': -74.1996, 'Status': 'Active Pilot',
        'Need_Index': 65, 'Viability_Score': 88, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'County General Fund & Community Foundation', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action of Ulster', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local community action agency handled intake to maintain rural community trust, integrating with external card issuers.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – Present',
        'Need_Math': 'Rural Poverty (25) + Housing Cost (22) + Cliff Risk (18) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-12) = 88',
        'Rationale': 'First county-level basic income pilot in New York State, targeting cost-burdened rural families.',
        'Deployment_Playbook': 'WHO: Ulster County Executive. WHAT: Build regional data tracking for upstate NY poverty alleviation.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Rochester, NY (Guaranteed Basic Income Initiative)', 'Lat': 43.1566, 'Lon': -77.6088, 'Status': 'Active Pilot',
        'Need_Index': 85, 'Viability_Score': 85, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'City of Rochester Municipal Funds & BCFF', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'BCFF / Mayor\'s Office', 'Disbursement_Partner': 'Unknown',
        'Vendor_Rationale': 'Intake administered by the Black Community Focus Fund (BCFF) alongside the Mayor\'s office to build localized trust.',
        'Cohort_Size': 351, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Urban Poverty (35) + Housing Burden (28) + Cliff Risk (22) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-15) = 85',
        'Rationale': 'Targeted low-income city residents to study the direct alleviation of generational urban poverty.',
        'Deployment_Playbook': 'WHO: Mayor’s Office & BCFF. WHAT: Expand long-term financial coaching modules. WHEN: Ongoing.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # MINNESOTA
    {
        'Jurisdiction': 'Saint Paul, MN (Prosperity)', 'Lat': 44.9537, 'Lon': -93.0900, 'Status': 'Completed',
        'Need_Index': 75, 'Viability_Score': 91, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Mayoral Innovation Fund', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Saint Paul', 'Disbursement_Partner': 'MoCaFi',
        'Vendor_Rationale': 'Mayor’s office absorbed intake responsibilities to reduce overhead, outsourcing only the financial transaction layer.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': 'Oct 2020 – Oct 2023',
        'Need_Math': 'Low-Income Family Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-9) = 91',
        'Rationale': 'Championed by former Mayor Melvin Carter, providing guaranteed income to parents experiencing financial instability.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 90,
        'Eval_Summary': 'Over 70% of participants used funds to pay down debt or build emergency savings.',
        'Eval_Link': 'https://www.stpaul.gov/'
    },
    {
        'Jurisdiction': 'Minneapolis, MN (GBI)', 'Lat': 44.9778, 'Lon': -93.2650, 'Status': 'Completed',
        'Need_Index': 76, 'Viability_Score': 89, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'City of Minneapolis ARPA ($3M)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Community Action', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Leveraged existing community action partnerships for ARPA vetting, routing payments through standard fintech.',
        'Cohort_Size': 200, 'Disbursement_Monthly': '$500', 'Timeline': '2022 – 2024',
        'Need_Math': 'Urban Poverty (32) + Housing Cost (26) + Cliff Risk (18) = 76',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-11) = 89',
        'Rationale': 'Evaluated unconditional cash transfers across high-poverty Minneapolis zip codes.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Demonstrated steady improvements in housing retention, utility reliability, and reduction in psychological distress.',
        'Eval_Link': 'https://www.minneapolismn.gov/'
    },
    # MASSACHUSETTS
    {
        'Jurisdiction': 'Cambridge, MA (RISE)', 'Lat': 42.3736, 'Lon': -71.1097, 'Status': 'Completed',
        'Need_Index': 65, 'Viability_Score': 92, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund & Private Match', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'City routed municipal funds through a third-party trust platform to insulate participant data from public records.',
        'Cohort_Size': 130, 'Disbursement_Monthly': '$500', 'Timeline': 'Nov 2021 – Nov 2023',
        'Need_Math': 'Cost of Living (25) + Housing Cost (30) + Cliff Risk (10) = 65',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'Provided unconditional cash assistance to low-income single caregiver households with children.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 91,
        'Eval_Summary': 'Evaluated by CGIR. Key Findings: Single caregivers experienced a marked reduction in depressive symptoms.',
        'Eval_Link': 'https://www.cambridgema.gov/'
    },
    {
        'Jurisdiction': 'Chelsea, MA (Chelsea Eats)', 'Lat': 42.3918, 'Lon': -71.0328, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 92, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal ARPA & Philanthropic Match', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Harvard Kennedy School', 'Disbursement_Partner': 'Visa Prepaid',
        'Vendor_Rationale': 'Emergency pandemic distribution prioritized academic data collection and instantaneous card issuance.',
        'Cohort_Size': 2000, 'Disbursement_Monthly': '$400', 'Timeline': '2020 – 2021',
        'Need_Math': 'Pandemic Disruption (38) + Housing Burden (27) + Cliff Risk (20) = 85',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-8) = 92',
        'Rationale': 'One of the earliest emergency pandemic debit card direct cash assistance programs in the US.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Evaluated by Harvard Kennedy School. Cash cards substantially reduced food insecurity without disrupting local workforce behavior.',
        'Eval_Link': 'https://www.chelseama.gov/'
    },
    # SOUTHERN STATES
    {
        'Jurisdiction': 'Jackson, MS (Magnolia Mother’s)', 'Lat': 32.2988, 'Lon': -90.1848, 'Status': 'Completed',
        'Need_Index': 95, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Springboard to Opportunities & Philanthropic Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Springboard to Opportunities', 'Disbursement_Partner': 'Magnolia FCU',
        'Vendor_Rationale': 'Hyper-local CBO intake paired with a local credit union to foster long-term banking relationships for Black mothers.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Dec 2018 – Dec 2023',
        'Need_Math': 'Child Poverty (40) + Housing Cost (28) + Cliff Risk (27) = 95',
        'Viability_Math': 'Base (100) - Preemption (-15) - Waiver Gaps (-15) = 70',
        'Rationale': 'Longest-running US GBI initiative focused exclusively on extremely low-income Black mothers in subsidized housing.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 92,
        'Eval_Summary': 'Recipients reporting full-time employment doubled from 29% to 61%.',
        'Eval_Link': 'https://springboardto.org/wp-content/uploads/2024/09/MMT-Evaluation-Full-Report-2021-22-website-1.pdf'
    },
    {
        'Jurisdiction': 'Atlanta, GA (In Her Hands)', 'Lat': 33.7490, 'Lon': -84.3880, 'Status': 'Active Pilot',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'GRO Fund & GiveDirectly ($13M Private Capital)', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'End-to-end management by a single vendor optimized the deployment of private capital completely outside of state channels.',
        'Cohort_Size': 650, 'Disbursement_Monthly': '$850', 'Timeline': '2022 – Present',
        'Need_Math': 'Black Maternal Poverty (38) + Housing Burden (26) + Cliff Risk (24) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'Targeted Black women in urban, suburban, and rural Georgia; private funding avoids state preemption.',
        'Deployment_Playbook': 'WHO: GRO Fund & GiveDirectly. WHAT: Expand private coalition funding across the Southeast.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Birmingham, AL (Embrace Mothers)', 'Lat': 33.5186, 'Lon': -86.8104, 'Status': 'Completed',
        'Need_Index': 91, 'Viability_Score': 70, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income Philanthropic Grants', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Birmingham City Government', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Operated outside state infrastructure using MGI funds to avoid hostile southern state preemption laws.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$375', 'Timeline': '2022 – 2023',
        'Need_Math': 'Single Mother Poverty (40) + Housing (26) + Cliff Risk (25) = 91',
        'Viability_Math': 'Base (100) - State Opposition (-20) - Waiver Gaps (-10) = 70',
        'Rationale': 'Spearheaded by the Mayor’s office but funded privately to support single female heads of household.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 89,
        'Eval_Summary': 'Significant reduction in debt-to-income ratios; 60% of mothers used funds exclusively for childcare and food.',
        'Eval_Link': 'https://www.birminghamal.gov/'
    },
    {
        'Jurisdiction': 'New Orleans, LA (Financial Freedom)', 'Lat': 29.9511, 'Lon': -90.0715, 'Status': 'Completed',
        'Need_Index': 90, 'Viability_Score': 80, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Municipal Funds & Foundation Support', 'Demographic': 'Youth / Foster',
        'Intake_Partner': 'Mayor’s Office', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Managed direct intake, passing data to a specialized fintech for instant card funding.',
        'Cohort_Size': 125, 'Disbursement_Monthly': '$350', 'Timeline': '2021 – 2022',
        'Need_Math': 'Opportunity Youth Disconnection (38) + Housing (28) + Cliff Risk (24) = 90',
        'Viability_Math': 'Base (100) - Preemption (0) - Waiver Gaps (-20) = 80',
        'Rationale': 'Targeted "Opportunity Youth" (ages 16-24) to combat the highest youth disconnection rate in the country.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 88,
        'Eval_Summary': 'Youth participants showed dramatic increases in high school graduation rates and bank account ownership.',
        'Eval_Link': 'https://nola.gov/'
    },
    {
        'Jurisdiction': 'Columbia, SC (CLIP)', 'Lat': 34.0007, 'Lon': -81.0348, 'Status': 'Completed',
        'Need_Index': 85, 'Viability_Score': 72, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Mayors for a Guaranteed Income & Private Grants', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Mayors for GI', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Utilized national networks to bypass local political resistance to unconditional cash programs.',
        'Cohort_Size': 100, 'Disbursement_Monthly': '$500', 'Timeline': '2021 – 2022',
        'Need_Math': 'Fatherhood Absentee Risk (35) + Housing Burden (25) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Preemption Risk (-18) - Waiver Gaps (-10) = 72',
        'Rationale': 'Focused exclusively on low-income fathers to stabilize family dynamics and improve child involvement.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 87,
        'Eval_Summary': 'Fathers reported increased time spent with children and a massive reduction in utility shut-offs.',
        'Eval_Link': 'https://www.midlandsfathers.com/'
    },
    {
        'Jurisdiction': 'Gainesville, FL (Just Income GNV)', 'Lat': 29.6516, 'Lon': -82.3248, 'Status': 'Completed',
        'Need_Index': 88, 'Viability_Score': 75, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Community Spring Philanthropic Grants', 'Demographic': 'Formerly Incarcerated',
        'Intake_Partner': 'Community Spring', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Required a platform entirely divorced from law enforcement to build trust with justice-impacted individuals.',
        'Cohort_Size': 115, 'Disbursement_Monthly': '$600', 'Timeline': '2022 – 2023',
        'Need_Math': 'Recidivism Risk (40) + Housing Cost (25) + Cliff Risk (23) = 88',
        'Viability_Math': 'Base (100) - State Opposition (-15) - Waiver Gaps (-10) = 75',
        'Rationale': 'First GBI in the nation specifically targeting justice-impacted citizens to prevent recidivism.',
        'Deployment_Playbook': None, 'Effectiveness_Score': 93,
        'Eval_Summary': 'Zero participants returned to prison during the pilot. Significant gains in sustained employment.',
        'Eval_Link': 'https://www.justincomegnv.org/'
    },
    # PENNSYLVANIA
    {
        'Jurisdiction': 'Philadelphia, PA (MGI)', 'Lat': 39.9526, 'Lon': -75.1652, 'Status': 'Active Pilot',
        'Need_Index': 94, 'Viability_Score': 82, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Municipal ARPA & Local Foundation Mix', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'City of Philadelphia', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'In-house tracking was required to secure and manage strict TANF waivers through the state department.',
        'Cohort_Size': 300, 'Disbursement_Monthly': '$500', 'Timeline': 'Jun 2022 – Present',
        'Need_Math': 'Child Poverty (40) + Housing Cost (26) + Cliff Risk (28) = 94',
        'Viability_Math': 'Base (100) - Preemption (-8) - Waiver Gaps (-10) = 82',
        'Rationale': 'Direct response to deep urban poverty targeting expectant mothers and extended TANF recipients.',
        'Deployment_Playbook': 'WHO: City Council. WHAT: Scale administrative workflows for post-ARPA municipal budget integration.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Allegheny County, PA (BRIDGE)', 'Lat': 40.4406, 'Lon': -79.9959, 'Status': 'Active Pilot',
        'Need_Index': 76, 'Viability_Score': 82, 'Funding_Category': 'Public / Private Mix', 'Funding_Detail': 'Allegheny County DHS & Local Foundations', 'Demographic': 'Families / Parents',
        'Intake_Partner': 'Allegheny County DHS', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Intake was built in-house to integrate directly with the county’s proprietary predictive risk models.',
        'Cohort_Size': 150, 'Disbursement_Monthly': '$500', 'Timeline': '2023 – Present',
        'Need_Math': 'Maternal Vulnerability (32) + Housing Cost (22) + Cliff Risk (22) = 76',
        'Viability_Math': 'Base (100) - Preemption (-5) - Waiver Gaps (-13) = 82',
        'Rationale': 'Targeted maternal and early childhood support supported by county human services and foundations.',
        'Deployment_Playbook': 'WHO: County DHS. WHAT: Integrate predictive analytics to track long-term family stability.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # BANNED / BLOCKED PILOTS
    {
        'Jurisdiction': 'Harris County, TX (Uplift Harris)', 'Lat': 29.7604, 'Lon': -95.3698, 'Status': 'Banned / Blocked',
        'Need_Index': 85, 'Viability_Score': 15, 'Funding_Category': 'Public ARPA', 'Funding_Detail': 'Federal ARPA Allocation (Blocked by State AG)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'GiveDirectly', 'Disbursement_Partner': 'GiveDirectly',
        'Vendor_Rationale': 'County outsourced end-to-end ARPA management before state-level litigation halted operations.',
        'Cohort_Size': 1928, 'Disbursement_Monthly': '$500', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (38) + Housing Cost (22) + Cliff Risk (25) = 85',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-85) = 15',
        'Rationale': 'Halted by Texas Supreme Court under state constitutional gift clause challenges.',
        'Deployment_Playbook': 'WHO: Philanthropic Partners. WHAT: Wait for litigation to resolve.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Austin, TX (Austin GI)', 'Lat': 30.2672, 'Lon': -97.7431, 'Status': 'Banned / Blocked',
        'Need_Index': 75, 'Viability_Score': 12, 'Funding_Category': 'Public Municipal', 'Funding_Detail': 'Municipal General Fund (Blocked by Lawsuit)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'UpTogether', 'Disbursement_Partner': 'UpTogether',
        'Vendor_Rationale': 'Municipal funds utilized a social platform before facing catastrophic state-level preemption lawsuits.',
        'Cohort_Size': 135, 'Disbursement_Monthly': '$1,000', 'Timeline': 'Halted 2024',
        'Need_Math': 'Poverty Density (30) + Housing Cost (25) + Cliff Risk (20) = 75',
        'Viability_Math': 'Base (100) - Supreme Court Injunction (-88) = 12',
        'Rationale': 'Halted by Texas Attorney General under constitutional challenges against public cash transfers.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Polk County, IA (UpLift)', 'Lat': 41.5868, 'Lon': -93.6250, 'Status': 'Banned / Blocked',
        'Need_Index': 45, 'Viability_Score': 0, 'Funding_Category': 'Private Philanthropy', 'Funding_Detail': 'Private Philanthropy (Terminated by State Statute HF2319)', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Mid-Iowa Health Foundation', 'Disbursement_Partner': 'Usio',
        'Vendor_Rationale': 'Local health foundation managed intake prior to the statewide legislative ban on guaranteed income.',
        'Cohort_Size': 110, 'Disbursement_Monthly': '$500', 'Timeline': 'Terminated 2024',
        'Need_Math': 'Poverty Density (15) + Housing Cost (15) + Cliff Risk (15) = 45',
        'Viability_Math': 'Base (100) - Statutory Preemption HF2319 (-100) = 0',
        'Rationale': 'Forced to terminate after Iowa passed House File 2319, explicitly banning local guaranteed income programs.',
        'Deployment_Playbook': None, 'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    # TARGET OPPORTUNITIES
    {
        'Jurisdiction': 'Durham, NC', 'Lat': 35.9940, 'Lon': -78.8986, 'Status': 'Target Opportunity',
        'Need_Index': 78, 'Viability_Score': 65, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Proposed Municipal RFP & MGI Advocacy Pipeline', 'Demographic': 'General Low-Income',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Strong advocacy support from mayoral leadership creates a high-conversion deployment window.',
        'Cohort_Size': 100, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Child Poverty (30) + Housing Cost (28) + Cliff Risk (20) = 78',
        'Viability_Math': 'Base (100) - Preemption Risk (-20) - Waiver Gaps (-15) = 65',
        'Rationale': 'Mayoral leadership under the MGI network actively exploring cash pilot frameworks to bridge urban wealth gaps.',
        'Deployment_Playbook': 'WHO: Office of Econ Dev. WHAT: Support program integrity with automated verification frameworks to assure state legislators. WHEN: Pre-session.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    },
    {
        'Jurisdiction': 'Richmond, VA', 'Lat': 37.5407, 'Lon': -77.4360, 'Status': 'Target Opportunity',
        'Need_Index': 80, 'Viability_Score': 72, 'Funding_Category': 'Pending / Seeking Funds', 'Funding_Detail': 'Local Nonprofit Coalition & Health Grant Proposals', 'Demographic': 'Maternal Health',
        'Intake_Partner': 'Pending RFP', 'Disbursement_Partner': 'Pending RFP',
        'Vendor_Rationale': 'Awaiting vendor procurement. Prime opportunity for robust health-data integration software.',
        'Cohort_Size': 150, 'Disbursement_Monthly': 'TBD', 'Timeline': 'Proposed 2026/2027',
        'Need_Math': 'Maternal Vulnerability (35) + Housing Cost (25) + Cliff Risk (20) = 80',
        'Viability_Math': 'Base (100) - Preemption (-10) - Waiver Gaps (-18) = 72',
        'Rationale': 'Local health coalitions building momentum for a targeted maternal health basic income demonstration.',
        'Deployment_Playbook': 'WHO: Dept of Social Services. WHAT: Offer scalable, multi-agency compliance routing to simplify launch. WHEN: Immediate.',
        'Effectiveness_Score': None, 'Eval_Summary': None, 'Eval_Link': None
    }
]

df = pd.DataFrame(full_data)

# Calculate Opportunity Score dynamically
df['Opportunity_Score'] = ((df['Viability_Score'] * 0.6) + (df['Need_Index'] * 0.4)).round(1)
df.to_csv(CSV_FILENAME, index=False)

df = pd.read_csv(CSV_FILENAME)

DEFAULT_METRIC = 'Opportunity_Score'
ALL_STATUSES = df['Status'].unique().tolist()
ALL_DEMOS = df['Demographic'].unique().tolist()
ALL_FUNDING = df['Funding_Category'].unique().tolist()
TOTAL_PROGRAMS = len(df)

TABLE_COLUMNS = [
    'Jurisdiction',
    'Status',
    'Intake_Partner',
    'Disbursement_Partner',
    'Funding_Category',
    'Demographic',
    'Cohort_Size',
    'Disbursement_Monthly',
    'Opportunity_Score',
]

df_table = df[TABLE_COLUMNS].copy()

METRIC_LEGEND_LABELS = {
    'Need_Index': 'Structural Need Index (0-100)',
    'Viability_Score': 'Launch Viability Score (0-100)',
    'Opportunity_Score': 'Opportunity Score (0-100)',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

METRIC_HOVER_LABELS = {
    'Need_Index': 'Structural Need Index',
    'Viability_Score': 'Launch Viability Score',
    'Opportunity_Score': 'Opportunity Score',
    'Cohort_Size': 'Program Scale (Cohort Size)',
}

EXCLUDED_PARTNERS = {'Unknown', 'Pending RFP'}


def _is_populated(value):
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ''


def _is_safe_http_url(url):
    if not _is_populated(url):
        return False
    try:
        parsed = urlparse(str(url).strip())
        return parsed.scheme in ('http', 'https') and bool(parsed.netloc)
    except ValueError:
        return False


def _format_score(value):
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


def filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    statuses = list(selected_statuses) if selected_statuses else []
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

    return df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(funding))
    ].copy()


def build_table_records(filtered_df):
    records = filtered_df[TABLE_COLUMNS].to_dict('records')
    for rec in records:
        rec['id'] = rec['Jurisdiction']
    return records


def build_empty_figure(title, message="No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'."):
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=13, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
    )
    return fig


def build_partner_bar_chart(filtered_df, column, title, partner_label, color_sequence=None):
    valid_df = filtered_df[
        filtered_df[column].notna() &
        (~filtered_df[column].astype(str).str.strip().isin(EXCLUDED_PARTNERS | {''}))
    ]
    if valid_df.empty:
        return build_empty_figure(
            title,
            f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name='Program Count')
    partner_counts = partner_counts.sort_values(by=['Program Count', column], ascending=[True, False])

    fig = px.bar(
        partner_counts,
        x='Program Count',
        y=column,
        orientation='h',
        title=title,
        labels={column: partner_label, 'Program Count': 'Number of Verified Pilots'},
        color=column,
        color_discrete_sequence=color_sequence or px.colors.qualitative.Plotly,
    )
    fig.update_layout(
        showlegend=False,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        paper_bgcolor='rgba(0,0,0,0)',
        plot_bgcolor='rgba(0,0,0,0)',
    )
    return fig


def build_kpi_cards(filtered_df):
    program_count = len(filtered_df)
    total_cohort = int(filtered_df['Cohort_Size'].fillna(0).sum()) if program_count else 0

    if program_count > 0:
        avg_opp_display = f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
    else:
        avg_opp_display = "N/A"

    evaluated = filtered_df['Effectiveness_Score'].dropna()
    eval_count = len(evaluated)
    if eval_count > 0:
        avg_eff_display = f"{evaluated.mean():.1f} / 100"
        eval_subtitle = f"across {eval_count} evaluated {'pilot' if eval_count == 1 else 'pilots'}"
    else:
        avg_eff_display = "N/A"
        eval_subtitle = "0 evaluated pilots in view"

    cards = [
        ("Matching Programs", f"{program_count}", f"of {TOTAL_PROGRAMS} total pilots", "bi-grid-1x2-fill", "primary"),
        ("Total Cohort Size", f"{total_cohort:,}", "verified participants", "bi-people-fill", "success"),
        ("Avg Opportunity Score", avg_opp_display, "weighted viability & need", "bi-graph-up-arrow", "info"),
        ("Avg Effectiveness Score", avg_eff_display, eval_subtitle, "bi-award-fill", "warning"),
    ]

    return [
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.Div([
                        html.Span(title, className="text-muted small fw-semibold text-uppercase"),
                        html.I(className=f"bi {icon} text-{accent} fs-5"),
                    ], className="d-flex justify-content-between align-items-center mb-1"),
                    html.H4(value, className=f"fw-bold text-{accent} mb-0"),
                    html.Div(subtitle, className="text-muted small"),
                ], className="py-2 px-3")
            ], className="shadow-sm border-0 rounded h-100")
        ], xs=6, lg=3, className="mb-2 mb-lg-0")
        for title, value, subtitle, icon, accent in cards
    ]


def build_active_filter_badge(selected_statuses, selected_demos, selected_funding, donut_funding, matching_count):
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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
    )


def build_offcanvas_content(loc_data):
    status = loc_data.get('Status', 'Unknown')
    status_color = (
        "warning" if status == "Target Opportunity"
        else "success" if "Active Pilot" in str(status)
        else "secondary" if "Completed" in str(status)
        else "danger"
    )

    cohort_val = loc_data.get('Cohort_Size', 0)
    cohort_display = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disbursement_monthly = loc_data.get('Disbursement_Monthly', 'N/A') if _is_populated(loc_data.get('Disbursement_Monthly')) else 'N/A'
    timeline = loc_data.get('Timeline', 'N/A') if _is_populated(loc_data.get('Timeline')) else 'N/A'

    content_elements = [
        html.H4(loc_data['Jurisdiction'], className="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data.get('Demographic', 'N/A'), color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), timeline], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), cohort_display], className="mb-1"),
            html.P([html.I(className="bi bi-cash-coin me-2 text-success"), html.B("Monthly Disbursement: "), str(disbursement_monthly)], className="mb-0"),
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], className="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data.get('Intake_Partner', 'N/A')], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data.get('Disbursement_Partner', 'N/A')], className="small text-success mb-2"),
            html.P(loc_data.get('Vendor_Rationale', 'N/A'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            html.H6([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], className="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3")
    )

    # Conditional Deployment Playbook (18 populated records)
    deployment_playbook = loc_data.get('Deployment_Playbook')
    if _is_populated(deployment_playbook):
        content_elements.append(
            html.Div([
                html.H6([html.I(className="bi bi-compass me-2 text-warning"), "Deployment Playbook"], className="fw-bold text-dark mb-2"),
                html.P(str(deployment_playbook).strip(), className="small text-dark mb-0 bg-white p-2 rounded border border-warning-subtle"),
            ], className="bg-light p-3 rounded border mb-3")
        )

    # Conditional Evaluation Section (20 populated records)
    eff_score = loc_data.get('Effectiveness_Score')
    eval_summary = loc_data.get('Eval_Summary')
    eval_link = loc_data.get('Eval_Link')
    has_eff_score = _is_populated(eff_score)
    has_eval_summary = _is_populated(eval_summary)
    has_safe_link = _is_safe_http_url(eval_link)

    if has_eff_score or has_eval_summary or has_safe_link:
        eval_children = [
            html.H6([html.I(className="bi bi-award me-2 text-success"), "Impact & Evaluation Outcomes"], className="fw-bold text-dark mb-2"),
        ]
        if has_eff_score:
            eval_children.append(
                html.Div([
                    dbc.Badge(
                        f"Effectiveness Score: {_format_score(eff_score)}/100",
                        color="success",
                        className="mb-2 px-2 py-1",
                    )
                ])
            )
        if has_eval_summary:
            eval_children.append(
                html.P(str(eval_summary).strip(), className="small text-muted mb-2 bg-white p-2 rounded border")
            )
        if has_safe_link:
            eval_children.append(
                html.A(
                    [html.I(className="bi bi-box-arrow-up-right me-1"), "View Official Evaluation Report"],
                    href=str(eval_link).strip(),
                    target="_blank",
                    rel="noopener noreferrer",
                    className="btn btn-sm btn-outline-primary",
                )
            )
        content_elements.append(html.Div(eval_children, className="bg-light p-3 rounded border mb-3"))

    content_elements.extend([
        html.H6("Methodology & Framework Rationale", className="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0"),
        ], className="bg-white p-3 rounded border mb-3"),

        html.H6("Policy Evaluation Rationale", className="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3"),
    ])

    need_math = loc_data.get('Need_Math')
    viability_math = loc_data.get('Viability_Math')
    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"

    score_breakdown_children = [
        html.H6([html.I(className="bi bi-calculator me-2"), "Score Calculations & Formulas"], className="fw-bold text-primary mb-2"),
        html.P([html.B(f"Structural Need ({loc_data.get('Need_Index', 0)}/100): "), html.Span(str(need_math) if _is_populated(need_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Launch Viability ({loc_data.get('Viability_Score', 0)}/100): "), html.Span(str(viability_math) if _is_populated(viability_math) else "N/A")], className="small text-dark mb-2 bg-white p-2 rounded border"),
        html.P([html.B(f"Opportunity Score ({loc_data.get('Opportunity_Score', 0)}/100): "), html.I(dynamic_opp_math)], className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
    ]
    content_elements.append(html.Div(score_breakdown_children, className="bg-light p-3 rounded border mb-3"))

    return html.Div(content_elements)

# ---------------------------------------------------------
# 2. Multi-Dashboard UI Layout
# ---------------------------------------------------------
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.FLATLY, dbc.icons.BOOTSTRAP])
app.title = "GBI Strategic Evaluation Engine"
server = app.server

app.layout = dbc.Container([
    dcc.Store(id='donut-funding-store', data=None),

    # GLOBAL HEADER
    dbc.Row([
        dbc.Col([
            semantic_heading(
                [html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"],
                level=1,
                visual_level=2,
                class_name="mt-4 fw-bold text-dark",
            ),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-4"),
        ])
    ]),

    # PERSISTENT ACCESSIBLE LIVE REGIONS
    live_region("dashboard-status-live", politeness="polite"),
    live_region("dashboard-alert-live", politeness="assertive"),
    live_region("vendor-status-live", politeness="polite"),
    live_region("vendor-alert-live", politeness="assertive"),
            html.H2([html.I(className="bi bi-bank me-2 text-primary"), "GBI: Strategic Partnership & Evaluation Engine"], className="mt-4 fw-bold text-dark"),
            html.P("National directory tracking verified municipal partnerships, software market share, and compliance frameworks.", className="lead text-muted mb-3"),
        ])
    ]),

    # GLOBAL DYNAMIC KPI SUMMARY STRIP
    dbc.Row(id='kpi-summary-strip', children=build_kpi_cards(df), className="mb-3"),

    # DASHBOARD TABS
    dbc.Tabs([

        # ---------------------------------------------------------
        # TAB 1: GEOGRAPHIC & STRATEGIC MATRIX
        # ---------------------------------------------------------
        dbc.Tab(label="Strategic Forecast Matrix", tab_id="tab-1", children=[
            dbc.Row([
                # Left Control Panel
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-funnel me-2"), "Evaluation Filters"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.Div([
                                dbc.Badge(
                                    f"All {TOTAL_PROGRAMS} / {TOTAL_PROGRAMS} programs · No active filters",
                                    id='active-filter-badge',
                                    color="secondary",
                                    className="w-100 py-2 text-wrap fw-normal",
                                )
                            ], className="mb-3"),

                            html.Label("1. Forecast Overlay:", className="fw-bold mb-2 text-dark"),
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

                            html.Label("2. Project Status:", className="fw-bold mb-2 text-dark"),
                            dcc.Checklist(
                                id='status-filter',
                                options=[{'label': f" {s}", 'value': s} for s in ALL_STATUSES],
                                value=ALL_STATUSES,
                                labelStyle={'display': 'block', 'marginBottom': '5px', 'color': '#2c3e50'},
                                inputStyle={'marginRight': '8px'}, className="mb-3"
                            ),

                            html.Label("3. Target Demographic:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='demo-filter',
                                options=[{'label': d, 'value': d} for d in ALL_DEMOS],
                                value=ALL_DEMOS,
                                multi=True, className="mb-3"
                            ),

                            html.Label("4. Funding Mechanism:", className="fw-bold mb-2 text-dark"),
                            dcc.Dropdown(
                                id='funding-filter',
                                options=[{'label': f, 'value': f} for f in ALL_FUNDING],
                                value=ALL_FUNDING,
                                multi=True, className="mb-2"
                            ),
                            dbc.Button("Reset Chart Filter", id='reset-chart-btn', color="outline-primary", size="sm", className="w-100 mb-2"),
                        ], className="bg-light")
                    ], className="shadow-sm border-0 rounded h-100 mt-4"),
                ], md=3),

                # Right Multi-Chart Layout
                dbc.Col([
                    # Map
                    dbc.Card([
                        dbc.CardBody([dcc.Graph(id='gbi-map', style={'height': '48vh'})], className="p-0")
                    ], className="shadow-sm border-0 rounded overflow-hidden mt-4 mb-4"),

                    # Comparative Analytics
                    dbc.Row([
                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='funding-donut', style={'height': '32vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=4),

                        dbc.Col([
                            dbc.Card([
                                dbc.CardBody([dcc.Graph(id='risk-matrix', style={'height': '36vh'})], className="p-1")
                            ], className="shadow-sm border-0 rounded")
                        ], md=8),
                    ])
                ], md=9)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 2: VENDOR MARKET SHARE
        # ---------------------------------------------------------
        dbc.Tab(label="Software & Platform Landscape", tab_id="tab-market", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-cpu me-2"), "Verified Intake Market Share"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-dark text-white",
                        ),
                        dbc.CardBody([
                            html.P("Analyzing verified technology platforms managing municipal guaranteed income pilot intake.", className="text-muted small mb-2"),
                            dcc.Graph(id='vendor-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4"),
                    dbc.Card([
                        dbc.CardHeader([html.I(className="bi bi-credit-card-2-front me-2"), "Verified Disbursement Partner Share"], className="fw-bold bg-dark text-white"),
                        dbc.CardBody([
                            html.P("Comparing verified fintech and disbursement partners executing direct cash transfers.", className="text-muted small mb-2"),
                            dcc.Graph(id='disbursement-bar-chart', style={'height': '44vh'})
                        ])
                    ], className="shadow-sm border-0 rounded mb-4"),
                ], md=8),
                dbc.Col([
                    dbc.Card([
                        dbc.CardHeader(
                            semantic_heading(
                                [html.I(className="bi bi-journal-text me-2"), "Procurement Strategy: Why Methodologies Are Chosen"],
                                level=2,
                                visual_level=6,
                                class_name="mb-0 fw-bold",
                            ),
                            className="bg-secondary text-white",
                        ),
                        dbc.CardBody([
                            semantic_heading("Public Treasury Funds (ARPA)", level=3, visual_level=6, class_name="fw-bold text-primary"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Enterprise Compliance SaaS provides ironclad audit trails, automated tax-document generation, and robust fraud prevention, shielding the municipality from federal clawbacks."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Heavy, restrictive application portals can alienate vulnerable or undocumented populations, and setup times are typically much longer and costlier."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            semantic_heading("Private Philanthropic Capital", level=3, visual_level=6, class_name="fw-bold text-success"),

                            html.H6("Private Philanthropic Capital", className="fw-bold text-success"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Trust-based social capital platforms and direct-transfer nonprofits thrive by prioritizing rapid payout, low-friction applications, and applicant privacy."], className="small"),
                                html.Li([html.B("The tradeoff: "), "These platforms often lack the rigorous deduplication and compliance tracking required by statutory public funding."], className="small text-danger")
                            ], className="text-muted mb-2"),
                            html.Hr(),
                            
                            semantic_heading("The Fintech Disbursement Layer", level=3, visual_level=6, class_name="fw-bold text-info"),

                            html.H6("The Fintech Disbursement Layer", className="fw-bold text-info"),
                            html.Ul([
                                html.Li([html.B("Why it wins: "), "Regardless of intake software, specialized commercial fintechs can instantly issue physical/virtual cards and provide immediate liquidity."], className="small"),
                                html.Li([html.B("The tradeoff: "), "Card fees, ATM withdrawal limits, and a lack of long-term wealth-building infrastructure remain persistent challenges."], className="small text-danger")
                            ], className="text-muted mb-0")
                        ])
                    ], className="shadow-sm border-0 rounded mt-4 mb-4")
                ], md=4)
            ])
        ]),

        # ---------------------------------------------------------
        # TAB 3: EXHAUSTIVE DIRECTORY (Data Table)
        # ---------------------------------------------------------
        dbc.Tab(label="National GBI/UBI Directory", tab_id="tab-2", children=[
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            semantic_heading("National GBI/UBI Directory", level=2, class_name="visually-hidden"),
                            semantic_heading("Complete Verified National Pilot Database", level=3, visual_level=5, class_name="fw-bold"),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators.", className="text-muted small"),
                            html.H5(html.B("Complete Verified National Pilot Database")),
                            html.P("Search, sort, and export comprehensive program parameters, timelines, and administrators. Click any row to inspect full program intelligence.", className="text-muted small"),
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
        ]),
    ], id="tabs", active_tab="tab-1", className="mt-2"),

    # Offcanvas Side Panel
    dbc.Offcanvas(
        id="offcanvas-details",
        title="Program Intelligence Details",
        is_open=False, placement="end", style={"width": "480px"},
        children=[html.Div(id="offcanvas-content")],
    ),

], fluid=True, style={'backgroundColor': '#f8f9fa', 'minHeight': '100vh'})

# ---------------------------------------------------------
# 4. Callbacks & Interactivity
# ---------------------------------------------------------

@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('vendor-status-live', 'children'),
     Output('vendor-alert-live', 'children')],
    [Input('tabs', 'active_tab'), Input('status-filter', 'value'), Input('demo-filter', 'value'), Input('funding-filter', 'value')]
)
def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    if active_tab == 'tab-market':
        statuses = selected_statuses or []
        demos = selected_demos or []
        funding = selected_funding or []
        filtered_df = df[
            (df['Status'].isin(statuses)) &
            (df['Demographic'].isin(demos)) &
            (df['Funding_Category'].isin(funding)) &
            (df['Intake_Partner'] != 'Unknown') &
            (df['Intake_Partner'] != 'Pending RFP')
        ]
        
        vendor_counts = filtered_df.groupby('Intake_Partner').size().reset_index(name='Program Count')
        vendor_counts = vendor_counts.sort_values(by='Program Count', ascending=True)
        
        if vendor_counts.empty:
            fig = px.bar(title='Verified Market Share: Guaranteed Income Intake Providers')
            fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
            return fig, "", "No verified intake providers match the selected filters."

        fig = px.bar(
            vendor_counts, x='Program Count', y='Intake_Partner', orientation='h',
            title='Verified Market Share: Guaranteed Income Intake Providers',
            labels={'Intake_Partner': 'Intake Partner', 'Program Count': 'Number of Verified Pilots'},
            color='Intake_Partner', color_discrete_sequence=px.colors.qualitative.Plotly
        )
        fig.update_layout(showlegend=False, margin={"r": 20, "t": 50, "l": 20, "b": 20}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)')
        status_msg = (
            f"Vendor market share chart updated: {len(filtered_df)} verified pilots "
            f"across {len(vendor_counts)} intake providers."
        )
        return fig, status_msg, ""
    return dash.no_update, dash.no_update, dash.no_update
    [Output('metric-toggle', 'value'),
     Output('status-filter', 'value'),
     Output('demo-filter', 'value'),
     Output('funding-filter', 'value'),
     Output('funding-donut', 'clickData')],
    [Input('reset-chart-btn', 'n_clicks')],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    if not reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output('donut-funding-store', 'data'),
    [Input('funding-donut', 'clickData'),
     Input('funding-filter', 'value'),
     Input('reset-chart-btn', 'n_clicks')],
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]['prop_id'].split('.')[0] if ctx.triggered else None

    if triggered_prop == 'funding-donut' and isinstance(donut_click, dict):
        points = donut_click.get('points') or []
        if points and isinstance(points[0], dict) and points[0].get('label'):
            return points[0]['label']
    return None


@app.callback(
    [Output('kpi-summary-strip', 'children'),
     Output('active-filter-badge', 'children'),
     Output('active-filter-badge', 'color')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    kpi_children = build_kpi_cards(filtered_df)
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return kpi_children, badge_text, badge_color


@app.callback(
    [Output('vendor-bar-chart', 'figure'),
     Output('disbursement-bar-chart', 'figure')],
    [Input('tabs', 'active_tab'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def render_vendor_charts(active_tab, selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column='Intake_Partner',
        title='Verified Market Share: Guaranteed Income Intake Providers',
        partner_label='Intake Partner',
        color_sequence=px.colors.qualitative.Plotly,
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column='Disbursement_Partner',
        title='Verified Market Share: Fintech & Disbursement Partners',
        partner_label='Disbursement Partner',
        color_sequence=px.colors.qualitative.Set2,
    )
    return fig_intake, fig_disbursement


@app.callback(
    [Output('datatable-interactivity', 'data'),
     Output('datatable-interactivity', 'page_current')],
    [Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)
    return build_table_records(filtered_df), 0


@app.callback(
    [Output('gbi-map', 'figure'),
     Output('funding-donut', 'figure'),
     Output('risk-matrix', 'figure'),
     Output('dashboard-status-live', 'children'),
     Output('dashboard-alert-live', 'children')],
    [Input('metric-toggle', 'value'), 
     Input('status-filter', 'value'), 
     Input('demo-filter', 'value'), 
     Input('funding-filter', 'value'), 
     Input('funding-donut', 'clickData'),
     Input('reset-chart-btn', 'n_clicks')]
     Output('risk-matrix', 'figure')],
    [Input('metric-toggle', 'value'),
     Input('status-filter', 'value'),
     Input('demo-filter', 'value'),
     Input('funding-filter', 'value'),
     Input('donut-funding-store', 'data')]
)
def update_dashboards(selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding):
    selected_metric = selected_metric or DEFAULT_METRIC
    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding, donut_funding)

    statuses = selected_statuses or []
    demos = selected_demos or []
    active_funding = selected_funding or []
    if triggered_prop == 'funding-donut' and donut_click:
        clicked_category = donut_click['points'][0]['label']
        active_funding = [clicked_category]
    elif triggered_prop in ['funding-filter', 'reset-chart-btn', 'status-filter', 'demo-filter', 'metric-toggle']:
        active_funding = selected_funding or []

    filtered_df = df[
        (df['Status'].isin(statuses)) &
        (df['Demographic'].isin(demos)) &
        (df['Funding_Category'].isin(active_funding))
    ].copy()
    if filtered_df.empty:
        fig_map = build_empty_figure("Geographic Program Distribution")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    current_label = METRIC_LEGEND_LABELS.get(selected_metric, 'Value')
    hover_metric_label = METRIC_HOVER_LABELS.get(selected_metric, current_label)

    if selected_metric == 'Cohort_Size':
        filtered_df['Visual_Size'] = np.sqrt(filtered_df['Cohort_Size'].replace(0, 10)) + 4
        size_col = 'Visual_Size'
        color_col = 'Cohort_Size'
        color_scale = "Viridis"
        max_map_size = 35
        map_custom_data = ['Status', 'Cohort_Size']
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = "Reds" if selected_metric == 'Need_Index' else "Viridis" if selected_metric == 'Viability_Score' else "Plasma"
        max_map_size = 20
        map_custom_data = ['Status', 'Cohort_Size', selected_metric]
        map_hovertemplate = (
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            f"{hover_metric_label}: " + "%{customdata[2]}<extra></extra>"
        )

    # 1. Map
    fig_map = px.scatter_map(
        filtered_df, lat='Lat', lon='Lon', color=color_col, size=size_col,
        hover_name='Jurisdiction', custom_data=map_custom_data,
        color_continuous_scale=color_scale, size_max=max_map_size,
        zoom=3.5, center={"lat": 39.5, "lon": -96.0}, map_style="carto-positron",
        labels={color_col: current_label}
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=map_hovertemplate,
    )
    fig_map.update_layout(
        margin={"r": 0, "t": 0, "l": 0, "b": 0}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)'
    )

    # 2. Donut Chart
    fig_donut = px.pie(
        filtered_df, names='Funding_Category', hole=0.6,
        title="Funding Distribution (Click slice to filter)", color_discrete_sequence=px.colors.qualitative.Pastel
    )
    fig_donut.update_traces(
        hovertemplate="<b>Funding Source:</b> %{label}<br><b>Programs:</b> %{value}<br><b>Share:</b> %{percent}<extra></extra>",
        textinfo='none'
    )
    fig_donut.update_layout(
        margin={"r": 10, "t": 40, "l": 10, "b": 100},
        paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.1, xanchor="center", x=0.5)
    )

    # 3. Risk Matrix
    status_color_map = {
        'Active Pilot': '#005A9C',
        'Target Opportunity': '#B84000',
        'Completed': '#007256',
        'Banned / Blocked': '#6A3D9A',
    }
    status_symbol_map = {
        'Active Pilot': 'circle',
        'Target Opportunity': 'diamond',
        'Completed': 'square',
        'Banned / Blocked': 'triangle-up',
    }
    filtered_df.loc[:, 'Bubble_Size'] = filtered_df['Cohort_Size'].replace(0, 100)
    fig_matrix = px.scatter(
        filtered_df, x='Need_Index', y='Viability_Score', color='Status', symbol='Status', size='Bubble_Size', hover_name='Jurisdiction',
        custom_data=['Jurisdiction', 'Cohort_Size'], title="Strategic Evaluation: Need vs. Pilot Viability",
        labels={'Need_Index': 'Structural Need (0-100)', 'Viability_Score': 'Launch Viability (0-100)'},
        color_discrete_map=status_color_map,
        symbol_map=status_symbol_map,
        color_discrete_sequence=['#005A9C', '#B84000', '#007256', '#6A3D9A']
    )
    fig_matrix.update_traces(
        marker=dict(line=dict(width=1.5, color='#222222'), opacity=0.9),
        hovertemplate="<b>%{customdata[0]}</b><br>Structural Need: %{x}<br>Launch Viability: %{y}<br>Cohort Size: %{customdata[1]:,}<extra></extra>"
    )
    fig_matrix.update_layout(
        margin={"r": 20, "t": 40, "l": 20, "b": 80}, paper_bgcolor='rgba(0,0,0,0)', plot_bgcolor='rgba(0,0,0,0)',
        legend=dict(orientation="h", yanchor="top", y=-0.28, xanchor="center", x=0.5)
    )

    if filtered_df.empty:
        status_msg = ""
        alert_msg = "No programs match the current filter selection. Strategic evaluation charts are empty."
    else:
        status_msg = (
            f"Dashboard updated ({current_label}): showing {len(filtered_df)} programs "
            f"across {filtered_df['Funding_Category'].nunique()} funding categories."
        )
        alert_msg = ""

    return fig_map, fig_donut, fig_matrix, status_msg, alert_msg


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
):
    if isinstance(active_cell, bool):
        is_open = active_cell
        active_cell = None

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]['prop_id'].split('.')[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df['Jurisdiction'] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    status_color = "warning" if loc_data['Status'] == "Target Opportunity" else "success" if "Active Pilot" in loc_data['Status'] else "secondary" if "Completed" in loc_data['Status'] else "danger"

    content_elements = [
        semantic_heading(loc_data['Jurisdiction'], level=2, visual_level=4, class_name="text-primary fw-bold"),
        dbc.Badge(loc_data['Status'], color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data['Demographic'], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr()
    ]

    content_elements.append(
        html.Div([
            html.P([html.I(className="bi bi-calendar-event me-2 text-primary"), html.B("Active Timeline: "), loc_data['Timeline']], className="mb-1"),
            html.P([html.I(className="bi bi-people-fill me-2 text-primary"), html.B("Cohort Size: "), loc_data['Cohort_Size']], className="mb-0")
        ], className="small text-muted mb-3 bg-light p-2 rounded border")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-server me-2"), "Administration & Tech Stack"], level=3, visual_level=6, class_name="fw-bold text-dark mb-2"),
            html.P([html.B("Intake Partner: "), loc_data['Intake_Partner']], className="small text-primary mb-1"),
            html.P([html.B("Disbursement Partner: "), loc_data['Disbursement_Partner']], className="small text-success mb-2"),
            html.P(loc_data['Vendor_Rationale'], className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.append(
        html.Div([
            semantic_heading([html.I(className="bi bi-wallet2 me-2"), "Funding Source & Mechanism"], level=3, visual_level=6, class_name="fw-bold text-dark mb-1"),
            html.P(f"Category: {loc_data.get('Funding_Category', 'N/A')}", className="small fw-bold text-primary mb-1"),
            html.P(loc_data.get('Funding_Detail', 'Detailed funding data verified.'), className="small text-muted mb-0 bg-white p-2 rounded border")
        ], className="bg-light p-3 rounded border mb-3")
    )

    content_elements.extend([
        semantic_heading("Methodology & Framework Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-4"),
        html.Div([
            html.P([html.B("Structural Need Index: "), "Measures baseline socioeconomic vulnerability (child poverty density, housing cost burden, benefits cliff exposure). Decided upon to ensure capital targets communities facing maximum systemic pressure."], className="small text-muted mb-2"),
            html.P([html.B("Launch Viability Score: "), "Evaluates legal and regulatory risk, including state preemption vulnerability and statutory benefit waiver protections. Decided upon to filter out high-risk jurisdictions facing immediate injunctions."], className="small text-muted mb-2"),
            html.P([html.B("Opportunity Score Logic: "), "Balances structural urgency with execution safety (60% Viability + 40% Need weighting) to identify prime strategic deployment windows."], className="small text-muted mb-0")
        ], className="bg-white p-3 rounded border mb-3"),

        semantic_heading("Policy Evaluation Rationale", level=3, visual_level=6, class_name="fw-bold text-dark mt-3"),
        html.P(loc_data.get('Rationale', 'Part of the rapidly expanding national network of guaranteed income pilots.'), className="small text-muted border-start border-3 border-primary ps-3 mb-3")
    ])

    dynamic_opp_math = f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    content_elements.extend([
        html.Div([
            semantic_heading([html.I(className="bi bi-calculator me-2"), f"Opportunity Score: {loc_data.get('Opportunity_Score', 0)}/100"], level=3, visual_level=6, class_name="fw-bold text-primary mb-1"),
            html.P(html.I(dynamic_opp_math), className="small fw-bold text-dark mb-0 bg-white p-2 rounded border"),
        ], className="bg-light p-3 rounded border mb-3"),
    ])

    return True, html.Div(content_elements)
    return True, build_offcanvas_content(loc_data)

def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == '__main__':
    app.run(debug=is_debug_enabled())
    
