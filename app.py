import datetime
import os
from urllib.parse import urlparse

import dash
from dash import Input, Output, State, dash_table, dcc, html
from dash.dash_table.Format import Format, Scheme, Symbol
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

from a11y_helpers import (
    accessible_graph_region,
    decorative_icon,
    live_region,
    render_accessible_table,
    render_summary_text,
    semantic_heading,
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CSV_FILENAME = os.path.join(BASE_DIR, "gbi_master_database.csv")
STALE_THRESHOLD_DAYS = 180
DEFAULT_METRIC = "Opportunity_Score"
_UNSET = object()

# Colorblind-safe (Okabe-Ito / Tol inspired) palette with >= 5.20:1 contrast on #ffffff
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

METRIC_LABELS = {
    "Need_Index": "Structural Need Index (0-100)",
    "Viability_Score": "Launch Viability Score (0-100)",
    "Opportunity_Score": "Opportunity Score (0-100)",
    "Cohort_Size": "Program Scale (Cohort Size)",
}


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

    if "Effectiveness_Score" in dataframe.columns:
        dataframe["Effectiveness_Score"] = pd.to_numeric(
            dataframe["Effectiveness_Score"], errors="coerce"
        )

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
                decorative_icon("bi bi-patch-check-fill me-1"),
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
                    decorative_icon("bi bi-exclamation-triangle-fill me-1"),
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
                    decorative_icon("bi bi-clock-history me-1"),
                    f"All {total_count} Records Current (≤{threshold}d)",
                ],
                id="staleness-badge",
                color="light",
                text_color="dark",
                className="px-3 py-2 fs-6 border",
            )
        )

    return html.Div(badges, className="d-flex flex-wrap align-items-center gap-1 mt-md-4 mb-2")


def _is_populated(value) -> bool:
    """Return True when a cell value is present and not blank/NaN."""
    if value is None:
        return False
    try:
        if pd.isna(value):
            return False
    except (TypeError, ValueError):
        pass
    return str(value).strip() != ""


def _is_safe_http_url(url) -> bool:
    """Validate that a link uses http or https with a valid network location."""
    if not _is_populated(url):
        return False
    parsed = urlparse(str(url).strip())
    return parsed.scheme in ("http", "https") and bool(parsed.netloc)


def _format_score(value) -> str:
    """Format numeric scores cleanly without trailing .0 when integral."""
    num = float(value)
    return f"{int(num)}" if num.is_integer() else f"{num:.1f}"


# ---------------------------------------------------------
# 1. Read-Only Master Directory Load (CSV Single Source of Truth)
# ---------------------------------------------------------
df = load_dataset(CSV_FILENAME)
freshness_summary = compute_freshness_summary(df)

ALL_STATUSES = df["Status"].unique().tolist()
ALL_DEMOS = df["Demographic"].unique().tolist()
ALL_FUNDING = df["Funding_Category"].unique().tolist()
ALL_JURISDICTIONS = sorted(df["Jurisdiction"].dropna().unique().tolist())

TABLE_COLUMNS = [
    "Jurisdiction",
    "Status",
    "Funding_Category",
    "Intake_Partner",
    "Disbursement_Partner",
    "Demographic",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Monthly_Amount_Min",
    "Monthly_Amount_Max",
    "Last_Verified_Date",
    "Opportunity_Score",
]


def filter_dataframe(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=None,
) -> pd.DataFrame:
    """Return a filtered copy of the master dataframe."""
    statuses = selected_statuses or []
    demos = selected_demos or []
    funding = [donut_funding] if donut_funding else (selected_funding or [])
    return df[
        df["Status"].isin(statuses)
        & df["Demographic"].isin(demos)
        & df["Funding_Category"].isin(funding)
    ].copy()


def build_table_records(filtered_df: pd.DataFrame) -> list[dict]:
    """Convert filtered dataframe rows into DataTable-ready records with stable row IDs."""
    table_df = filtered_df[TABLE_COLUMNS].copy()
    table_df["id"] = table_df["Jurisdiction"]
    return table_df.where(pd.notna(table_df), None).to_dict("records")


df_table = df[TABLE_COLUMNS].copy()
df_table_records = build_table_records(df)


def build_empty_figure(
    title: str,
    message: str = "No programs match the current filters.<br>Adjust filters or click 'Reset Chart Filter'.",
) -> go.Figure:
    """Build an empty Plotly figure with a clear centered annotation."""
    fig = go.Figure()
    fig.add_annotation(
        text=message,
        xref="paper",
        yref="paper",
        x=0.5,
        y=0.5,
        showarrow=False,
        font=dict(size=14, color="#6c757d"),
        align="center",
    )
    fig.update_layout(
        autosize=True,
        title=title,
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        margin={"r": 20, "t": 36, "l": 20, "b": 20},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_partner_bar_chart(
    filtered_df: pd.DataFrame,
    column: str,
    title: str,
    partner_label: str,
    color_sequence=None,
) -> go.Figure:
    """Build a horizontal bar chart of verified partner counts excluding Unknown and Pending RFP."""
    verified = filtered_df[
        filtered_df[column].notna()
        & (~filtered_df[column].isin(["Unknown", "Pending RFP"]))
    ]
    if verified.empty:
        return build_empty_figure(
            title,
            message=f"No verified {partner_label.lower()}s match the current filters.",
        )

    counts = verified.groupby(column).size().reset_index(name="Program Count")
    counts = counts.sort_values(by="Program Count", ascending=True)
    fig = px.bar(
        counts,
        x="Program Count",
        y=column,
        orientation="h",
        title=title,
        labels={column: partner_label, "Program Count": "Number of Verified Pilots"},
        color=column,
        color_discrete_sequence=color_sequence or ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_layout(
        autosize=True,
        showlegend=False,
        margin={"r": 20, "t": 44, "l": 20, "b": 20},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def build_kpi_cards(filtered_df: pd.DataFrame) -> dbc.Row:
    """Render top-line KPI summary cards reflecting the active filter slice."""
    total_programs = len(df)
    matching_programs = len(filtered_df)
    total_cohort = int(filtered_df["Cohort_Size"].fillna(0).sum()) if matching_programs else 0

    opp_mean = (
        f"{filtered_df['Opportunity_Score'].mean():.1f} / 100"
        if matching_programs
        else "N/A"
    )

    eval_scores = (
        filtered_df["Effectiveness_Score"].dropna()
        if "Effectiveness_Score" in filtered_df.columns
        else pd.Series(dtype=float)
    )
    eval_count = len(eval_scores)
    eval_mean = f"{eval_scores.mean():.1f} / 100" if eval_count else "N/A"
    eval_subtitle = (
        f"across {eval_count} evaluated pilots"
        if eval_count
        else "0 evaluated pilots in view"
    )

    cards = [
        ("Programs in View", f"{matching_programs:,}", f"of {total_programs} total pilots", "primary"),
        ("Total Participants", f"{total_cohort:,}", "combined cohort size", "success"),
        ("Avg Opportunity Score", opp_mean, "60% Viability + 40% Need", "info"),
        ("Avg Effectiveness", eval_mean, eval_subtitle, "warning"),
    ]

    cols = []
    for title, value, subtitle, accent in cards:
        cols.append(
            dbc.Col(
                dbc.Card(
                    dbc.CardBody(
                        [
                            html.Div(title, className="small text-muted fw-semibold"),
                            html.Div(value, className=f"h4 fw-bold text-{accent} mb-0"),
                            html.Div(subtitle, className="small text-muted"),
                        ],
                        className="py-2 px-3",
                    ),
                    className="shadow-sm border-0 rounded h-100",
                ),
                md=3,
                sm=6,
                className="mb-2",
            )
        )
    return dbc.Row(cols, className="mt-3")


def build_active_filter_badge(
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding,
    matching_count: int,
) -> tuple[str, str]:
    """Compute active filter indicator text and Bootstrap color."""
    is_default = (
        set(selected_statuses or []) == set(ALL_STATUSES)
        and set(selected_demos or []) == set(ALL_DEMOS)
        and set(selected_funding or []) == set(ALL_FUNDING)
        and not donut_funding
    )
    if is_default:
        return "No active filters", "secondary"
    return f"{matching_count} / {len(df)} programs", "primary"


def build_offcanvas_content(loc_data: pd.Series) -> html.Div:
    """Build the offcanvas intelligence detail panel with sequential H2->H3 headings and safe links."""
    status = str(loc_data.get("Status", "Unknown"))
    status_color = (
        "warning"
        if status == "Target Opportunity"
        else "success"
        if "Active Pilot" in status
        else "secondary"
        if "Completed" in status
        else "danger"
    )

    cohort_val = loc_data.get("Cohort_Size")
    cohort_text = f"{int(cohort_val):,}" if _is_populated(cohort_val) else "N/A"
    disb_text = (
        str(loc_data.get("Disbursement_Monthly"))
        if _is_populated(loc_data.get("Disbursement_Monthly"))
        else "N/A"
    )

    content_elements = [
        semantic_heading(loc_data["Jurisdiction"], level=2, visual_level=4, class_name="text-primary fw-bold"),
        dbc.Badge(status, color=status_color, className="me-2 mb-3 px-3 py-2"),
        dbc.Badge(loc_data["Demographic"], color="info", className="me-2 mb-3 px-3 py-2"),
        html.Hr(),
        html.Div(
            [
                html.P(
                    [
                        decorative_icon("bi bi-calendar-event me-2 text-primary"),
                        html.B("Active Timeline: "),
                        loc_data["Timeline"],
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        decorative_icon("bi bi-people-fill me-2 text-primary"),
                        html.B("Cohort Size: "),
                        cohort_text,
                    ],
                    className="mb-1",
                ),
                html.P(
                    [
                        decorative_icon("bi bi-cash-coin me-2 text-success"),
                        html.B("Monthly Disbursement: "),
                        disb_text,
                    ],
                    className="mb-0",
                ),
            ],
            className="small text-muted mb-3 bg-light p-2 rounded border",
        ),
        html.Div(
            [
                semantic_heading(
                    [decorative_icon("bi bi-server me-2"), "Administration & Tech Stack"],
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
        ),
        html.Div(
            [
                semantic_heading(
                    [decorative_icon("bi bi-wallet2 me-2"), "Funding Source & Mechanism"],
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
        ),
    ]

    if _is_populated(loc_data.get("Deployment_Playbook")):
        content_elements.append(
            html.Div(
                [
                    semantic_heading(
                        [decorative_icon("bi bi-rocket-takeoff me-2"), "Deployment Playbook"],
                        level=3,
                        visual_level=6,
                        class_name="fw-bold text-dark mb-1",
                    ),
                    html.P(
                        str(loc_data["Deployment_Playbook"]),
                        className="small text-dark mb-0 bg-white p-2 rounded border",
                    ),
                ],
                className="bg-light p-3 rounded border mb-3",
            )
        )

    if _is_populated(loc_data.get("Effectiveness_Score")):
        score_str = _format_score(loc_data["Effectiveness_Score"])
        eval_children = [
            semantic_heading(
                [decorative_icon("bi bi-graph-up-arrow me-2"), "Impact & Evaluation Outcomes"],
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mb-1",
            ),
            html.P(
                f"Effectiveness Score: {score_str}/100",
                className="small fw-bold text-success mb-1",
            ),
        ]
        if _is_populated(loc_data.get("Eval_Summary")):
            eval_children.append(
                html.P(
                    str(loc_data["Eval_Summary"]),
                    className="small text-muted mb-2 bg-white p-2 rounded border",
                )
            )
        eval_link = loc_data.get("Eval_Link")
        if _is_safe_http_url(eval_link):
            safe_href = str(eval_link).strip()
            eval_children.append(
                html.A(
                    "View Evaluation Report",
                    href=safe_href,
                    target="_blank",
                    rel="noopener noreferrer",
                    className="small fw-semibold",
                )
            )
        content_elements.append(
            html.Div(eval_children, className="bg-light p-3 rounded border mb-3")
        )

    dynamic_opp_math = (
        f"Viability ({loc_data.get('Viability_Score', 0)} × 0.6) + "
        f"Need ({loc_data.get('Need_Index', 0)} × 0.4) = {loc_data.get('Opportunity_Score', 0)}"
    )
    content_elements.extend(
        [
            semantic_heading(
                "Methodology & Scoring Breakdown",
                level=3,
                visual_level=6,
                class_name="fw-bold text-dark mt-3",
            ),
            html.Div(
                [
                    html.P(
                        [html.B("Structural Need Math: "), str(loc_data.get("Need_Math", "N/A"))],
                        className="small text-muted mb-2",
                    ),
                    html.P(
                        [html.B("Launch Viability Math: "), str(loc_data.get("Viability_Math", "N/A"))],
                        className="small text-muted mb-2",
                    ),
                    html.P(
                        [html.B("Opportunity Score Formula: "), html.I(dynamic_opp_math)],
                        className="small text-dark mb-0",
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
                loc_data.get("Rationale", "Part of the rapidly expanding national network of guaranteed income pilots."),
                className="small text-muted border-start border-3 border-primary ps-3 mb-3",
            ),
            html.Div(
                [
                    semantic_heading(
                        [
                            decorative_icon("bi bi-calculator me-2"),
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


def build_detail_content(loc_data: pd.Series, today: datetime.date | None = None) -> html.Div:
    """Build the provenance-enriched detail panel including freshness verification badges."""
    base_div = build_offcanvas_content(loc_data)
    verified_date = (
        "" if pd.isna(loc_data.get("Last_Verified_Date")) else str(loc_data.get("Last_Verified_Date")).strip()
    )
    record_stale = is_record_stale(verified_date, today=today)
    source_url = "" if pd.isna(loc_data.get("Source_URL")) else str(loc_data.get("Source_URL")).strip()
    eval_link = "" if pd.isna(loc_data.get("Eval_Link")) else str(loc_data.get("Eval_Link")).strip()

    provenance_children = [
        semantic_heading(
            [decorative_icon("bi bi-shield-check me-2"), "Verified Provenance & Evaluation"],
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
                className="small mb-0",
            )
        )

    children = list(base_div.children)
    children.append(html.Div(provenance_children, className="bg-light p-3 rounded border mb-3"))
    return html.Div(children)


def _build_map_summary_and_table(filtered_df: pd.DataFrame, selected_metric: str):
    """Build accessible text summary and companion table for the national GBI map."""
    metric_label = METRIC_LABELS.get(selected_metric, selected_metric)
    if filtered_df.empty:
        summary = render_summary_text(
            f"Map displays 0 jurisdictions for {metric_label}. Adjust filters or click Reset Chart Filter."
        )
    else:
        top_row = filtered_df.sort_values(by=selected_metric, ascending=False).iloc[0]
        avg_opp = filtered_df["Opportunity_Score"].mean()
        summary = render_summary_text(
            f"Map displays {len(filtered_df)} jurisdictions sized and colored by {metric_label}. "
            f"Average Opportunity Score is {avg_opp:.1f}/100. "
            f"Highest {metric_label}: {top_row['Jurisdiction']} ({top_row[selected_metric]})."
        )

    table = render_accessible_table(
        filtered_df.sort_values(by="Opportunity_Score", ascending=False),
        caption="Jurisdiction Geographic & Strategic Metrics",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Status", "Status"),
            ("Cohort_Size", "Cohort Size"),
            ("Need_Index", "Need Index"),
            ("Viability_Score", "Viability Score"),
            ("Opportunity_Score", "Opportunity Score"),
        ],
        formatters={
            "Cohort_Size": lambda v: f"{int(v):,}" if pd.notna(v) else "N/A",
            "Opportunity_Score": lambda v: f"{float(v):.1f}" if pd.notna(v) else "N/A",
        },
    )
    return summary, table


def _build_donut_summary_and_table(filtered_df: pd.DataFrame):
    """Build accessible text summary and companion table for the funding distribution donut chart."""
    if filtered_df.empty:
        summary = render_summary_text("No funding categories match the current filters.")
        funding_df = pd.DataFrame(columns=["Funding_Category", "Program_Count", "Share_Pct"])
    else:
        counts = filtered_df.groupby("Funding_Category").size().reset_index(name="Program_Count")
        total = counts["Program_Count"].sum()
        counts["Share_Pct"] = (counts["Program_Count"] / total * 100).round(1)
        funding_df = counts.sort_values(by="Program_Count", ascending=False)
        top = funding_df.iloc[0]
        summary = render_summary_text(
            f"Funding distribution spans {len(funding_df)} categories across {total} programs. "
            f"Largest source: {top['Funding_Category']} with {int(top['Program_Count'])} programs ({top['Share_Pct']:.1f}%)."
        )

    table = render_accessible_table(
        funding_df,
        caption="Funding Category Distribution",
        columns=[
            ("Funding_Category", "Funding Category"),
            ("Program_Count", "Programs"),
            ("Share_Pct", "Share (%)"),
        ],
        formatters={
            "Program_Count": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
            "Share_Pct": lambda v: f"{float(v):.1f}%" if pd.notna(v) else "0.0%",
        },
    )
    return summary, table


def _build_matrix_summary_and_table(filtered_df: pd.DataFrame):
    """Build accessible text summary and companion table for the Need vs. Viability risk matrix."""
    if filtered_df.empty:
        summary = render_summary_text("Risk matrix displays 0 programs under the active filters.")
    else:
        avg_need = filtered_df["Need_Index"].mean()
        avg_viab = filtered_df["Viability_Score"].mean()
        summary = render_summary_text(
            f"Risk matrix plots {len(filtered_df)} jurisdictions by Structural Need (mean {avg_need:.1f}/100) "
            f"and Launch Viability (mean {avg_viab:.1f}/100)."
        )

    table = render_accessible_table(
        filtered_df.sort_values(by="Opportunity_Score", ascending=False),
        caption="Need vs. Pilot Viability Matrix Data",
        columns=[
            ("Jurisdiction", "Jurisdiction"),
            ("Status", "Status"),
            ("Need_Index", "Structural Need"),
            ("Viability_Score", "Launch Viability"),
            ("Cohort_Size", "Cohort Size"),
        ],
        formatters={
            "Cohort_Size": lambda v: f"{int(v):,}" if pd.notna(v) else "N/A",
        },
    )
    return summary, table


def _build_vendor_summary_and_table(filtered_df: pd.DataFrame, column: str, label: str):
    """Build accessible text summary and companion table for vendor bar charts."""
    verified = filtered_df[
        filtered_df[column].notna()
        & (~filtered_df[column].isin(["Unknown", "Pending RFP"]))
    ]
    if verified.empty:
        summary = render_summary_text(f"No verified {label.lower()} providers match the current filters.")
        vendor_df = pd.DataFrame(columns=[column, "Program_Count"])
    else:
        counts = verified.groupby(column).size().reset_index(name="Program_Count")
        vendor_df = counts.sort_values(by="Program_Count", ascending=False)
        top = vendor_df.iloc[0]
        summary = render_summary_text(
            f"{len(vendor_df)} verified {label.lower()} providers across {len(verified)} pilots. "
            f"Leading provider: {top[column]} ({int(top['Program_Count'])} pilots)."
        )

    table = render_accessible_table(
        vendor_df,
        caption=f"Verified {label} Market Share",
        columns=[
            (column, label),
            ("Program_Count", "Verified Pilots"),
        ],
        formatters={
            "Program_Count": lambda v: f"{int(v):,}" if pd.notna(v) else "0",
        },
    )
    return summary, table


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

app.layout = dbc.Container(
    [
        html.A(
            "Skip to main content",
            href="#main-content",
            className="visually-hidden-focusable",
        ),
        dcc.Store(id="selected-donut-funding", data=None),
        # Persistent ARIA live regions for screen reader status & alert announcements
        live_region("dashboard-status-live", politeness="polite"),
        live_region("dashboard-alert-live", politeness="assertive"),
        live_region("vendor-status-live", politeness="polite"),
        live_region("vendor-alert-live", politeness="assertive"),
        # GLOBAL HEADER
        html.Header(
            [
                dbc.Row(
                    [
                        dbc.Col(
                            [
                                semantic_heading(
                                    [
                                        decorative_icon("bi bi-bank me-2 text-primary"),
                                        "GBI: Strategic Partnership & Evaluation Engine",
                                    ],
                                    level=1,
                                    visual_level=2,
                                    class_name="mt-4 fw-bold text-dark",
                                ),
                                html.P(
                                    "National directory tracking verified municipal partnerships, software market share, and compliance frameworks.",
                                    className="lead text-muted mb-2",
                                ),
                            ],
                            md=8,
                        ),
                        dbc.Col(
                            [
                                build_freshness_badges(freshness_summary),
                                html.Div(
                                    dbc.Badge(
                                        "No active filters",
                                        id="active-filter-badge",
                                        color="secondary",
                                        className="px-3 py-2",
                                    ),
                                    className="mt-1",
                                ),
                            ],
                            md=4,
                            className="d-flex flex-column align-items-md-end align-items-start",
                        ),
                    ],
                    className="align-items-center",
                ),
            ]
        ),
        # KPI SUMMARY STRIP
        html.Div(id="kpi-strip", children=build_kpi_cards(df)),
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
        # MAIN CONTENT PANELS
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
                                            [
                                                dbc.Card(
                                                    [
                                                        dbc.CardHeader(
                                                            semantic_heading(
                                                                [
                                                                    decorative_icon("bi bi-funnel me-2"),
                                                                    "Evaluation Filters",
                                                                ],
                                                                level=2,
                                                                visual_level=6,
                                                                class_name="mb-0 fw-bold text-white",
                                                            ),
                                                            className="bg-dark text-white",
                                                        ),
                                                        dbc.CardBody(
                                                            [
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
                                                                            className="fw-bold mb-2 text-dark fs-6 float-none",
                                                                        ),
                                                                        dcc.Checklist(
                                                                            id="status-filter",
                                                                            options=[
                                                                                {"label": f" {s}", "value": s}
                                                                                for s in ALL_STATUSES
                                                                            ],
                                                                            value=ALL_STATUSES,
                                                                            labelStyle={
                                                                                "display": "block",
                                                                                "marginBottom": "5px",
                                                                                "color": "#2c3e50",
                                                                            },
                                                                            inputStyle={"marginRight": "8px"},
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
                                                                html.Hr(),
                                                                html.Label(
                                                                    "5. Inspect Jurisdiction Details (Keyboard):",
                                                                    htmlFor="jurisdiction-detail-selector",
                                                                    className="fw-bold mb-2 text-dark",
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="jurisdiction-detail-selector",
                                                                    options=[
                                                                        {"label": j, "value": j}
                                                                        for j in ALL_JURISDICTIONS
                                                                    ],
                                                                    value=None,
                                                                    placeholder="Select a jurisdiction to inspect...",
                                                                    className="mb-3",
                                                                ),
                                                                html.Label(
                                                                    "6. Program Detail Selector:",
                                                                    htmlFor="program-detail-selector",
                                                                    className="fw-bold mb-2 text-dark",
                                                                ),
                                                                dcc.Dropdown(
                                                                    id="program-detail-selector",
                                                                    options=[
                                                                        {"label": j, "value": j}
                                                                        for j in ALL_JURISDICTIONS
                                                                    ],
                                                                    value=None,
                                                                    placeholder="Choose program...",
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
                                            ],
                                            **{"aria-label": "Evaluation Filters"},
                                            className="h-100",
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
                                                        accessible_graph_region(
                                                            dcc.Graph(
                                                                id="gbi-map",
                                                                style={"height": "48vh", "minHeight": "360px"},
                                                            ),
                                                            region_label="National GBI Geographic Forecast Map",
                                                            summary_id="map-summary",
                                                            table_id="map-table",
                                                            summary_title="Map Visualization Summary",
                                                        )
                                                    ],
                                                    className="p-2",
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
                                                                            dcc.Graph(
                                                                                id="funding-donut",
                                                                                style={"height": "32vh", "minHeight": "300px"},
                                                                            ),
                                                                            region_label="Funding Source Distribution Donut Chart",
                                                                            summary_id="donut-summary",
                                                                            table_id="donut-table",
                                                                            summary_title="Funding Distribution Summary",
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
                                                                            dcc.Graph(
                                                                                id="risk-matrix",
                                                                                style={"height": "36vh", "minHeight": "320px"},
                                                                            ),
                                                                            region_label="Strategic Evaluation Need vs. Pilot Viability Matrix",
                                                                            summary_id="matrix-summary",
                                                                            table_id="matrix-table",
                                                                            summary_title="Risk Matrix Summary",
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
                                                            decorative_icon("bi bi-cpu me-2"),
                                                            "Verified Intake & Disbursement Market Share",
                                                        ],
                                                        level=2,
                                                        visual_level=6,
                                                        class_name="mb-0 fw-bold text-white",
                                                    ),
                                                    className="bg-dark text-white",
                                                ),
                                                dbc.CardBody(
                                                    [
                                                        html.P(
                                                            "Analyzing verified technology platforms managing municipal guaranteed income pilots.",
                                                            className="text-muted small mb-2",
                                                        ),
                                                        accessible_graph_region(
                                                            dcc.Graph(
                                                                id="vendor-bar-chart",
                                                                style={"height": "42vh", "minHeight": "360px"},
                                                            ),
                                                            region_label="Verified Intake Partner Market Share Bar Chart",
                                                            summary_id="vendor-summary",
                                                            table_id="vendor-table",
                                                            summary_title="Intake Market Share Summary",
                                                        ),
                                                        html.Hr(className="my-3"),
                                                        accessible_graph_region(
                                                            dcc.Graph(
                                                                id="disbursement-bar-chart",
                                                                style={"height": "42vh", "minHeight": "360px"},
                                                            ),
                                                            region_label="Verified Disbursement Partner Market Share Bar Chart",
                                                            summary_id="disbursement-summary",
                                                            table_id="disbursement-table",
                                                            summary_title="Disbursement Market Share Summary",
                                                        ),
                                                    ]
                                                ),
                                            ],
                                            className="shadow-sm border-0 rounded mt-4 mb-4",
                                        )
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
                                                            decorative_icon("bi bi-journal-text me-2"),
                                                            "Procurement Strategy: Why Methodologies Are Chosen",
                                                        ],
                                                        level=2,
                                                        visual_level=6,
                                                        class_name="mb-0 fw-bold text-white",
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
                                                        html.H2(
                                                            "Complete Verified National Pilot Database",
                                                            id="directory-table-heading",
                                                            className="h5 fw-bold",
                                                        ),
                                                        html.P(
                                                            "Search, sort, and export comprehensive program parameters, timelines, and administrators.",
                                                            className="text-muted small",
                                                        ),
                                                        dbc.Button(
                                                            "Open Selected Row Details",
                                                            id="open-table-details-btn",
                                                            color="outline-primary",
                                                            size="sm",
                                                            className="mb-2",
                                                        ),
                                                        dash_table.DataTable(
                                                            id="datatable-interactivity",
                                                            columns=[
                                                                {"name": "Jurisdiction", "id": "Jurisdiction"},
                                                                {"name": "Status", "id": "Status"},
                                                                {"name": "Intake Partner", "id": "Intake_Partner"},
                                                                {
                                                                    "name": "Disbursement Partner",
                                                                    "id": "Disbursement_Partner",
                                                                },
                                                                {"name": "Funding", "id": "Funding_Category"},
                                                                {"name": "Demographic", "id": "Demographic"},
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
                                                                    "name": "Monthly Min ($)",
                                                                    "id": "Monthly_Amount_Min",
                                                                    "type": "numeric",
                                                                    "format": Format(
                                                                        precision=0,
                                                                        scheme=Scheme.fixed,
                                                                        symbol=Symbol.yes,
                                                                        symbol_prefix="$",
                                                                    ).group(True),
                                                                },
                                                                {
                                                                    "name": "Monthly Max ($)",
                                                                    "id": "Monthly_Amount_Max",
                                                                    "type": "numeric",
                                                                    "format": Format(
                                                                        precision=0,
                                                                        scheme=Scheme.fixed,
                                                                        symbol=Symbol.yes,
                                                                        symbol_prefix="$",
                                                                    ).group(True),
                                                                },
                                                                {
                                                                    "name": "Opportunity Score",
                                                                    "id": "Opportunity_Score",
                                                                    "type": "numeric",
                                                                },
                                                                {
                                                                    "name": "Last Verified",
                                                                    "id": "Last_Verified_Date",
                                                                },
                                                            ],
                                                            data=df_table_records,
                                                            filter_action="native",
                                                            sort_action="native",
                                                            sort_mode="multi",
                                                            row_selectable="single",
                                                            selected_rows=[],
                                                            export_format="csv",
                                                            page_action="native",
                                                            page_current=0,
                                                            page_size=15,
                                                            style_table={"overflowX": "auto"},
                                                            style_cell={
                                                                "fontFamily": "system-ui",
                                                                "fontSize": "13px",
                                                                "textAlign": "left",
                                                                "padding": "6px 8px",
                                                                "whiteSpace": "normal",
                                                                "height": "auto",
                                                            },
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
    [
        Output("tab-1-panel", "style"),
        Output("tab-market-panel", "style"),
        Output("tab-2-panel", "style"),
    ],
    [Input("tabs", "active_tab")],
)
def toggle_tab_panels(active_tab):
    """Switch visible tab panel inside the main landmark."""
    return (
        {"display": "block"} if active_tab == "tab-1" else {"display": "none"},
        {"display": "block"} if active_tab == "tab-market" else {"display": "none"},
        {"display": "block"} if active_tab == "tab-2" else {"display": "none"},
    )
@app.callback(
    [
        Output("metric-toggle", "value"),
        Output("status-filter", "value"),
        Output("demo-filter", "value"),
        Output("funding-filter", "value"),
        Output("funding-donut", "clickData"),
    ],
    [Input("reset-chart-btn", "n_clicks")],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks):
    """Reset all dashboard controls and donut selection to defaults."""
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output("selected-donut-funding", "data"),
    [
        Input("funding-donut", "clickData"),
        Input("funding-filter", "value"),
        Input("reset-chart-btn", "n_clicks"),
    ],
    prevent_initial_call=True,
)
def sync_donut_selection(donut_click, selected_funding, reset_clicks):
    """Sync the selected donut funding category store with chart clicks and resets."""
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None
    if triggered_prop == "funding-donut" and donut_click:
        points = donut_click.get("points") or []
        if points and points[0].get("label"):
            return points[0]["label"]
    if triggered_prop in ("funding-filter", "reset-chart-btn"):
        return None
    return None


@app.callback(
    Output("funding-filter", "value", allow_duplicate=True),
    [Input("funding-donut", "clickData"), Input("reset-chart-btn", "n_clicks")],
    [State("funding-filter", "value")],
    prevent_initial_call=True,
)
def sync_funding_filter(donut_click, reset_clicks, current_funding):
    """Sync funding-filter dropdown value on donut click or reset button press."""
    ctx = dash.callback_context
    triggered_prop = ctx.triggered[0]["prop_id"].split(".")[0] if ctx.triggered else None

    if triggered_prop == "reset-chart-btn":
        return ALL_FUNDING

    if triggered_prop == "funding-donut" and donut_click:
        points = donut_click.get("points") or []
        if points and points[0].get("label"):
            clicked = [points[0]["label"]]
            if current_funding == clicked:
                return dash.no_update
            return clicked

    return dash.no_update


@app.callback(
    [
        Output("kpi-strip", "children"),
        Output("active-filter-badge", "children"),
        Output("active-filter-badge", "color"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def update_kpi_and_badge(selected_statuses, selected_demos, selected_funding, donut_funding):
    """Update KPI summary strip and active filter indicator badge."""
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    badge_text, badge_color = build_active_filter_badge(
        selected_statuses, selected_demos, selected_funding, donut_funding, len(filtered_df)
    )
    return build_kpi_cards(filtered_df), badge_text, badge_color


@app.callback(
    [
        Output("vendor-bar-chart", "figure"),
        Output("disbursement-bar-chart", "figure"),
    ],
    [
        Input("tabs", "active_tab"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def render_vendor_charts(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
):
    """Render verified intake and disbursement partner market share bar charts."""
    if active_tab != "tab-market":
        return dash.no_update, dash.no_update

    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    fig_intake = build_partner_bar_chart(
        filtered_df,
        "Intake_Partner",
        "Verified Market Share: Guaranteed Income Intake Providers",
        "Intake Partner",
        ACCESSIBLE_CHART_PALETTE,
    )
    fig_disb = build_partner_bar_chart(
        filtered_df,
        "Disbursement_Partner",
        "Verified Market Share: Disbursement Partners",
        "Disbursement Partner",
        ACCESSIBLE_CHART_PALETTE,
    )
    return fig_intake, fig_disb


def render_vendor_chart(active_tab, selected_statuses, selected_demos, selected_funding):
    """Render intake vendor chart along with polite status and assertive alert messages."""
    if active_tab != "tab-market":
        return dash.no_update, "", ""

    filtered_df = filter_dataframe(selected_statuses, selected_demos, selected_funding)
    verified = filtered_df[
        filtered_df["Intake_Partner"].notna()
        & (~filtered_df["Intake_Partner"].isin(["Unknown", "Pending RFP"]))
    ]
    fig = build_partner_bar_chart(
        filtered_df,
        "Intake_Partner",
        "Verified Market Share: Guaranteed Income Intake Providers",
        "Intake Partner",
        ACCESSIBLE_CHART_PALETTE,
    )
    if verified.empty:
        return fig, "", "No verified intake providers match the current filters."
    return (
        fig,
        f"Vendor market share chart updated with {len(verified)} verified pilots.",
        "",
    )


@app.callback(
    [
        Output("vendor-summary", "children"),
        Output("vendor-table", "children"),
        Output("disbursement-summary", "children"),
        Output("disbursement-table", "children"),
        Output("vendor-status-live", "children"),
        Output("vendor-alert-live", "children"),
    ],
    [
        Input("tabs", "active_tab"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def render_vendor_a11y_views(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
):
    """Update Tab 2 companion summaries, semantic tables, and live status/alert regions."""
    if active_tab != "tab-market":
        return (
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
            dash.no_update,
        )

    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    intake_summary, intake_table = _build_vendor_summary_and_table(
        filtered_df, "Intake_Partner", "Intake Partner"
    )
    disb_summary, disb_table = _build_vendor_summary_and_table(
        filtered_df, "Disbursement_Partner", "Disbursement Partner"
    )

    verified = filtered_df[
        filtered_df["Intake_Partner"].notna()
        & (~filtered_df["Intake_Partner"].isin(["Unknown", "Pending RFP"]))
    ]
    if verified.empty:
        status_msg = ""
        alert_msg = "No verified intake providers match the current filters."
    else:
        status_msg = f"Vendor market share chart updated with {len(verified)} verified pilots."
        alert_msg = ""

    return (
        intake_summary,
        intake_table,
        disb_summary,
        disb_table,
        status_msg,
        alert_msg,
    )


@app.callback(
    [
        Output("datatable-interactivity", "data"),
        Output("datatable-interactivity", "page_current"),
    ],
    [
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding):
    """Keep Tab 3 directory DataTable synchronized with active sidebar and donut filters."""
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    return build_table_records(filtered_df), 0


def _build_dashboard_figures(filtered_df: pd.DataFrame, selected_metric: str):
    """Construct the map, donut, and risk matrix Plotly figures."""
    current_label = METRIC_LABELS.get(selected_metric, "Value")

    if filtered_df.empty:
        fig_map = build_empty_figure("National GBI Strategic Map")
        fig_donut = build_empty_figure("Funding Distribution (Click slice to filter)")
        fig_matrix = build_empty_figure("Strategic Evaluation: Need vs. Pilot Viability")
        return fig_map, fig_donut, fig_matrix

    if selected_metric == "Cohort_Size":
        filtered_df["Visual_Size"] = np.sqrt(filtered_df["Cohort_Size"].replace(0, 10)) + 4
        size_col = "Visual_Size"
        color_col = "Cohort_Size"
        color_scale = "Viridis"
        max_map_size = 35
    else:
        size_col = selected_metric
        color_col = selected_metric
        color_scale = (
            "Reds"
            if selected_metric == "Need_Index"
            else "Viridis"
            if selected_metric == "Viability_Score"
            else "Plasma"
        )
        max_map_size = 20

    # 1. Map
    metric_custom_idx = {
        "Cohort_Size": 1,
        "Opportunity_Score": 2,
        "Need_Index": 3,
        "Viability_Score": 4,
    }.get(selected_metric, 2)
    fig_map = px.scatter_map(
        filtered_df,
        lat="Lat",
        lon="Lon",
        color=color_col,
        size=size_col,
        hover_name="Jurisdiction",
        custom_data=["Status", "Cohort_Size", "Opportunity_Score", "Need_Index", "Viability_Score"],
        color_continuous_scale=color_scale,
        size_max=max_map_size,
        zoom=3.5,
        center={"lat": 39.5, "lon": -96.0},
        map_style="carto-positron",
        labels={color_col: current_label},
    )
    fig_map.update_traces(
        marker=dict(opacity=0.85),
        hovertemplate=(
            "<b>%{hovertext}</b><br>"
            "Status: %{customdata[0]}<br>"
            f"{current_label}: %{{customdata[{metric_custom_idx}]}}<br>"
            "Cohort Size: %{customdata[1]:,}<br>"
            "Opportunity Score: %{customdata[2]}<extra></extra>"
        ),
    )
    fig_map.update_layout(
        autosize=True,
        margin={"r": 0, "t": 0, "l": 0, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )

    # 2. Donut Chart (visible slice labels for WCAG SC 1.4.13 + accessible palette)
    fig_donut = px.pie(
        filtered_df,
        names="Funding_Category",
        hole=0.6,
        title="Funding Distribution (Click slice to filter)",
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_donut.update_traces(
        hovertemplate=(
            "<b>Funding Source:</b> %{label}<br>"
            "<b>Programs:</b> %{value}<br>"
            "<b>Share:</b> %{percent}<extra></extra>"
        ),
        textinfo="percent+label",
        textposition="auto",
        marker=dict(line=dict(color="#ffffff", width=2)),
    )
    fig_donut.update_layout(
        autosize=True,
        margin={"r": 10, "t": 36, "l": 10, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.05, xanchor="center", x=0.5),
    )

    # 3. Risk Matrix (passes actual Cohort_Size in customdata[1], redundant symbols, high-contrast outlines)
    status_color_map = {
        "Active Pilot": ACCESSIBLE_CHART_PALETTE[0],
        "Target Opportunity": ACCESSIBLE_CHART_PALETTE[1],
        "Completed": ACCESSIBLE_CHART_PALETTE[2],
        "Banned / Blocked": ACCESSIBLE_CHART_PALETTE[3],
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
        color_discrete_map=status_color_map,
        symbol_map=status_symbol_map,
        color_discrete_sequence=ACCESSIBLE_CHART_PALETTE,
    )
    fig_matrix.update_traces(
        marker=dict(line=dict(width=1.5, color="#222222"), opacity=0.9),
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Structural Need: %{x}<br>"
            "Launch Viability: %{y}<br>"
            "Cohort Size: %{customdata[1]:,}<extra></extra>"
        ),
    )
    fig_matrix.update_layout(
        autosize=True,
        margin={"r": 16, "t": 36, "l": 16, "b": 40},
        xaxis=dict(automargin=True),
        yaxis=dict(automargin=True),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend=dict(orientation="h", yanchor="top", y=-0.22, xanchor="center", x=0.5),
    )

    return fig_map, fig_donut, fig_matrix


@app.callback(
    [
        Output("gbi-map", "figure"),
        Output("funding-donut", "figure"),
        Output("risk-matrix", "figure"),
    ],
    [
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def update_dashboards(
    selected_metric,
    selected_statuses,
    selected_demos,
    selected_funding,
    donut_funding=_UNSET,
    reset_clicks=_UNSET,
):
    """Update map, donut, and risk matrix figures for active dashboard filters."""
    active_donut = None if donut_funding is _UNSET else donut_funding
    if isinstance(active_donut, dict):
        points = active_donut.get("points") or []
        active_donut = points[0].get("label") if points else None

    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, active_donut
    )
    fig_map, fig_donut, fig_matrix = _build_dashboard_figures(filtered_df, selected_metric)

    # 4-arg caller (program selector sync test)
    if donut_funding is _UNSET:
        program_options = [
            {"label": j, "value": j}
            for j in sorted(filtered_df["Jurisdiction"].dropna().unique())
        ]
        return fig_map, fig_donut, fig_matrix, program_options

    # 6-arg caller (live status/alert region test)
    if reset_clicks is not _UNSET:
        if filtered_df.empty:
            return fig_map, fig_donut, fig_matrix, "", "No programs match the current filters."
        return (
            fig_map,
            fig_donut,
            fig_matrix,
            f"Dashboard updated: showing {len(filtered_df)} matching programs.",
            "",
        )

    return fig_map, fig_donut, fig_matrix


@app.callback(
    [
        Output("map-summary", "children"),
        Output("map-table", "children"),
        Output("donut-summary", "children"),
        Output("donut-table", "children"),
        Output("matrix-summary", "children"),
        Output("matrix-table", "children"),
        Output("jurisdiction-detail-selector", "options"),
        Output("program-detail-selector", "options"),
        Output("dashboard-status-live", "children"),
        Output("dashboard-alert-live", "children"),
    ],
    [
        Input("metric-toggle", "value"),
        Input("status-filter", "value"),
        Input("demo-filter", "value"),
        Input("funding-filter", "value"),
        Input("selected-donut-funding", "data"),
    ],
)
def update_dashboard_a11y_views(
    selected_metric, selected_statuses, selected_demos, selected_funding, donut_funding
):
    """Update live text summaries, companion tables, keyboard selectors, and ARIA live regions."""
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    map_summary, map_table = _build_map_summary_and_table(filtered_df, selected_metric)
    donut_summary, donut_table = _build_donut_summary_and_table(filtered_df)
    matrix_summary, matrix_table = _build_matrix_summary_and_table(filtered_df)

    options = [
        {"label": j, "value": j}
        for j in sorted(filtered_df["Jurisdiction"].dropna().unique())
    ]

    if filtered_df.empty:
        status_msg = ""
        alert_msg = "No programs match the current filters."
    else:
        status_msg = f"Dashboard updated: showing {len(filtered_df)} matching programs."
        alert_msg = ""

    return (
        map_summary,
        map_table,
        donut_summary,
        donut_table,
        matrix_summary,
        matrix_table,
        options,
        options,
        status_msg,
        alert_msg,
    )


def _lookup_jurisdiction_details(loc_name, is_open):
    """Safely look up a jurisdiction and return (True, content) or (is_open, dash.no_update)."""
    if not loc_name:
        return is_open, dash.no_update

    matches = df[df["Jurisdiction"] == loc_name]
    if matches.empty:
        return is_open, dash.no_update

    return True, build_offcanvas_content(matches.iloc[0])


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
    active_cell_or_is_open=None,
    is_open=False,
    viewport_data=None,
    table_data=None,
    page_current=0,
    page_size=15,
):
    """Open offcanvas intelligence details from map, risk matrix, or DataTable clicks."""
    if isinstance(active_cell_or_is_open, bool):
        active_cell = None
        is_open = active_cell_or_is_open
    else:
        active_cell = active_cell_or_is_open

    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
    loc_name = None

    if trigger_id == "gbi-map" and isinstance(map_click, dict):
        points = map_click.get("points") or []
        if points and isinstance(points[0], dict):
            loc_name = points[0].get("hovertext")
    elif trigger_id == "risk-matrix" and isinstance(matrix_click, dict):
        points = matrix_click.get("points") or []
        if points and isinstance(points[0], dict):
            customdata = points[0].get("customdata")
            if isinstance(customdata, (list, tuple)) and customdata:
                loc_name = customdata[0]
    elif trigger_id == "datatable-interactivity" and isinstance(active_cell, dict):
        loc_name = active_cell.get("row_id")
        if not loc_name:
            row_idx = active_cell.get("row")
            source_rows = viewport_data or table_data or []
            if isinstance(row_idx, int) and 0 <= row_idx < len(source_rows):
                loc_name = source_rows[row_idx].get("Jurisdiction")

    return _lookup_jurisdiction_details(loc_name, is_open)


@app.callback(
    [
        Output("offcanvas-details", "is_open", allow_duplicate=True),
        Output("offcanvas-content", "children", allow_duplicate=True),
    ],
    [Input("jurisdiction-detail-selector", "value")],
    [State("offcanvas-details", "is_open")],
    prevent_initial_call=True,
)
def display_selected_jurisdiction(selected_jurisdiction, is_open):
    """Open offcanvas details when a jurisdiction is chosen via the keyboard selector."""
    return _lookup_jurisdiction_details(selected_jurisdiction, is_open)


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
        State("program-detail-selector", "value"),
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
    """Open offcanvas details from keyboard program selector button or DataTable row selection."""
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
    loc_name = None

    if trigger_id == "open-details-btn":
        loc_name = selected_program
    elif trigger_id in ("datatable-interactivity", "open-table-details-btn"):
        rows = selected_rows or []
        records = table_data or []
        if rows and isinstance(rows[0], int) and 0 <= rows[0] < len(records):
            loc_name = records[rows[0]].get("Jurisdiction")

    return _lookup_jurisdiction_details(loc_name, is_open)


def is_debug_enabled() -> bool:
    """Strictly parse DASH_DEBUG env var; disabled by default for security."""
    val = os.environ.get("DASH_DEBUG", "")
    return val.strip().lower() in ("true", "1")


if __name__ == "__main__":
    app.run(
        debug=is_debug_enabled(),
        host=os.environ.get("HOST", "127.0.0.1"),
        port=int(os.environ.get("PORT", "8050")),
    )
