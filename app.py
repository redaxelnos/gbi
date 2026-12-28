import datetime
import os
from urllib.parse import urlparse

import dash
import dash_bootstrap_components as dbc
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Input, Output, State, dash_table, dcc, html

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
    demos = list(selected_demos) if selected_demos else []
    if _is_populated(donut_funding):
        funding = [donut_funding]
    else:
        funding = list(selected_funding) if selected_funding else []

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
        return build_empty_figure(
            title, f"No verified {partner_label.lower()} data matches the current filters."
        )

    partner_counts = valid_df.groupby(column).size().reset_index(name="Program Count")
    partner_counts = partner_counts.sort_values(
        by=["Program Count", column], ascending=[True, False]
    )

    fig = px.bar(
        partner_counts,
        x="Program Count",
        y=column,
        orientation="h",
        title=title,
        labels={column: partner_label, "Program Count": "Number of Verified Pilots"},
        color=column,
        color_discrete_sequence=color_sequence or ACCESSIBLE_CHART_PALETTE,
    )
    fig.update_layout(
        showlegend=False,
        autosize=True,
        margin={"r": 20, "t": 50, "l": 20, "b": 20},
        xaxis={"automargin": True},
        yaxis={"automargin": True},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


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
    detail = f" (Donut: {donut_funding})" if _is_populated(donut_funding) else ""
    return (
        f"{active_filters} active {filter_word}{detail} · {matching_count} / {TOTAL_PROGRAMS} programs",
        "primary",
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
                                                                "fontFamily": "system-ui",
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
    [Input("reset-chart-btn", "n_clicks"), Input("directory-reset-btn", "n_clicks")],
    prevent_initial_call=True,
)
def reset_all_filters(reset_clicks, directory_reset_clicks=None):
    if not reset_clicks and not directory_reset_clicks:
        return (dash.no_update,) * 5
    return DEFAULT_METRIC, ALL_STATUSES, ALL_DEMOS, ALL_FUNDING, None


@app.callback(
    Output("donut-funding-store", "data"),
    [
        Input("funding-donut", "clickData"),
        Input("funding-filter", "value"),
        Input("reset-chart-btn", "n_clicks"),
        Input("directory-reset-btn", "n_clicks"),
    ],
)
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
            f"No verified {empty_noun} match the current filters.",
        )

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
    )
    return fig, header, subtitle, status_msg, alert_msg


def render_vendor_charts(
    active_tab, selected_statuses, selected_demos, selected_funding, donut_funding
):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    fig_intake = build_partner_bar_chart(
        filtered_df,
        column="Intake_Partner",
        title=PARTNER_LAYER_CONFIG["Intake_Partner"]["title"],
        partner_label=PARTNER_LAYER_CONFIG["Intake_Partner"]["partner_label"],
        color_sequence=PARTNER_LAYER_CONFIG["Intake_Partner"]["color_sequence"],
    )
    fig_disbursement = build_partner_bar_chart(
        filtered_df,
        column="Disbursement_Partner",
        title=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["title"],
        partner_label=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["partner_label"],
        color_sequence=PARTNER_LAYER_CONFIG["Disbursement_Partner"]["color_sequence"],
    )
    return fig_intake, fig_disbursement


def update_directory_table(selected_statuses, selected_demos, selected_funding, donut_funding=None):
    filtered_df = filter_dataframe(
        selected_statuses, selected_demos, selected_funding, donut_funding
    )
    return build_table_records(filtered_df), 0


@app.callback(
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
    selected_metric = selected_metric or DEFAULT_METRIC
    effective_donut = None if donut_funding is _UNSET else donut_funding
    if isinstance(effective_donut, dict):
        points = effective_donut.get("points") or []
        effective_donut = points[0].get("label") if points and isinstance(points[0], dict) else None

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
            f"{hover_metric_label}: " + "%{customdata[1]:,}<extra></extra>"
        )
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
        margin={"r": 10, "t": 40, "l": 10, "b": 40},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend={"orientation": "h", "yanchor": "top", "y": -0.1, "xanchor": "center", "x": 0.5},
    )

    # 3. Risk Matrix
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
    if not _is_populated(selected_jurisdiction):
        return is_open, dash.no_update
    matching_rows = df[df["Jurisdiction"] == selected_jurisdiction]
    if matching_rows.empty:
        return is_open, dash.no_update
    return True, build_offcanvas_content(matching_rows.iloc[0])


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
    ctx = dash.callback_context
    if not ctx.triggered:
        return is_open, dash.no_update

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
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
def display_click_data(
    map_click,
    matrix_click,
    active_cell=None,
    is_open=False,
    derived_virtual_data=None,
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

    trigger_id = ctx.triggered[0]["prop_id"].split(".")[0]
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

    if not loc_name:
        return is_open, dash.no_update

    matching_rows = df[df["Jurisdiction"] == loc_name]
    if matching_rows.empty:
        return is_open, dash.no_update

    loc_data = matching_rows.iloc[0]
    return True, build_offcanvas_content(loc_data)


def is_debug_enabled() -> bool:
    return os.getenv("DASH_DEBUG", "").strip().lower() in {"true", "1"}


if __name__ == "__main__":
    app.run(debug=is_debug_enabled())
