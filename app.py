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
    
