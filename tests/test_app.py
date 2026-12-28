import json
from contextvars import copy_context

import pandas as pd
from dash._callback_context import context_value
from dash._utils import AttributeDict

import app as gbi_app


def _serialize_component(component):
    """Recursively convert Dash components to JSON-serializable dicts/lists/primitives."""
    if hasattr(component, "to_plotly_json"):
        return _serialize_component(component.to_plotly_json())
    if isinstance(component, dict):
        return {k: _serialize_component(v) for k, v in component.items()}
    if isinstance(component, (list, tuple)):
        return [_serialize_component(v) for v in component]
    return component


def _extract_text(component):
    return json.dumps(_serialize_component(component), ensure_ascii=False)


def _find_anchors(component):
    anchors = []
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("type") == "A" and node.get("namespace") == "dash_html_components":
                anchors.append(node.get("props", {}))
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return anchors


def _find_component_by_id(component, target_id):
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("props", {}).get("id") == target_id:
                return node
            for v in node.values():
                found = _walk(v)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _walk(item)
                if found is not None:
                    return found
        return None

    return _walk(data)


def _run_with_triggered(prop_id, func, *args):
    def _runner():
        context_value.set(AttributeDict(triggered_inputs=[{"prop_id": prop_id, "value": None}]))
        return func(*args)

    ctx = copy_context()
    return ctx.run(_runner)


def test_url_validation_and_nan_guards():
    assert gbi_app._is_safe_http_url("https://example.org/report.pdf") is True
    assert gbi_app._is_safe_http_url("http://example.org") is True
    assert gbi_app._is_safe_http_url("javascript:alert(1)") is False
    assert gbi_app._is_safe_http_url("ftp://example.org/file") is False
    assert gbi_app._is_safe_http_url("data:text/html,<script>alert(1)</script>") is False
    assert gbi_app._is_safe_http_url("") is False
    assert gbi_app._is_safe_http_url(None) is False
    assert gbi_app._is_safe_http_url(float("nan")) is False


def test_offcanvas_renders_all_seven_intelligence_fields_across_all_40_records():
    playbook_rendered = 0
    eval_rendered = 0
    link_rendered = 0

    for _, row in gbi_app.df.iterrows():
        content = gbi_app.build_offcanvas_content(row)
        serialized = _extract_text(content)

        # Always present on all 40 records
        assert str(row["Disbursement_Monthly"]) in serialized
        assert str(row["Need_Math"]) in serialized
        assert str(row["Viability_Math"]) in serialized

        # Conditional Deployment_Playbook (18 records)
        if pd.notna(row["Deployment_Playbook"]):
            assert "Deployment Playbook" in serialized
            assert str(row["Deployment_Playbook"]) in serialized
            playbook_rendered += 1
        else:
            assert "Deployment Playbook" not in serialized

        # Conditional Evaluation section (20 records)
        if pd.notna(row["Effectiveness_Score"]):
            assert "Impact & Evaluation Outcomes" in serialized
            expected_score = gbi_app._format_score(row["Effectiveness_Score"])
            assert f"Effectiveness Score: {expected_score}/100" in serialized
            assert str(row["Eval_Summary"]) in serialized
            eval_rendered += 1

            anchors = _find_anchors(content)
            assert len(anchors) == 1
            assert anchors[0]["href"] == str(row["Eval_Link"]).strip()
            assert anchors[0]["target"] == "_blank"
            assert anchors[0]["rel"] == "noopener noreferrer"
            link_rendered += 1
        else:
            assert "Impact & Evaluation Outcomes" not in serialized
            assert _find_anchors(content) == []

    assert playbook_rendered == 18
    assert eval_rendered == 20
    assert link_rendered == 20


def test_offcanvas_rejects_unsafe_eval_link():
    row = gbi_app.df[gbi_app.df["Eval_Link"].notna()].iloc[0].copy()
    row["Eval_Link"] = "javascript:alert('xss')"
    content = gbi_app.build_offcanvas_content(row)
    assert _find_anchors(content) == []


def test_datatable_layout_has_csv_export_and_required_columns():
    table = _find_component_by_id(gbi_app.app.layout, "datatable-interactivity")
    assert table is not None
    props = table["props"]
    assert props["export_format"] == "csv"
    col_ids = [c["id"] for c in props["columns"]]
    assert "Disbursement_Monthly" in col_ids
    assert "Opportunity_Score" in col_ids
    assert len(props["data"]) == 40
    assert all("id" in r for r in props["data"])


def test_datatable_syncs_with_sidebar_and_donut_filters():
    records, page = gbi_app.update_directory_table(
        ["Active Pilot"], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    assert page == 0
    assert len(records) == 15
    assert all(r["Status"] == "Active Pilot" for r in records)

    # Donut slice override
    donut_records, _ = gbi_app.update_directory_table(
        gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, "Public ARPA"
    )
    assert len(donut_records) == 10
    assert all(r["Funding_Category"] == "Public ARPA" for r in donut_records)


def test_display_click_data_supports_map_matrix_and_datatable():
    target = "Tacoma, WA (GRIT 1.0 & 2.0)"

    # Map click
    is_open, content = _run_with_triggered(
        "gbi-map.clickData",
        gbi_app.display_click_data,
        {"points": [{"hovertext": target}]},
        None,
        None,
        False,
        None,
        None,
        0,
        15,
    )
    assert is_open is True
    assert target in _extract_text(content)
    assert "https://www.uwpc.org/grit" in _extract_text(content)

    # Risk matrix click
    is_open, content = _run_with_triggered(
        "risk-matrix.clickData",
        gbi_app.display_click_data,
        None,
        {"points": [{"customdata": [target, 110]}]},
        None,
        False,
        None,
        None,
        0,
        15,
    )
    assert is_open is True
    assert target in _extract_text(content)

    # DataTable click via row_id
    is_open, content = _run_with_triggered(
        "datatable-interactivity.active_cell",
        gbi_app.display_click_data,
        None,
        None,
        {"row": 1, "column": 0, "row_id": target},
        False,
        gbi_app.build_table_records(gbi_app.df),
        gbi_app.build_table_records(gbi_app.df),
        0,
        15,
    )
    assert is_open is True
    assert target in _extract_text(content)


def test_reset_all_filters_and_donut_sync():
    metric, statuses, demos, funding, click_data = gbi_app.reset_all_filters(1)
    assert metric == gbi_app.DEFAULT_METRIC
    assert statuses == gbi_app.ALL_STATUSES
    assert demos == []
    assert funding == []
    assert click_data is None

    # Tab 2 reset button triggers the same full reset
    metric2, statuses2, demos2, funding2, click_data2 = gbi_app.reset_all_filters(None, 1)
    assert metric2 == gbi_app.DEFAULT_METRIC
    assert statuses2 == gbi_app.ALL_STATUSES
    assert demos2 == []
    assert funding2 == []
    assert click_data2 is None

    # Donut click syncs directly into funding-filter
    updated_funding = gbi_app.sync_funding_from_donut(
        {"points": [{"label": "Public ARPA"}]},
        [],
    )
    assert updated_funding == ["Public ARPA"]

    # Clicking the same slice again is a no-op
    assert (
        gbi_app.sync_funding_from_donut(
            {"points": [{"label": "Public ARPA"}]},
            ["Public ARPA"],
        )
        is dash.no_update
    )

    # Cleared clickData is a no-op
    assert gbi_app.sync_funding_from_donut(None, ["Public ARPA"]) is dash.no_update


def test_map_dynamic_tooltips_and_risk_matrix_cohort_size():
    for metric, expected_label, expected_custom_idx in [
        ("Need_Index", "Structural Need Index", "customdata[3]"),
        ("Viability_Score", "Launch Viability Score", "customdata[4]"),
        ("Opportunity_Score", "Opportunity Score", "customdata[2]"),
        ("Cohort_Size", "Program Scale (Cohort Size)", "customdata[1]"),
    ]:
        fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
            metric, gbi_app.ALL_STATUSES, [], [], None
        fig_map, _fig_donut, fig_matrix = gbi_app.update_dashboards(
            metric, gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
        )
        map_hover = fig_map.data[0].hovertemplate
        assert expected_label in map_hover
        assert expected_custom_idx in map_hover
        assert "Status: %{customdata[0]}" in map_hover
        assert "%{customdata[1]:,}" in map_hover
        assert "Opportunity Score:" in map_hover
        # All 5 fields passed in map customdata: Status, Cohort_Size, Opportunity_Score, Need_Index, Viability_Score
        assert len(fig_map.data[0].customdata[0]) == 5

        # Risk matrix must use true Cohort_Size, Status, and Opportunity_Score in customdata and never %{marker.size}
        for trace in fig_matrix.data:
            assert "%{marker.size}" not in trace.hovertemplate
            assert "%{customdata[1]:,}" in trace.hovertemplate
            assert "Status: %{customdata[2]}" in trace.hovertemplate
            assert "Opportunity Score: %{customdata[3]}" in trace.hovertemplate
            for jurisdiction, cohort_val, status_val, opp_val in trace.customdata:
                row = gbi_app.df.loc[gbi_app.df["Jurisdiction"] == jurisdiction].iloc[0]
                assert int(cohort_val) == int(row["Cohort_Size"])
                assert status_val == row["Status"]
                assert float(opp_val) == float(row["Opportunity_Score"])


def test_initial_sidebar_controls_clean_placeholders_and_no_leading_spaces():
    demo_filter = _find_component_by_id(gbi_app.app.layout, "demo-filter")
    funding_filter = _find_component_by_id(gbi_app.app.layout, "funding-filter")
    metric_toggle = _find_component_by_id(gbi_app.app.layout, "metric-toggle")
    status_filter = _find_component_by_id(gbi_app.app.layout, "status-filter")
    reset_btn = _find_component_by_id(gbi_app.app.layout, "reset-chart-btn")

    assert demo_filter["props"]["value"] == []
    assert "All" in demo_filter["props"]["placeholder"]
    assert funding_filter["props"]["value"] == []
    assert "All" in funding_filter["props"]["placeholder"]
    assert reset_btn["props"]["children"] == "Reset All Filters"

    # Empty demo/funding selections return all 40 programs
    all_df = gbi_app.filter_dataframe(gbi_app.ALL_STATUSES, [], [])
    assert len(all_df) == 40

    # Zero leading whitespace in dropdown and checklist labels
    for opt in metric_toggle["props"]["options"]:
        assert opt["label"] == opt["label"].lstrip(), f"Leading space in {opt['label']!r}"
    for opt in status_filter["props"]["options"]:
        assert opt["label"] == opt["label"].lstrip(), f"Leading space in {opt['label']!r}"


def test_tab1_and_tab2_active_filter_indicators():
    tab1_badge = _find_component_by_id(gbi_app.app.layout, "tab1-active-filter-badge")
    tab2_banner = _find_component_by_id(gbi_app.app.layout, "tab2-active-filter-banner")
    tab2_reset = _find_component_by_id(gbi_app.app.layout, "tab2-reset-filters-btn")
    assert tab1_badge is not None
    assert tab2_banner is not None
    assert tab2_reset is not None

    (
        _kpis,
        sidebar_text,
        sidebar_color,
        tab1_text,
        tab1_color,
        tab2_summary,
        tab2_color,
    ) = gbi_app.update_kpi_and_badges_callback(
        ["Active Pilot"], ["Families / ALICE"], ["Public ARPA"]
    )
    assert sidebar_text == tab1_text
    assert sidebar_color == tab1_color == "primary"
    assert "Status: Active Pilot" in sidebar_text
    assert "Demographic: Families / ALICE" in sidebar_text
    assert "Funding: Public ARPA" in sidebar_text

    tab2_text = _extract_text(tab2_summary)
    assert "Status: Active Pilot" in tab2_text
    assert "Demographic: Families / ALICE" in tab2_text
    assert "Funding: Public ARPA" in tab2_text
    assert tab2_color == "light"


def test_plain_language_acronyms_tooltips_and_glossary():
    layout_text = _extract_text(gbi_app.app.layout)
    assert "Guaranteed Basic Income" in layout_text
    assert "American Rescue Plan Act" in layout_text
    assert "Universal Basic Income" in layout_text

    glossary_collapse = _find_component_by_id(gbi_app.app.layout, "policy-glossary-collapse")
    assert glossary_collapse is not None
    glossary_text = _extract_text(glossary_collapse)
    for acronym in ("GBI", "UBI", "ARPA", "ALICE", "CGIR", "TANF", "RFP", "RCT"):
        assert acronym in glossary_text, f"Missing glossary entry for {acronym}"

    assert gbi_app.toggle_policy_glossary(1, False) is True
    assert gbi_app.toggle_policy_glossary(2, True) is False


def test_empty_states_on_all_charts_and_kpis():
    fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
        "Opportunity_Score", [], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    for fig in (fig_map, fig_donut, fig_matrix):
        assert len(fig.layout.annotations) == 1
        assert "No programs match" in fig.layout.annotations[0].text

    fig_intake, fig_disb = gbi_app.render_vendor_charts(
        "tab-market", [], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    for fig in (fig_intake, fig_disb):
        assert len(fig.layout.annotations) == 1
        assert "No verified" in fig.layout.annotations[0].text

    kpi_cards, badge_text, badge_color = gbi_app.update_kpi_and_badge(
        [], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    kpi_text = _extract_text(kpi_cards)
    assert "0 / 40 programs" in badge_text
    assert badge_color == "primary"
    assert "N/A" in kpi_text
    assert "0 evaluated pilots in view" in kpi_text


def test_vendor_charts_exclude_unknown_and_pending_rfp():
    fig_intake, fig_disb = gbi_app.render_vendor_charts(
        "tab-market", gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    intake_partners = {y for trace in fig_intake.data for y in trace.y}
    disb_partners = {y for trace in fig_disb.data for y in trace.y}

    assert "Unknown" not in intake_partners
    assert "Pending RFP" not in intake_partners
    assert "AidKit" in intake_partners

    assert "Unknown" not in disb_partners
    assert "Pending RFP" not in disb_partners
    assert "Usio" in disb_partners
    assert "UpTogether" in disb_partners


def test_kpi_strip_and_active_filter_badge_values():
    kpi_cards, badge_text, badge_color = gbi_app.update_kpi_and_badge(
        gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    kpi_text = _extract_text(kpi_cards)
    assert "No active filters" in badge_text
    assert badge_color == "secondary"
    assert "of 40 total pilots" in kpi_text
    assert f"{int(gbi_app.df['Cohort_Size'].sum()):,}" in kpi_text
    assert f"{gbi_app.df['Opportunity_Score'].mean():.1f} / 100" in kpi_text
    assert f"{gbi_app.df['Effectiveness_Score'].dropna().mean():.1f} / 100" in kpi_text
    assert "across 20 evaluated pilots" in kpi_text
