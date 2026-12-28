from contextvars import copy_context
import json
import math
import dash
from dash._callback_context import context_value
from dash._utils import AttributeDict
import pandas as pd
import pytest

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
        context_value.set(
            AttributeDict(
                triggered_inputs=[{"prop_id": prop_id, "value": None}]
            )
        )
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
    assert demos == gbi_app.ALL_DEMOS
    assert funding == gbi_app.ALL_FUNDING
    assert click_data is None

    # Donut click sets store
    val = _run_with_triggered(
        "funding-donut.clickData",
        gbi_app.sync_donut_selection,
        {"points": [{"label": "Public ARPA"}]},
        gbi_app.ALL_FUNDING,
        0,
    )
    assert val == "Public ARPA"

    # Reset clears store
    val = _run_with_triggered(
        "reset-chart-btn.n_clicks",
        gbi_app.sync_donut_selection,
        {"points": [{"label": "Public ARPA"}]},
        gbi_app.ALL_FUNDING,
        1,
    )
    assert val is None


def test_map_dynamic_tooltips_and_risk_matrix_cohort_size():
    for metric, expected_label in [
        ("Need_Index", "Structural Need Index"),
        ("Viability_Score", "Launch Viability Score"),
        ("Opportunity_Score", "Opportunity Score"),
        ("Cohort_Size", "Program Scale (Cohort Size)"),
    ]:
        fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
            metric, gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
        )
        map_hover = fig_map.data[0].hovertemplate
        assert expected_label in map_hover
        assert "Status:" in map_hover

        # Risk matrix must use customdata[1] and never %{marker.size}
        for trace in fig_matrix.data:
            assert "%{marker.size}" not in trace.hovertemplate
            assert "%{customdata[1]" in trace.hovertemplate
            # Verify actual dataset Cohort_Size values are passed in customdata[:, 1]
            for jurisdiction, cohort_val in trace.customdata:
                expected_cohort = gbi_app.df.loc[
                    gbi_app.df["Jurisdiction"] == jurisdiction, "Cohort_Size"
                ].iloc[0]
                assert int(cohort_val) == int(expected_cohort)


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


def test_shared_filter_store_and_directory_filter_badge_and_reset():
    assert _find_component_by_id(gbi_app.app.layout, "shared-filter-store") is not None
    assert _find_component_by_id(gbi_app.app.layout, "directory-filter-badge") is not None
    assert _find_component_by_id(gbi_app.app.layout, "directory-reset-btn") is not None

    state = gbi_app.sync_shared_filter_state(
        ["Active Pilot"], ["Maternal Health"], gbi_app.ALL_FUNDING, None
    )
    assert state == {
        "statuses": ["Active Pilot"],
        "demos": ["Maternal Health"],
        "funding": gbi_app.ALL_FUNDING,
        "donut_funding": None,
    }

    records, page, badge_text, badge_color = gbi_app.sync_directory_from_filter_store(state)
    assert page == 0
    assert len(records) > 0
    assert all(
        r["Status"] == "Active Pilot" and r["Demographic"] == "Maternal Health"
        for r in records
    )
    assert "2 active filters" in badge_text
    assert badge_color == "primary"

    # Reset via directory reset button
    metric, statuses, demos, funding, click_data = gbi_app.reset_all_filters(None, 1)
    assert metric == gbi_app.DEFAULT_METRIC
    assert statuses == gbi_app.ALL_STATUSES
    assert demos == gbi_app.ALL_DEMOS
    assert funding == gbi_app.ALL_FUNDING
    assert click_data is None


def test_datatable_includes_timeline_and_effectiveness_score_without_nan():
    table = _find_component_by_id(gbi_app.app.layout, "datatable-interactivity")
    assert table is not None
    props = table["props"]
    col_ids = [c["id"] for c in props["columns"]]
    for expected_col in (
        "Timeline",
        "Disbursement_Monthly",
        "Opportunity_Score",
        "Effectiveness_Score",
    ):
        assert expected_col in col_ids
    assert props["export_format"] == "csv"
    assert props["style_table"]["overflowX"] == "auto"

    for record in props["data"]:
        for key, val in record.items():
            if isinstance(val, float):
                assert not math.isnan(val), f"Found NaN in column {key}"
            assert str(val) != "nan" and str(val) != "NaN"


def test_display_click_data_resolves_from_derived_virtual_data_after_sort_and_filter():
    sorted_records = gbi_app.build_table_records(
        gbi_app.df.sort_values("Jurisdiction", ascending=False)
    )
    # Page 1 (second page) with page_size=2, row=1 -> index 3 in derived_virtual_data
    expected_jurisdiction = sorted_records[3]["Jurisdiction"]

    is_open, content = _run_with_triggered(
        "datatable-interactivity.active_cell",
        gbi_app.display_click_data,
        None,
        None,
        {"row": 1, "column": 0},  # intentionally omit row_id to test derived_virtual_data
        False,
        sorted_records,
        None,
        1,
        2,
    )
    assert is_open is True
    assert expected_jurisdiction in _extract_text(content)


def test_offcanvas_specific_jurisdictions_and_collapsed_methodology_accordion():
    # Completed program: Stockton, CA (SEED)
    stockton_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "Stockton, CA (SEED)"].iloc[0]
    stockton_content = gbi_app.build_offcanvas_content(stockton_row)
    stockton_text = _extract_text(stockton_content)

    assert str(stockton_row["Disbursement_Monthly"]) in stockton_text
    assert str(stockton_row["Need_Math"]) in stockton_text
    assert str(stockton_row["Viability_Math"]) in stockton_text
    assert f"Effectiveness Score: {gbi_app._format_score(stockton_row['Effectiveness_Score'])}/100" in stockton_text
    assert str(stockton_row["Eval_Summary"]) in stockton_text
    assert "Deployment Playbook" not in stockton_text
    stockton_anchors = _find_anchors(stockton_content)
    assert len(stockton_anchors) == 1
    assert stockton_anchors[0]["href"] == str(stockton_row["Eval_Link"]).strip()

    # Collapsed methodology accordion
    accordion = _find_component_by_id(stockton_content, "methodology-accordion")
    assert accordion is not None
    assert accordion["props"]["start_collapsed"] is True
    assert "Methodology & Framework Rationale" in _extract_text(accordion)

    # Active pilot: King County, WA (GRIT)
    king_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "King County, WA (GRIT)"].iloc[0]
    king_content = gbi_app.build_offcanvas_content(king_row)
    king_text = _extract_text(king_content)

    assert "Deployment Playbook" in king_text
    assert str(king_row["Deployment_Playbook"]) in king_text
    assert "Impact & Evaluation Outcomes" not in king_text
    assert _find_anchors(king_content) == []


def test_tab2_partner_layer_selector_switches_intake_and_disbursement():
    selector = _find_component_by_id(gbi_app.app.layout, "partner-layer-selector")
    assert selector is not None
    option_values = [opt["value"] for opt in selector["props"]["options"]]
    assert option_values == ["Intake_Partner", "Disbursement_Partner"]

    arpa_filter_state = {
        "statuses": gbi_app.ALL_STATUSES,
        "demos": gbi_app.ALL_DEMOS,
        "funding": ["Public ARPA"],
        "donut_funding": None,
    }

    fig_intake, header_in, subtitle_in, status_in, alert_in = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", arpa_filter_state
    )
    assert "Intake" in fig_intake.layout.title.text
    assert fig_intake.layout.yaxis.title.text == "Intake Partner"
    assert "Intake" in _extract_text(header_in)
    assert alert_in == ""
    intake_partners = {y for trace in fig_intake.data for y in trace.y}
    assert "Unknown" not in intake_partners
    assert "Pending RFP" not in intake_partners
    assert len(intake_partners) > 0

    fig_disb, header_disb, subtitle_disb, status_disb, alert_disb = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", arpa_filter_state
    )
    assert "Disbursement" in fig_disb.layout.title.text
    assert fig_disb.layout.yaxis.title.text == "Disbursement Partner"
    assert "Disbursement" in _extract_text(header_disb)
    assert subtitle_disb != subtitle_in
    assert alert_disb == ""
    disb_partners = {y for trace in fig_disb.data for y in trace.y}
    assert "Unknown" not in disb_partners
    assert "Pending RFP" not in disb_partners
    assert len(disb_partners) > 0

