"""Tests for layout component ID uniqueness, callback bindings, and Tab 2 partner toggle."""

from __future__ import annotations

import json
from collections import Counter

import pandas as pd

import app as gbi_app


def _serialize_component(component):
    if hasattr(component, "to_plotly_json"):
        return _serialize_component(component.to_plotly_json())
    if isinstance(component, dict):
        return {k: _serialize_component(v) for k, v in component.items()}
    if isinstance(component, (list, tuple)):
        return [_serialize_component(v) for v in component]
    return component


def _collect_layout_ids(component) -> list[str]:
    """Walk a Dash component tree and collect all string component IDs in order."""
    serialized = _serialize_component(component)
    ids: list[str] = []

    def _walk(node):
        if isinstance(node, dict):
            props = node.get("props")
            if isinstance(props, dict):
                comp_id = props.get("id")
                if isinstance(comp_id, str):
                    ids.append(comp_id)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(serialized)
    return ids


def _extract_text(component) -> str:
    return json.dumps(_serialize_component(component), ensure_ascii=False)


def test_layout_has_unique_component_ids_and_expected_tab1_tab2_controls():
    ids = _collect_layout_ids(gbi_app.app.layout)
    counts = Counter(ids)
    duplicates = {comp_id: count for comp_id, count in counts.items() if count > 1}
    assert duplicates == {}, f"Duplicate component IDs found in app.layout: {duplicates}"

    assert counts["reset-chart-btn"] == 1
    assert counts["open-details-btn"] == 1
    assert counts["jurisdiction-search"] == 1
    assert counts["partner-layer-selector"] == 1
    assert counts["vendor-bar-chart"] == 1
    assert counts["vendor-summary"] == 1
    assert counts["vendor-table"] == 1

    assert counts.get("program-selector", 0) == 0
    assert counts.get("disbursement-bar-chart", 0) == 0
    assert counts.get("disbursement-summary", 0) == 0
    assert counts.get("disbursement-table", 0) == 0


def test_tab1_and_tab2_interactive_controls_bind_to_registered_callbacks():
    layout_ids = set(_collect_layout_ids(gbi_app.app.layout))

    bound_input_ids: set[str] = set()
    bound_output_ids: set[str] = set()
    for meta in gbi_app.app.callback_map.values():
        for inp in meta.get("inputs", []):
            if isinstance(inp.get("id"), str) and not inp["id"].startswith("{"):
                bound_input_ids.add(inp["id"])
        raw_outputs = meta.get("output")
        outputs = raw_outputs if isinstance(raw_outputs, list) else [raw_outputs]
        for out in outputs:
            comp_id = getattr(out, "component_id", None)
            if isinstance(comp_id, str):
                bound_output_ids.add(comp_id)

    missing_inputs = bound_input_ids - layout_ids
    missing_outputs = bound_output_ids - layout_ids
    assert missing_inputs == set(), f"Callback inputs missing from app.layout: {missing_inputs}"
    assert missing_outputs == set(), f"Callback outputs missing from app.layout: {missing_outputs}"

    expected_controls = {
        # Tab 1 interactive controls
        "jurisdiction-search",
        "open-details-btn",
        "metric-toggle",
        "status-filter",
        "demo-filter",
        "funding-filter",
        "reset-chart-btn",
        "policy-glossary-toggle",
        # Tab 2 interactive controls
        "tab2-reset-filters-btn",
        "partner-layer-selector",
    }
    unbound_controls = expected_controls - bound_input_ids
    assert unbound_controls == set(), (
        f"Interactive controls not bound to any registered callback: {unbound_controls}"
    )


def test_partner_layer_selector_updates_chart_header_subtitle_and_a11y_summary():
    default_filter_state = {
        "statuses": gbi_app.ALL_STATUSES,
        "demos": [],
        "funding": [],
        "donut_funding": None,
    }

    fig_in, header_in, subtitle_in, status_in, alert_in = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", default_filter_state
    )
    summary_in, table_in = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Intake_Partner", default_filter_state
    )

    fig_disb, header_disb, subtitle_disb, status_disb, alert_disb = (
        gbi_app._render_vendor_chart_callback(
            "tab-market", "Disbursement_Partner", default_filter_state
        )
    )
    summary_disb, table_disb = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Disbursement_Partner", default_filter_state
    )

    assert "Intake" in fig_in.layout.title.text
    assert fig_in.layout.yaxis.title.text == "Intake Partner"
    assert "Intake" in _extract_text(header_in)
    assert "Disbursement" in _extract_text(header_disb)
    assert subtitle_disb != subtitle_in
    assert "Disbursement" in fig_disb.layout.title.text
    assert fig_disb.layout.yaxis.title.text == "Disbursement Partner"
    assert status_in != "" and alert_in == ""
    assert status_disb != "" and alert_disb == ""

    assert "Intake Partner" in _extract_text(summary_in)
    assert "Intake Partner" in _extract_text(table_in)
    assert "Disbursement Partner" in _extract_text(summary_disb)
    assert "Disbursement Partner" in _extract_text(table_disb)


def test_build_partner_bar_chart_empty_states_reference_reset_all_filters():
    empty_df = gbi_app.df.iloc[0:0].copy()
    fig_empty = gbi_app.build_partner_bar_chart(
        empty_df,
        column="Intake_Partner",
        title="Verified Market Share",
        partner_label="Intake Partner",
    )
    empty_text = fig_empty.layout.annotations[0].text
    assert "Reset All Filters" in empty_text
    assert "Reset Chart Filter" not in empty_text

    unknown_only_df = pd.DataFrame(
        {"Intake_Partner": ["Unknown", "Pending RFP"], "Disbursement_Partner": ["Unknown", ""]}
    )
    fig_unknown = gbi_app.build_partner_bar_chart(
        unknown_only_df,
        column="Disbursement_Partner",
        title="Verified Market Share",
        partner_label="Disbursement Partner",
    )
    unknown_text = fig_unknown.layout.annotations[0].text
    assert "Reset All Filters" in unknown_text
    assert "Reset Chart Filter" not in unknown_text


def test_root_route_serves_http_200_without_duplicate_id_error():
    client = gbi_app.app.server.test_client()
    response = client.get("/")
    assert response.status_code == 200
