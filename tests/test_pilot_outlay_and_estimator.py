"""Unit tests for derived pilot outlay metrics, 6th KPI card, comparison exports, and budget estimator."""

from __future__ import annotations

import json

import pandas as pd
import pytest

import app as gbi_app


def _serialize_component(component):
    if hasattr(component, "to_plotly_json"):
        return _serialize_component(component.to_plotly_json())
    if isinstance(component, dict):
        return {k: _serialize_component(v) for k, v in component.items()}
    if isinstance(component, (list, tuple)):
        return [_serialize_component(v) for v in component]
    return component


def _extract_text(component) -> str:
    return json.dumps(_serialize_component(component), ensure_ascii=False)


def _find_component_by_id(component, target_id):
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("props", {}).get("id") == target_id:
                return node
            for value in node.values():
                found = _walk(value)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _walk(item)
                if found is not None:
                    return found
        return None

    return _walk(data)


def test_all_38_priced_pilots_have_derived_outlay_or_run_rate():
    completed_count = 0
    ongoing_count = 0
    halted_count = 0
    tbd_count = 0

    for _, row in gbi_app.df.iterrows():
        metrics = gbi_app.compute_pilot_fiscal_metrics(row)
        if metrics["Is_TBD"]:
            tbd_count += 1
            assert metrics["Direct_Cash_Outlay"] is None
            assert metrics["Annualized_Run_Rate"] is None
            assert metrics["Per_Recipient_Transfer"] is None
            assert "TBD" in metrics["Outlay_Display"]
        elif metrics["Timeline_Category"] == "Completed":
            completed_count += 1
            assert metrics["Duration_Months"] is not None and metrics["Duration_Months"] > 0
            assert metrics["Direct_Cash_Outlay"] is not None and metrics["Direct_Cash_Outlay"] > 0
            assert metrics["Annualized_Run_Rate"] is None
            assert metrics["Outlay_Label"] == "Est. Direct Cash Outlay"
            assert metrics["Per_Recipient_Transfer"] is not None
        elif metrics["Timeline_Category"] == "Ongoing":
            ongoing_count += 1
            assert metrics["Duration_Months"] is None
            assert metrics["Direct_Cash_Outlay"] is None
            assert metrics["Annualized_Run_Rate"] is not None and metrics["Annualized_Run_Rate"] > 0
            assert metrics["Outlay_Label"] == "Annualized Run-Rate"
            assert "/yr" in metrics["Outlay_Display"]
            assert "/yr" in metrics["Per_Recipient_Display"]
        elif metrics["Timeline_Category"] == "Halted":
            halted_count += 1
            assert metrics["Direct_Cash_Outlay"] is None
            assert metrics["Annualized_Run_Rate"] is not None and metrics["Annualized_Run_Rate"] > 0
            assert "Halted" in metrics["Outlay_Label"]

    assert completed_count == 20
    assert ongoing_count == 15
    assert halted_count == 3
    assert tbd_count == 2
    assert completed_count + ongoing_count + halted_count == 38


def test_alexandria_arise_and_denver_tiered_fiscal_calculations():
    alexandria = gbi_app.df[gbi_app.df["Jurisdiction"] == "Alexandria, VA (ARISE)"].iloc[0]
    alex_metrics = gbi_app.compute_pilot_fiscal_metrics(alexandria)
    assert alex_metrics["Duration_Months"] == 24
    assert alex_metrics["Direct_Cash_Outlay"] == pytest.approx(2_040_000.0)
    assert alex_metrics["Per_Recipient_Transfer"] == pytest.approx(12_000.0)
    assert alex_metrics["Outlay_Label"] == "Est. Direct Cash Outlay"
    assert alex_metrics["Outlay_Display"] == "$2,040,000"
    assert alex_metrics["Per_Recipient_Display"] == "$12,000"

    denver = gbi_app.df[gbi_app.df["Jurisdiction"] == "Denver, CO (Basic Income Project)"].iloc[0]
    denver_metrics = gbi_app.compute_pilot_fiscal_metrics(denver)
    assert denver_metrics["Is_Tiered"] is True
    assert denver_metrics["Duration_Months"] == 30
    assert denver_metrics["Direct_Cash_Outlay_Min"] == pytest.approx(12_000_000.0)
    assert denver_metrics["Direct_Cash_Outlay_Max"] == pytest.approx(24_000_000.0)
    assert denver_metrics["Outlay_Display"] == "$12,000,000\u2013$24,000,000"
    assert denver_metrics["Per_Recipient_Display"] == "$15,000\u2013$30,000"


def test_kpi_cards_include_sixth_outlay_card_and_handle_all_filter_states():
    full_kpis = gbi_app.compute_tab1_kpis(gbi_app.df)
    assert full_kpis["completed_outlay_count"] == 20
    assert full_kpis["ongoing_annualized_count"] == 15
    assert full_kpis["tbd_outlay_count"] == 2
    assert full_kpis["completed_outlay_total"] > 0
    assert full_kpis["ongoing_annualized_total"] > 0

    full_cards = gbi_app.build_kpi_cards(gbi_app.df)
    assert len(full_cards) == 6
    full_text = _extract_text(full_cards)
    assert "Est. Direct Cash Outlay" in full_text
    assert "20 completed" in full_text
    assert "/yr active" in full_text
    assert "2 TBD" in full_text

    # Active-only filter shows annualized run-rate with /yr rather than mixing or showing $0
    active_df = gbi_app.filter_dataframe(["Active Pilot"], [], [], None)
    active_cards = gbi_app.build_kpi_cards(active_df)
    active_text = _extract_text(active_cards)
    assert "Est. Direct Cash Outlay" in active_text
    assert "/yr" in active_text
    assert "active run-rate" in active_text

    # Target Opportunity only -> N/A with TBD subtitle (no misleading $0)
    target_df = gbi_app.filter_dataframe(["Target Opportunity"], [], [], None)
    target_cards = gbi_app.build_kpi_cards(target_df)
    target_text = _extract_text(target_cards)
    assert "2 TBD" in target_text
    assert "$0" not in target_text

    # Empty filter -> 0-match state without errors
    empty_df = gbi_app.df.iloc[0:0].copy()
    empty_kpis = gbi_app.compute_tab1_kpis(empty_df)
    assert empty_kpis["completed_outlay_total"] == 0.0
    assert empty_kpis["ongoing_annualized_total"] == 0.0
    empty_cards = gbi_app.build_kpi_cards(empty_df)
    assert len(empty_cards) == 6
    empty_text = _extract_text(empty_cards)
    assert "0 priced pilots in view" in empty_text


def test_offcanvas_content_displays_derived_fiscal_metrics_by_status():
    alex_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "Alexandria, VA (ARISE)"].iloc[0]
    alex_text = _extract_text(gbi_app.build_offcanvas_content(alex_row))
    assert "Duration: " in alex_text
    assert "24 months" in alex_text
    assert "Est. Direct Cash Outlay: " in alex_text
    assert "$2,040,000" in alex_text
    assert "Per-Recipient Transfer: " in alex_text
    assert "$12,000" in alex_text

    active_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "King County, WA (GRIT)"].iloc[0]
    active_text = _extract_text(gbi_app.build_offcanvas_content(active_row))
    assert "Ongoing" in active_text
    assert "Annualized Run-Rate: " in active_text
    assert "$660,000/yr" in active_text
    assert "$6,000/yr" in active_text

    durham_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "Durham, NC"].iloc[0]
    durham_text = _extract_text(gbi_app.build_offcanvas_content(durham_row))
    assert "Proposed" in durham_text
    assert "TBD (Model below)" in durham_text


def test_comparison_modal_and_markdown_export_include_fiscal_metrics():
    pinned = [
        "Alexandria, VA (ARISE)",
        "King County, WA (GRIT)",
        "Denver, CO (Basic Income Project)",
        "Durham, NC",
    ]
    modal_body = gbi_app.build_comparison_modal_body(pinned)
    modal_text = _extract_text(modal_body)
    for label in (
        "Duration (Months)",
        "Est. Direct Cash Outlay / Run-Rate",
        "Per-Recipient Transfer",
    ):
        assert label in modal_text
    assert "24 months" in modal_text
    assert "$2,040,000 (Direct Outlay)" in modal_text
    assert "$660,000/yr (Annualized Run-Rate)" in modal_text
    assert "$12,000,000\u2013$24,000,000 (Direct Outlay)" in modal_text
    assert "$12,000" in modal_text
    assert "$6,000/yr" in modal_text
    assert "$15,000\u2013$30,000" in modal_text

    md = gbi_app.build_cited_comparison_markdown(pinned)
    assert (
        "| Duration (Months) | Est. Direct Cash Outlay / Run-Rate | Per-Recipient Transfer |" in md
    )
    assert "24 months" in md
    assert "$2,040,000 (Direct Outlay)" in md
    assert "$660,000/yr (Annualized Run-Rate)" in md
    assert "| Proposed | TBD | TBD |" in md


def test_inline_budget_estimator_layout_defaults_and_live_recalculation():
    # Layout components and accessible labels exist inside dbc.Offcanvas
    assert _find_component_by_id(gbi_app.app.layout, "pilot-budget-estimator") is not None
    for input_id in (
        "budget-est-cohort",
        "budget-est-payment",
        "budget-est-duration",
        "budget-est-overhead",
    ):
        assert _find_component_by_id(gbi_app.app.layout, input_id) is not None
        label = _find_component_by_id(gbi_app.app.layout, f"{input_id}-label")
        assert label is not None
        assert label["props"]["htmlFor"] == input_id
    assert _find_component_by_id(gbi_app.app.layout, "copy-budget-summary-btn") is not None
    assert _find_component_by_id(gbi_app.app.layout, "budget-summary-text-store") is not None

    # Target Opportunity defaults: Durham, NC -> cohort 100, payment 500, duration 24, overhead 12%
    assert gbi_app.sync_budget_estimator_defaults("Durham, NC") == (100, 500, 24, 12)
    assert gbi_app.sync_budget_estimator_defaults("Richmond, VA") == (150, 500, 24, 12)
    assert gbi_app.sync_budget_estimator_defaults("Alexandria, VA (ARISE)") == (170, 500, 24, 12)

    # Live calculation for Durham, NC defaults
    results_div, summary_text, copy_disabled = gbi_app.update_budget_estimator(
        100, 500, 24, 12, "Durham, NC"
    )
    assert copy_disabled is False
    results_text = _extract_text(results_div)
    assert "$1,200,000" in results_text
    assert "$144,000" in results_text
    assert "$1,344,000" in results_text
    assert "$12,000" in results_text
    assert "Closest Peer Pilots by Outlay" in results_text
    assert "Pilot Budget Estimate - Durham, NC" in summary_text
    assert "Total Program Budget: $1,344,000" in summary_text

    # Updating inputs recalculates immediately and finds closest 2 peer pilots
    est = gbi_app.calculate_budget_estimate(170, 500, 24, 10, jurisdiction="Custom City")
    assert est["is_valid"] is True
    assert est["direct_cash_outlay"] == pytest.approx(2_040_000.0)
    assert est["admin_cost"] == pytest.approx(204_000.0)
    assert est["total_program_budget"] == pytest.approx(2_244_000.0)
    assert est["per_recipient_transfer"] == pytest.approx(12_000.0)
    assert len(est["closest_peers"]) == 2
    assert est["closest_peers"][0]["jurisdiction"] == "Alexandria, VA (ARISE)"

    # Invalid / empty input handled gracefully without crashing
    invalid_div, invalid_summary, invalid_disabled = gbi_app.update_budget_estimator(
        None, 500, 24, 12, "Durham, NC"
    )
    assert invalid_disabled is True
    assert invalid_summary == ""
    assert "Enter positive values" in _extract_text(invalid_div)


def test_compute_pilot_fiscal_metrics_fallback_for_partial_rows():
    partial_row = pd.Series(
        {
            "Jurisdiction": "Synthetic Pilot",
            "Status": "Completed",
            "Cohort_Size": 50,
            "Disbursement_Monthly": "$400",
            "Timeline": "Jan 2023 - Dec 2023",
        }
    )
    metrics = gbi_app.compute_pilot_fiscal_metrics(partial_row)
    assert metrics["Duration_Months"] == 12
    assert metrics["Direct_Cash_Outlay"] == pytest.approx(240_000.0)
    assert metrics["Per_Recipient_Transfer"] == pytest.approx(4_800.0)
