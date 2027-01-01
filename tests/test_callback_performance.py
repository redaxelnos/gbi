"""Regression tests for hidden-tab callback gating, single-pass filtering,
metric-toggle isolation, and single-wave funding-donut filtering.
"""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import dash
import dash_bootstrap_components as dbc
import pytest
from dash import html
from dash.exceptions import PreventUpdate

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

gbi_app = importlib.import_module("app")


# ---------------------------------------------------------------------------
# 1. Hidden-tab callback gating
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inactive_tab", ["tab-1", "tab-2", None])
def test_tab2_callbacks_gate_when_inactive(inactive_tab):
    filter_state = gbi_app.sync_shared_filter_state(
        gbi_app.ALL_STATUSES,
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
    )
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        vendor_out = gbi_app._render_vendor_chart_callback(
            inactive_tab,
            "Intake_Partner",
            filter_state,
        )
        a11y_out = gbi_app._update_vendor_a11y_summary_callback(
            inactive_tab,
            "Intake_Partner",
            filter_state,
        )

    assert vendor_out == (dash.no_update,) * 5
    assert a11y_out == (dash.no_update,) * 2
    assert spy.call_count == 0


@pytest.mark.parametrize("inactive_tab", ["tab-1", "tab-market", None])
def test_tab3_directory_callback_gates_when_inactive(inactive_tab):
    filter_state = gbi_app.sync_shared_filter_state(
        ["Active Pilot"], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        result = gbi_app.sync_directory_from_filter_store(filter_state, active_tab=inactive_tab)

    assert result == (dash.no_update,) * 4
    assert spy.call_count == 0


@pytest.mark.parametrize("inactive_tab", ["tab-market", "tab-2"])
def test_tab1_callbacks_gate_when_inactive(inactive_tab):
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        dash_out = gbi_app._update_dashboards_callback(
            gbi_app.DEFAULT_METRIC,
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            0,
            inactive_tab,
        )
        a11y_out = gbi_app.update_dashboard_a11y_summaries(
            gbi_app.DEFAULT_METRIC,
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            None,
            inactive_tab,
        )

    assert dash_out == (dash.no_update,) * 6
    assert a11y_out == (dash.no_update,) * 6
    assert spy.call_count == 0


def test_switching_active_tab_renders_fresh_outputs_for_each_tab():
    statuses = ["Active Pilot"]
    demos = gbi_app.ALL_DEMOS
    funding = gbi_app.ALL_FUNDING
    expected_df = gbi_app.filter_dataframe(statuses, demos, funding, None)

    # Switch to Tab 1
    fig_map, fig_donut, fig_matrix, search_opts, status_msg, alert_msg = (
        gbi_app._update_dashboards_callback(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, 0, "tab-1"
        )
    )
    a11y_tab1 = gbi_app.update_dashboard_a11y_summaries(
        gbi_app.DEFAULT_METRIC, statuses, demos, funding, None, "tab-1"
    )
    assert fig_map is not dash.no_update
    assert fig_donut is not dash.no_update
    assert fig_matrix is not dash.no_update
    assert len(search_opts) == len(expected_df)
    assert f"showing {len(expected_df)} programs" in status_msg
    assert alert_msg == ""
    assert isinstance(a11y_tab1[0], html.P)
    assert isinstance(a11y_tab1[1], dbc.Table)

    # Switch to Tab 2
    filter_state = gbi_app.sync_shared_filter_state(statuses, demos, funding, None)
    fig_intake, _, _, vendor_status, vendor_alert = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    fig_disb, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )
    intake_sum, intake_tbl = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    disb_sum, disb_tbl = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )
    assert fig_intake is not dash.no_update
    assert fig_disb is not dash.no_update
    assert vendor_status or vendor_alert
    assert isinstance(intake_sum, html.P)
    assert isinstance(intake_tbl, dbc.Table)
    assert isinstance(disb_sum, html.P)
    assert isinstance(disb_tbl, dbc.Table)

    # Switch to Tab 3
    records, page, badge_text, badge_color = gbi_app.sync_directory_from_filter_store(
        filter_state, active_tab="tab-2"
    )
    assert page == 0
    assert len(records) == len(expected_df)
    assert all(r["Status"] == "Active Pilot" for r in records)
    assert badge_color == "primary"
    assert "active filter" in badge_text


# ---------------------------------------------------------------------------
# 2. Single-pass filtering (no duplicate filter_dataframe calls)
# ---------------------------------------------------------------------------


def test_vendor_and_dashboard_callbacks_filter_dataframe_once_each():
    all_state = gbi_app.sync_shared_filter_state(
        gbi_app.ALL_STATUSES,
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
    )
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        gbi_app._render_vendor_chart_callback(
            "tab-market",
            "Intake_Partner",
            all_state,
        )
    assert spy.call_count == 1

    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        gbi_app._update_dashboards_callback(
            gbi_app.DEFAULT_METRIC,
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            0,
            "tab-1",
        )
    assert spy.call_count == 1


def test_status_filter_toggle_on_tab1_calls_filter_dataframe_at_most_three_times():
    statuses = ["Active Pilot"]
    demos = gbi_app.ALL_DEMOS
    funding = gbi_app.ALL_FUNDING

    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        shared_state = gbi_app.sync_shared_filter_state(statuses, demos, funding, None)
        gbi_app.update_kpi_and_badges_callback(statuses, demos, funding, None)
        gbi_app._update_dashboards_callback(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, 0, "tab-1"
        )
        gbi_app.update_dashboard_a11y_summaries(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, None, "tab-1"
        )
        vendor_out = gbi_app._render_vendor_chart_callback("tab-1", "Intake_Partner", shared_state)
        vendor_a11y = gbi_app._update_vendor_a11y_summary_callback(
            "tab-1", "Intake_Partner", shared_state
        )
        dir_out = gbi_app.sync_directory_from_filter_store(shared_state, active_tab="tab-1")

    assert vendor_out == (dash.no_update,) * 5
    assert vendor_a11y == (dash.no_update,) * 2
    assert dir_out == (dash.no_update,) * 4
    assert spy.call_count <= 3


# ---------------------------------------------------------------------------
# 3. Metric-toggle isolation
# ---------------------------------------------------------------------------


def test_metric_toggle_only_updates_map_and_map_a11y_outputs():
    fake_ctx = type("Ctx", (), {"triggered_id": "metric-toggle"})()

    with (
        patch.object(gbi_app, "ctx", fake_ctx),
        patch.object(gbi_app, "compute_tab1_kpis", wraps=gbi_app.compute_tab1_kpis) as kpi_spy,
        patch.object(
            gbi_app, "_build_donut_figure", wraps=gbi_app._build_donut_figure
        ) as donut_spy,
        patch.object(
            gbi_app, "_build_risk_matrix_figure", wraps=gbi_app._build_risk_matrix_figure
        ) as matrix_spy,
    ):
        fig_map, fig_donut, fig_matrix, search_opts, status_msg, alert_msg = (
            gbi_app._update_dashboards_callback(
                "Need_Index",
                gbi_app.ALL_STATUSES,
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                0,
                "tab-1",
            )
        )
        (
            map_summary,
            map_table,
            donut_summary,
            donut_table,
            matrix_summary,
            matrix_table,
        ) = gbi_app.update_dashboard_a11y_summaries(
            "Need_Index",
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            None,
            "tab-1",
        )

    assert fig_map is not dash.no_update
    assert fig_donut is dash.no_update
    assert fig_matrix is dash.no_update
    assert search_opts is dash.no_update
    assert "Structural Need Index" in status_msg
    assert alert_msg == ""

    assert isinstance(map_summary, html.P)
    assert "Structural Need Index" in str(map_summary)
    assert isinstance(map_table, dbc.Table)
    assert donut_summary is dash.no_update
    assert donut_table is dash.no_update
    assert matrix_summary is dash.no_update
    assert matrix_table is dash.no_update

    assert kpi_spy.call_count == 0
    assert donut_spy.call_count == 0
    assert matrix_spy.call_count == 0


# ---------------------------------------------------------------------------
# 4. Single-wave funding-donut click routing
# ---------------------------------------------------------------------------


def test_funding_donut_click_routes_exclusively_through_sync_funding_from_donut():
    donut_click_callbacks = []
    donut_store_writers = []

    for output_key, meta in gbi_app.app.callback_map.items():
        input_pairs = {(inp["id"], inp["property"]) for inp in meta.get("inputs", [])}
        if ("funding-donut", "clickData") in input_pairs:
            donut_click_callbacks.append(output_key)
        if "donut-funding-store.data" in output_key:
            donut_store_writers.append(output_key)

    # Only sync_funding_from_donut listens to funding-donut.clickData
    assert len(donut_click_callbacks) == 1
    assert "funding-filter.value" in donut_click_callbacks[0]

    # No conflicting writer callback resets donut-funding-store.data in a second wave
    assert donut_store_writers == []

    # _update_dashboards_callback does not listen to funding-donut.clickData and does listen to tabs.active_tab
    dash_key = next(
        key
        for key in gbi_app.app.callback_map
        if "gbi-map.figure" in key and "funding-donut.figure" in key
    )
    dash_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[dash_key]["inputs"]
    }
    assert ("funding-donut", "clickData") not in dash_inputs
    assert ("tabs", "active_tab") in dash_inputs
    assert ("funding-filter", "value") in dash_inputs

    # sync_directory_from_filter_store listens to tabs.active_tab
    dir_key = next(key for key in gbi_app.app.callback_map if "datatable-interactivity.data" in key)
    dir_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[dir_key]["inputs"]
    }
    assert ("tabs", "active_tab") in dir_inputs

    # Clicking a donut slice updates funding-filter.value once
    updated = gbi_app.sync_funding_from_donut({"points": [{"label": "Public ARPA"}]}, [])
    assert updated == ["Public ARPA"]
    assert (
        gbi_app.sync_funding_from_donut({"points": [{"label": "Public ARPA"}]}, updated)
        is dash.no_update
    )


# ---------------------------------------------------------------------------
# 5. Tab 1 sub-view visibility guards (outcomes, timeline, map) & outcomes dedup
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("inactive_tab", ["tab-market", "tab-2", None])
def test_outcomes_and_timeline_callbacks_gate_when_tab_inactive(inactive_tab):
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        with pytest.raises(PreventUpdate):
            gbi_app.update_outcomes_synthesis_callback(
                gbi_app.ALL_STATUSES,
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                None,
                active_tab=inactive_tab,
                primary_view="outcomes",
            )
        with pytest.raises(PreventUpdate):
            gbi_app.update_pilot_timeline_callback(
                gbi_app.ALL_STATUSES,
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                None,
                active_tab=inactive_tab,
                primary_view="timeline",
            )

    assert spy.call_count == 0


def test_tab1_map_view_gates_outcomes_and_timeline_callbacks():
    with patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as spy:
        with pytest.raises(PreventUpdate):
            gbi_app.update_outcomes_synthesis_callback(
                ["Completed"],
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                None,
                active_tab="tab-1",
                primary_view="map",
            )
        with pytest.raises(PreventUpdate):
            gbi_app.update_pilot_timeline_callback(
                ["Completed"],
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                None,
                active_tab="tab-1",
                primary_view="map",
            )

    assert spy.call_count == 0


@pytest.mark.parametrize("hidden_map_view", ["timeline", "outcomes"])
def test_non_map_primary_view_skips_map_builders_but_updates_donut_and_matrix(hidden_map_view):
    statuses = ["Completed"]
    expected_df = gbi_app.filter_dataframe(statuses, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None)

    with (
        patch.object(gbi_app, "_build_map_figure", wraps=gbi_app._build_map_figure) as map_fig_spy,
        patch.object(
            gbi_app, "_build_map_a11y_summary", wraps=gbi_app._build_map_a11y_summary
        ) as map_a11y_spy,
    ):
        fig_map, fig_donut, fig_matrix, search_opts, status_msg, alert_msg = (
            gbi_app._update_dashboards_callback(
                gbi_app.DEFAULT_METRIC,
                statuses,
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                0,
                "tab-1",
                primary_view=hidden_map_view,
            )
        )
        (
            map_summary,
            map_table,
            donut_summary,
            donut_table,
            matrix_summary,
            matrix_table,
        ) = gbi_app.update_dashboard_a11y_summaries(
            gbi_app.DEFAULT_METRIC,
            statuses,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            None,
            "tab-1",
            primary_view=hidden_map_view,
        )

    assert map_fig_spy.call_count == 0
    assert map_a11y_spy.call_count == 0

    assert fig_map is dash.no_update
    assert fig_donut is not dash.no_update
    assert fig_matrix is not dash.no_update
    assert len(search_opts) == len(expected_df)
    assert f"showing {len(expected_df)} programs" in status_msg
    assert alert_msg == ""

    assert map_summary is dash.no_update
    assert map_table is dash.no_update
    assert isinstance(donut_summary, html.P)
    assert isinstance(donut_table, dbc.Table)
    assert isinstance(matrix_summary, html.P)
    assert isinstance(matrix_table, dbc.Table)


def test_switching_primary_view_refreshes_newly_visible_view_and_isolates_map_return():
    statuses = ["Completed"]
    demos = gbi_app.ALL_DEMOS
    funding = gbi_app.ALL_FUNDING
    expected_df = gbi_app.filter_dataframe(statuses, demos, funding, None)
    fake_toggle_ctx = type("Ctx", (), {"triggered_id": "primary-view-toggle"})()

    # Switching away from map skips all work in dashboard and a11y callbacks
    with (
        patch.object(gbi_app, "ctx", fake_toggle_ctx),
        patch.object(gbi_app, "filter_dataframe", wraps=gbi_app.filter_dataframe) as filter_spy,
    ):
        dash_away = gbi_app._update_dashboards_callback(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, 0, "tab-1", primary_view="timeline"
        )
        a11y_away = gbi_app.update_dashboard_a11y_summaries(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, None, "tab-1", primary_view="timeline"
        )
    assert dash_away == (dash.no_update,) * 6
    assert a11y_away == (dash.no_update,) * 6
    assert filter_spy.call_count == 0

    # Switching to timeline renders fresh timeline outputs while outcomes stays gated
    fig_timeline, timeline_summary, timeline_table = gbi_app.update_pilot_timeline_callback(
        statuses, demos, funding, None, active_tab="tab-1", primary_view="timeline"
    )
    assert len(fig_timeline.data) >= 1
    assert isinstance(timeline_summary, html.P)
    assert isinstance(timeline_table, dbc.Table)
    with pytest.raises(PreventUpdate):
        gbi_app.update_outcomes_synthesis_callback(
            statuses, demos, funding, None, active_tab="tab-1", primary_view="timeline"
        )

    # Switching to outcomes renders fresh outcomes outputs while timeline stays gated
    outcomes_out = gbi_app.update_outcomes_synthesis_callback(
        statuses, demos, funding, None, active_tab="tab-1", primary_view="outcomes"
    )
    assert outcomes_out[0] is None
    assert outcomes_out[1] == {"display": "block"}
    assert len(outcomes_out[2].data) >= 1
    assert len(outcomes_out[5].data) >= 1
    with pytest.raises(PreventUpdate):
        gbi_app.update_pilot_timeline_callback(
            statuses, demos, funding, None, active_tab="tab-1", primary_view="outcomes"
        )

    # Returning to map updates only gbi-map, map-summary, and map-table
    with (
        patch.object(gbi_app, "ctx", fake_toggle_ctx),
        patch.object(
            gbi_app, "_build_donut_figure", wraps=gbi_app._build_donut_figure
        ) as donut_spy,
        patch.object(
            gbi_app, "_build_risk_matrix_figure", wraps=gbi_app._build_risk_matrix_figure
        ) as matrix_spy,
    ):
        fig_map, fig_donut, fig_matrix, search_opts, status_msg, alert_msg = (
            gbi_app._update_dashboards_callback(
                gbi_app.DEFAULT_METRIC, statuses, demos, funding, 0, "tab-1", primary_view="map"
            )
        )
        (
            map_summary,
            map_table,
            donut_summary,
            donut_table,
            matrix_summary,
            matrix_table,
        ) = gbi_app.update_dashboard_a11y_summaries(
            gbi_app.DEFAULT_METRIC, statuses, demos, funding, None, "tab-1", primary_view="map"
        )

    assert fig_map is not dash.no_update
    assert len(fig_map.data[-1].lat) == len(expected_df)
    assert fig_donut is dash.no_update
    assert fig_matrix is dash.no_update
    assert search_opts is dash.no_update
    assert status_msg is dash.no_update
    assert alert_msg is dash.no_update
    assert donut_spy.call_count == 0
    assert matrix_spy.call_count == 0

    assert isinstance(map_summary, html.P)
    assert isinstance(map_table, dbc.Table)
    assert donut_summary is dash.no_update
    assert donut_table is dash.no_update
    assert matrix_summary is dash.no_update
    assert matrix_table is dash.no_update


@pytest.mark.parametrize("hidden_map_view", ["timeline", "outcomes"])
def test_metric_toggle_while_off_map_skips_map_figure_and_map_summary(hidden_map_view):
    fake_metric_ctx = type("Ctx", (), {"triggered_id": "metric-toggle"})()

    with (
        patch.object(gbi_app, "ctx", fake_metric_ctx),
        patch.object(gbi_app, "_build_map_figure", wraps=gbi_app._build_map_figure) as map_fig_spy,
        patch.object(
            gbi_app, "_build_map_a11y_summary", wraps=gbi_app._build_map_a11y_summary
        ) as map_a11y_spy,
    ):
        fig_map, fig_donut, fig_matrix, search_opts, status_msg, alert_msg = (
            gbi_app._update_dashboards_callback(
                "Need_Index",
                gbi_app.ALL_STATUSES,
                gbi_app.ALL_DEMOS,
                gbi_app.ALL_FUNDING,
                0,
                "tab-1",
                primary_view=hidden_map_view,
            )
        )
        a11y_out = gbi_app.update_dashboard_a11y_summaries(
            "Need_Index",
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            None,
            "tab-1",
            primary_view=hidden_map_view,
        )

    assert map_fig_spy.call_count == 0
    assert map_a11y_spy.call_count == 0
    assert fig_map is dash.no_update
    assert fig_donut is dash.no_update
    assert fig_matrix is dash.no_update
    assert search_opts is dash.no_update
    assert "Structural Need Index" in status_msg
    assert alert_msg == ""
    assert a11y_out == (dash.no_update,) * 6


def test_tab1_callbacks_register_tab_and_primary_view_inputs_in_callback_map():
    outcomes_key = next(
        key for key in gbi_app.app.callback_map if "outcomes-theme-chart.figure" in key
    )
    outcomes_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[outcomes_key]["inputs"]
    }
    assert ("tabs", "active_tab") in outcomes_inputs
    assert ("primary-view-toggle", "value") in outcomes_inputs

    timeline_key = next(
        key for key in gbi_app.app.callback_map if "pilot-timeline-chart.figure" in key
    )
    timeline_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[timeline_key]["inputs"]
    }
    assert ("tabs", "active_tab") in timeline_inputs
    assert ("primary-view-toggle", "value") in timeline_inputs

    dash_key = next(
        key
        for key in gbi_app.app.callback_map
        if "gbi-map.figure" in key and "funding-donut.figure" in key
    )
    dash_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[dash_key]["inputs"]
    }
    assert ("tabs", "active_tab") in dash_inputs
    assert ("primary-view-toggle", "value") in dash_inputs

    a11y_key = next(
        key
        for key in gbi_app.app.callback_map
        if "map-summary.children" in key and "donut-summary.children" in key
    )
    a11y_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[a11y_key]["inputs"]
    }
    assert ("tabs", "active_tab") in a11y_inputs
    assert ("primary-view-toggle", "value") in a11y_inputs


def test_outcomes_synthesis_callback_deduplicates_evaluated_subset_and_theme_counts():
    with (
        patch.object(
            gbi_app, "_get_evaluated_subset", wraps=gbi_app._get_evaluated_subset
        ) as eval_spy,
        patch.object(
            gbi_app,
            "_compute_outcome_theme_counts",
            wraps=gbi_app._compute_outcome_theme_counts,
        ) as counts_spy,
    ):
        result = gbi_app.update_outcomes_synthesis_callback(
            gbi_app.ALL_STATUSES,
            gbi_app.ALL_DEMOS,
            gbi_app.ALL_FUNDING,
            None,
            active_tab="tab-1",
            primary_view="outcomes",
        )

    assert result[0] is None
    assert result[1] == {"display": "block"}
    assert eval_spy.call_count == 1
    assert counts_spy.call_count == 1
