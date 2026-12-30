import importlib
import itertools
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import dash
import dash_bootstrap_components as dbc
from dash import dcc, html

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

a11y_helpers = importlib.import_module("a11y_helpers")


def _import_gbi_app():
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.chdir(tmp_dir)
        try:
            import app as gbi_app_module
        finally:
            os.chdir(orig_cwd)
    return gbi_app_module


gbi_app = _import_gbi_app()


def _walk_components(node):
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_components(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is not None:
        yield from _walk_components(children)


def test_all_four_graphs_wrapped_in_labeled_regions():
    region_nodes = [
        node
        for node in _walk_components(gbi_app.app.layout)
        if (
            getattr(node, "role", None) == "region"
            and getattr(node, "aria-label", None) is not None
        )
        or (
            isinstance(node, html.Div)
            and getattr(node, "role", None) == "region"
            and node.to_plotly_json().get("props", {}).get("aria-label")
        )
    ]

    found_graph_ids = set()
    for region in region_nodes:
        props = region.to_plotly_json().get("props", {})
        assert props.get("aria-label"), "Region must have a non-empty aria-label"
        for child in _walk_components(region):
            if isinstance(child, dcc.Graph) and getattr(child, "id", None):
                found_graph_ids.add(child.id)

    assert {"gbi-map", "funding-donut", "risk-matrix", "vendor-bar-chart"}.issubset(found_graph_ids)


def test_all_decorative_bootstrap_icons_have_aria_hidden():
    icons = [
        node
        for node in _walk_components(gbi_app.app.layout)
        if isinstance(node, html.I) and "bi " in str(getattr(node, "className", ""))
    ]
    assert len(icons) >= 4
    for icon in icons:
        props = icon.to_plotly_json().get("props", {})
        assert props.get("aria-hidden") == "true"


def test_update_dashboards_sets_donut_textinfo_and_returns_summaries_and_tables():
    fake_ctx = type("Ctx", (), {"triggered_id": None})()
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    with patch.object(gbi_app, "ctx", fake_ctx):
        fig_map, fig_donut, fig_matrix, _, status_msg, alert_msg = (
            gbi_app._update_dashboards_callback(
                "Opportunity_Score", statuses, demos, funding, 0, "tab-1"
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
            "Opportunity_Score", statuses, demos, funding, None
        )

    assert len(fig_map.data) >= 1
    assert len(fig_donut.data) == 1
    assert len(fig_matrix.data) >= 1
    assert "Dashboard updated" in status_msg
    assert alert_msg == ""
    assert fig_map is not None
    assert fig_matrix is not None
    assert fig_donut.data[0].textinfo == "percent+label"
    assert isinstance(map_summary, html.P)
    assert isinstance(donut_summary, html.P)
    assert isinstance(matrix_summary, html.P)
    assert isinstance(map_table, dbc.Table)
    assert isinstance(donut_table, dbc.Table)
    assert isinstance(matrix_table, dbc.Table)


def test_render_vendor_chart_returns_figure_and_status():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    filter_state = gbi_app.sync_shared_filter_state(statuses, demos, funding, None)
    fig, status_msg, alert_msg = gbi_app.render_vendor_chart("tab-market", statuses, demos, funding)
    fig_intake, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    fig_disb, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )
    summary, table = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    disb_summary, disb_table = gbi_app._update_vendor_a11y_summary_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )
    fig, _, _ = gbi_app.render_vendor_chart("tab-market", statuses, demos, funding)
    summary, table = gbi_app.build_vendor_a11y_summary(gbi_app.df, "Intake_Partner")
    assert fig is not dash.no_update
    assert fig_intake is not dash.no_update
    assert fig_disb is not dash.no_update
    assert isinstance(summary, html.P)
    assert isinstance(table, dbc.Table)
    assert isinstance(disb_summary, html.P)
    assert isinstance(disb_table, dbc.Table)
    assert "Vendor market share chart updated" in status_msg
    assert alert_msg == ""


def test_keyboard_selector_opens_offcanvas_with_aria_hidden_icons():
    jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    fake_ctx = type("Ctx", (), {"triggered_id": "open-details-btn"})()
    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app._keyboard_program_details_callback(
            open_btn_clicks=1,
            selected_rows=None,
            open_table_btn_clicks=None,
            is_open=False,
            selected_program=jurisdiction,
            derived_virtual_data=None,
            table_data=None,
        )
    assert is_open is True
    assert content is not dash.no_update

    detail_icons = [
        node
        for node in _walk_components(content)
        if isinstance(node, html.I) and "bi " in str(getattr(node, "className", ""))
    ]
    assert len(detail_icons) >= 5
    for icon in detail_icons:
        props = icon.to_plotly_json().get("props", {})
        assert props.get("aria-hidden") == "true"


def _heading_levels(node):
    mapping = {
        html.H1: 1,
        html.H2: 2,
        html.H3: 3,
        html.H4: 4,
        html.H5: 5,
        html.H6: 6,
    }
    levels = []
    for comp in _walk_components(node):
        level = mapping.get(type(comp))
        if level is not None:
            levels.append(level)
    return levels


def _assert_no_skipped_heading_levels(levels):
    assert levels, "Expected at least one heading"
    for prev, curr in itertools.pairwise(levels):
        assert curr <= prev + 1, f"Skipped heading level: h{prev} -> h{curr} in {levels}"


def test_semantic_heading_and_live_region_helpers():
    h1 = a11y_helpers.semantic_heading("Title", level=1, visual_level=2, class_name="fw-bold")
    assert isinstance(h1, html.H1)
    assert "h2" in h1.className
    assert "fw-bold" in h1.className

    status = a11y_helpers.live_region("test-status", politeness="polite")
    assert status.role == "status"
    assert getattr(status, "aria-live") == "polite"
    assert getattr(status, "aria-atomic") == "true"

    alert = a11y_helpers.live_region("test-alert", politeness="assertive")
    assert alert.role == "alert"
    assert getattr(alert, "aria-live") == "assertive"
    assert getattr(alert, "aria-atomic") == "true"


def test_layout_has_single_h1_continuous_headings_and_persistent_live_regions():
    layout = gbi_app.app.layout
    all_levels = _heading_levels(layout)
    assert all_levels.count(1) == 1
    assert all_levels[0] == 1
    _assert_no_skipped_heading_levels(all_levels)

    # Verify persistent live regions are mounted in the layout
    live_regions = {
        getattr(c, "id", None): c
        for c in _walk_components(layout)
        if getattr(c, "id", None)
        in {
            "dashboard-status-live",
            "dashboard-alert-live",
            "vendor-status-live",
            "vendor-alert-live",
            "comparison-status-live",
        }
    }
    assert set(live_regions.keys()) == {
        "dashboard-status-live",
        "dashboard-alert-live",
        "vendor-status-live",
        "vendor-alert-live",
        "comparison-status-live",
    }
    assert live_regions["dashboard-status-live"].role == "status"
    assert live_regions["dashboard-alert-live"].role == "alert"
    assert live_regions["vendor-status-live"].role == "status"
    assert live_regions["vendor-alert-live"].role == "alert"
    assert live_regions["comparison-status-live"].role == "status"
    assert getattr(live_regions["comparison-status-live"], "aria-live") == "polite"


def test_update_dashboards_emits_polite_status_and_empty_alert():
    fake_ctx = type("Ctx", (), {"triggered_id": "status-filter"})()
    all_statuses = gbi_app.df["Status"].unique().tolist()
    all_demos = gbi_app.df["Demographic"].unique().tolist()
    all_funding = gbi_app.df["Funding_Category"].unique().tolist()

    with patch.object(gbi_app, "ctx", fake_ctx):
        _, _, _, _, status_msg, alert_msg = gbi_app._update_dashboards_callback(
            "Opportunity_Score", all_statuses, all_demos, all_funding, 0, "tab-1"
        )
    assert "Dashboard updated" in status_msg
    assert alert_msg == ""

    with patch.object(gbi_app, "ctx", fake_ctx):
        _, _, _, _, empty_status, empty_alert = gbi_app._update_dashboards_callback(
            "Opportunity_Score", [], all_demos, all_funding, 0, "tab-1"
        )
    assert empty_status == ""
    assert "No programs match" in empty_alert


def test_render_vendor_chart_emits_polite_status_and_empty_alert():
    all_statuses = gbi_app.df["Status"].unique().tolist()
    all_demos = gbi_app.df["Demographic"].unique().tolist()
    all_funding = gbi_app.df["Funding_Category"].unique().tolist()

    fig, status_msg, alert_msg = gbi_app.render_vendor_chart(
        "tab-market", all_statuses, all_demos, all_funding
    )
    assert fig is not dash.no_update
    assert "Vendor market share chart updated" in status_msg
    assert alert_msg == ""

    _, empty_status, empty_alert = gbi_app.render_vendor_chart(
        "tab-market", [], all_demos, all_funding
    )
    assert empty_status == ""
    assert "No verified intake providers match" in empty_alert


def test_offcanvas_drawer_uses_sequential_h2_to_h3_headings():
    valid_jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    fake_ctx = type("Ctx", (), {"triggered_id": "gbi-map"})()
    click_data = {"points": [{"hovertext": valid_jurisdiction}]}

    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app.display_click_data(click_data, None, False)

    assert is_open is True
    drawer_levels = _heading_levels(content)
    assert drawer_levels[0] == 2
    assert set(drawer_levels) == {2, 3}
    _assert_no_skipped_heading_levels(drawer_levels)


def _assert_accessible_table_structure(table, expected_row_count):
    assert isinstance(table, dbc.Table)
    captions = [c for c in _walk_components(table) if isinstance(c, html.Caption)]
    assert len(captions) == 1
    assert f"({expected_row_count} records)" in str(captions[0].children)

    headers = [c for c in _walk_components(table) if isinstance(c, html.Th)]
    assert len(headers) >= 2
    for th in headers:
        assert getattr(th, "scope", None) == "col"

    tbody = next(c for c in _walk_components(table) if isinstance(c, html.Tbody))
    rows = [c for c in tbody.children if isinstance(c, html.Tr)]
    assert len(rows) == expected_row_count


def test_companion_tables_render_caption_scope_and_all_40_programs():
    _, map_table, _, donut_table, _, matrix_table = gbi_app.build_dashboard_a11y_summaries(
        gbi_app.df, "Opportunity_Score"
    )
    _assert_accessible_table_structure(map_table, len(gbi_app.df))
    _assert_accessible_table_structure(matrix_table, len(gbi_app.df))
    expected_funding_groups = gbi_app.df["Funding_Category"].nunique()
    _assert_accessible_table_structure(donut_table, expected_funding_groups)

    _, vendor_table = gbi_app.build_vendor_a11y_summary(gbi_app.df, "Intake_Partner")
    captions = [c for c in _walk_components(vendor_table) if isinstance(c, html.Caption)]
    headers = [c for c in _walk_components(vendor_table) if isinstance(c, html.Th)]
    assert len(captions) == 1
    assert len(headers) == 2
    assert all(getattr(th, "scope", None) == "col" for th in headers)


def test_acronym_badge_helper_is_keyboard_focusable_and_avoids_duplicate_title():
    badge = a11y_helpers.acronym_badge("GBI", "test-acronym-gbi", "Guaranteed Basic Income")
    abbrs = [c for c in _walk_components(badge) if isinstance(c, html.Abbr)]
    tooltips = [c for c in _walk_components(badge) if isinstance(c, dbc.Tooltip)]
    assert len(abbrs) == 1
    assert len(tooltips) == 1

    abbr_props = abbrs[0].to_plotly_json()["props"]
    assert abbr_props.get("tabIndex") == 0
    assert "title" not in abbr_props
    assert abbr_props.get("id") == "test-acronym-gbi"

    tooltip_props = tooltips[0].to_plotly_json()["props"]
    assert tooltip_props.get("target") == "test-acronym-gbi"
    assert tooltip_props.get("trigger") == "hover focus"
    assert tooltip_props.get("autohide") is False

    # Every html.Abbr in app.layout should be keyboard focusable without duplicate title
    layout_abbrs = [c for c in _walk_components(gbi_app.app.layout) if isinstance(c, html.Abbr)]
    assert len(layout_abbrs) >= 4
    for abbr in layout_abbrs:
        props = abbr.to_plotly_json()["props"]
        assert props.get("tabIndex") == 0
        assert "title" not in props
