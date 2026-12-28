import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import dash
from dash import dcc, html
import dash_bootstrap_components as dbc

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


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
        if getattr(node, "role", None) == "region" and getattr(node, "aria-label", None) is not None or (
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
    fake_ctx = type("Ctx", (), {"triggered": []})()
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    with patch.object(dash, "callback_context", fake_ctx):
        result = gbi_app.update_dashboards(
            "Opportunity_Score", statuses, demos, funding, None, None
        )

    (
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
    ) = result

    assert fig_donut.data[0].textinfo == "percent+label"
    assert isinstance(map_summary, html.P)
    assert isinstance(donut_summary, html.P)
    assert isinstance(matrix_summary, html.P)
    assert isinstance(map_table, dbc.Table)
    assert isinstance(donut_table, dbc.Table)
    assert isinstance(matrix_table, dbc.Table)
    assert len(jurisdiction_options) == len(gbi_app.df)


def test_render_vendor_chart_returns_summary_and_table():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    fig, summary, table = gbi_app.render_vendor_chart("tab-market", statuses, demos, funding)
    assert fig is not dash.no_update
    assert isinstance(summary, html.P)
    assert isinstance(table, dbc.Table)


def test_keyboard_selector_opens_offcanvas_with_aria_hidden_icons():
    jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    is_open, content = gbi_app.display_selected_jurisdiction(jurisdiction, False)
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
