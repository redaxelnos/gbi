import os
import sys
import tempfile
from pathlib import Path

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


def _find_component_by_id(component, target_id):
    if getattr(component, "id", None) == target_id:
        return component
    children = getattr(component, "children", None)
    if children is None:
        return None
    if isinstance(children, (list, tuple)):
        for child in children:
            found = _find_component_by_id(child, target_id)
            if found is not None:
                return found
    else:
        return _find_component_by_id(children, target_id)
    return None


def test_offcanvas_width_is_clamped_to_viewport():
    offcanvas = _find_component_by_id(gbi_app.app.layout, "offcanvas-details")
    assert offcanvas is not None
    style = getattr(offcanvas, "style", {}) or {}
    assert style.get("width") == "min(480px, 100vw)"
    assert style.get("maxWidth") == "100vw"


def test_graphs_have_minimum_pixel_heights():
    expected_min_heights = {
        "gbi-map": "360px",
        "funding-donut": "300px",
        "risk-matrix": "320px",
        "vendor-bar-chart": "360px",
    }
    for graph_id, expected_min_height in expected_min_heights.items():
        graph = _find_component_by_id(gbi_app.app.layout, graph_id)
        assert graph is not None, f"Missing graph {graph_id}"
        style = getattr(graph, "style", {}) or {}
        assert style.get("minHeight") == expected_min_height


def test_dashboard_figures_use_autosize_and_trimmed_margins():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    fig_map, fig_donut, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", statuses, demos, funding, 0, "tab-1"
    )

    assert fig_map.layout.autosize is True
    assert fig_donut.layout.autosize is True
    assert fig_matrix.layout.autosize is True

    assert fig_donut.layout.margin.t <= 40
    assert fig_donut.layout.margin.b <= 50
    assert fig_matrix.layout.margin.t <= 40
    assert fig_matrix.layout.margin.b <= 50
    assert fig_matrix.layout.xaxis.automargin is True
    assert fig_matrix.layout.yaxis.automargin is True


def test_vendor_bar_chart_uses_autosize_and_automargin():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    filter_state = gbi_app.sync_shared_filter_state(statuses, demos, funding, None)
    fig_intake, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    fig_disbursement, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )

    for fig in (fig_intake, fig_disbursement):
        assert fig.layout.autosize is True
        assert fig.layout.xaxis.automargin is True
        assert fig.layout.yaxis.automargin is True
