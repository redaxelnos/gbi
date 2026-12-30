"""Tests for dcc.Loading wrappers, empty-state guidance, and pinned manifests in gbi."""

from __future__ import annotations

from pathlib import Path

from dash import dcc

import app as gbi_app

REPO_ROOT = Path(__file__).resolve().parent.parent


def _find_loading_wrapped_graph_ids(component, inside_loading: bool = False) -> set[str]:
    found: set[str] = set()
    if component is None:
        return found
    is_loading = isinstance(component, dcc.Loading)
    now_inside = inside_loading or is_loading
    if isinstance(component, dcc.Graph) and now_inside:
        graph_id = getattr(component, "id", None)
        if isinstance(graph_id, str):
            found.add(graph_id)
    children = getattr(component, "children", None)
    if isinstance(children, (list, tuple)):
        for child in children:
            found.update(_find_loading_wrapped_graph_ids(child, now_inside))
    elif children is not None and not isinstance(children, (str, int, float, bool)):
        found.update(_find_loading_wrapped_graph_ids(children, now_inside))
    return found


def test_main_charts_are_wrapped_in_dcc_loading() -> None:
    wrapped = _find_loading_wrapped_graph_ids(gbi_app.app.layout)
    for chart_id in ("gbi-map", "funding-donut", "risk-matrix", "vendor-bar-chart"):
        assert chart_id in wrapped, f"{chart_id} must be wrapped in dcc.Loading"


def test_empty_filter_selection_renders_empty_state_with_reset_guidance() -> None:
    fig_map, fig_donut, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", [], [], [], 0, "tab-1"
    )
    for fig in (fig_map, fig_donut, fig_matrix):
        annotations = fig.layout.annotations
        assert annotations, "Empty-state figure must include an annotation"
        text = annotations[0].text
        assert "No programs match the current filters" in text
        assert "Reset All Filters" in text


def test_requirements_txt_pins_all_dependencies() -> None:
    lines = [
        line.strip()
        for line in (REPO_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert lines
    for line in lines:
        assert "==" in line, f"Unpinned dependency: {line}"
