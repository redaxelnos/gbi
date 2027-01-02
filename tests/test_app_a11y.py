import itertools
import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

from dash import html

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


def _find_by_id(root, component_id):
    for comp in _walk_components(root):
        if getattr(comp, "id", None) == component_id:
            return comp
    return None


def _heading_level(comp):
    if isinstance(comp, html.H1):
        return 1
    if isinstance(comp, html.H2):
        return 2
    if isinstance(comp, html.H3):
        return 3
    if isinstance(comp, html.H4):
        return 4
    if isinstance(comp, html.H5):
        return 5
    if isinstance(comp, html.H6):
        return 6
    return None


def _assert_sequential_headings(levels):
    assert levels, "Expected at least one heading"
    for prev, curr in itertools.pairwise(levels):
        assert curr <= prev + 1, f"Skipped heading level from h{prev} to h{curr} in {levels}"


def test_index_string_sets_html_lang_and_preserves_dash_tokens():
    index_str = gbi_app.app.index_string
    assert "<!DOCTYPE html>" in index_str
    assert '<html lang="en">' in index_str
    for token in (
        "{%metas%}",
        "{%title%}",
        "{%favicon%}",
        "{%css%}",
        "{%app_entry%}",
        "{%config%}",
        "{%scripts%}",
        "{%renderer%}",
    ):
        assert token in index_str, f"Missing required Dash token: {token}"


def test_skip_link_and_semantic_landmarks():
    layout = gbi_app.app.layout
    first_child = layout.children[0]
    assert isinstance(first_child, html.A)
    assert first_child.href == "#main-content"
    assert "visually-hidden-focusable" in first_child.className

    headers = [c for c in _walk_components(layout) if isinstance(c, html.Header)]
    navs = [c for c in _walk_components(layout) if isinstance(c, html.Nav)]
    mains = [c for c in _walk_components(layout) if isinstance(c, html.Main)]
    asides = [c for c in _walk_components(layout) if isinstance(c, html.Aside)]

    assert len(headers) == 1
    assert len(navs) == 1
    assert len(mains) == 1
    assert len(asides) == 1

    assert getattr(navs[0], "aria-label", None) == "Dashboard sections"
    assert mains[0].id == "main-content"
    assert str(mains[0].tabIndex) == "-1"
    assert getattr(asides[0], "aria-label", None) == "Evaluation Filters"

    # Main landmark must not be nested inside nav
    assert all(c is not mains[0] for c in _walk_components(navs[0]))


def test_heading_hierarchy_across_all_tabs_and_offcanvas():
    layout = gbi_app.app.layout
    h1s = [c for c in _walk_components(layout) if isinstance(c, html.H1)]
    assert len(h1s) == 1

    for panel_id in ("tab-1-panel", "tab-market-panel", "tab-2-panel"):
        panel = _find_by_id(layout, panel_id)
        assert panel is not None, f"Missing {panel_id}"
        levels = [1] + [
            lvl for c in _walk_components(panel) if (lvl := _heading_level(c)) is not None
        ]
        _assert_sequential_headings(levels)

    directory_heading = _find_by_id(layout, "directory-table-heading")
    assert isinstance(directory_heading, html.H2)

    valid_jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    fake_ctx = type("Ctx", (), {"triggered_id": "gbi-map"})()
    click_data = {"points": [{"hovertext": valid_jurisdiction}]}
    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app.display_click_data(click_data, None, False)

    assert is_open is True
    drawer_levels = [1] + [
        lvl for c in _walk_components(content) if (lvl := _heading_level(c)) is not None
    ]
    assert drawer_levels[1] == 2
    assert all(lvl == 3 for lvl in drawer_levels[2:])
    _assert_sequential_headings(drawer_levels)


def test_sidebar_labels_and_status_fieldset():
    layout = gbi_app.app.layout
    expected_labels = {
        "jurisdiction-search-label": "jurisdiction-search",
        "metric-toggle-label": "metric-toggle",
        "state-filter-label": "state-filter",
        "demo-filter-label": "demo-filter",
        "funding-filter-label": "funding-filter",
        "outcome-themes-filter-label": "outcome-themes-filter",
    }
    for label_id, target_id in expected_labels.items():
        label = _find_by_id(layout, label_id)
        assert isinstance(label, html.Label), f"Missing html.Label with id={label_id}"
        assert label.htmlFor == target_id
        assert _find_by_id(layout, target_id) is not None

    fieldsets = [c for c in _walk_components(layout) if isinstance(c, html.Fieldset)]
    assert len(fieldsets) == 5

    status_fieldset = next(fs for fs in fieldsets if _find_by_id(fs, "status-filter") is not None)
    status_legends = [c for c in _walk_components(status_fieldset) if isinstance(c, html.Legend)]
    assert len(status_legends) == 1
    assert status_legends[0].children == "2. Project Status:"

    preemption_fieldset = next(
        fs for fs in fieldsets if _find_by_id(fs, "preemption-filter") is not None
    )
    preemption_legends = [
        c for c in _walk_components(preemption_fieldset) if isinstance(c, html.Legend)
    ]
    assert len(preemption_legends) == 1
    assert preemption_legends[0].children == "4. Preemption Risk:"

    waiver_fieldset = next(fs for fs in fieldsets if _find_by_id(fs, "waiver-filter") is not None)
    waiver_legends = [c for c in _walk_components(waiver_fieldset) if isinstance(c, html.Legend)]
    assert len(waiver_legends) == 1
    assert waiver_legends[0].children == "5. Benefits Waiver Exposure:"

    eval_fieldset = next(
        fs for fs in fieldsets if _find_by_id(fs, "outcome-themes-filter") is not None
    )
    eval_legends = [c for c in _walk_components(eval_fieldset) if isinstance(c, html.Legend)]
    assert len(eval_legends) == 1
    assert eval_legends[0].children == "11. Evaluation & Outcomes:"

    partner_fieldset = next(
        fs for fs in fieldsets if _find_by_id(fs, "partner-layer-selector") is not None
    )
    partner_legends = [c for c in _walk_components(partner_fieldset) if isinstance(c, html.Legend)]
    assert len(partner_legends) == 1
    assert partner_legends[0].children == "Partner layer"
    assert "visually-hidden" in str(getattr(partner_legends[0], "className", ""))


def test_modal_glossary_and_tabpanel_aria_semantics():
    layout = gbi_app.app.layout

    # Comparison modal labelledby -> comparison-modal-title
    modal = _find_by_id(layout, "comparison-modal")
    modal_title = _find_by_id(layout, "comparison-modal-title")
    assert modal is not None
    assert modal_title is not None
    assert modal.to_plotly_json()["props"].get("labelledby") == "comparison-modal-title"

    # Policy glossary toggle has aria-expanded and aria-controls
    glossary_btn = _find_by_id(layout, "policy-glossary-toggle")
    assert glossary_btn is not None
    btn_props = glossary_btn.to_plotly_json()["props"]
    assert btn_props.get("aria-expanded") == "false"
    assert btn_props.get("aria-controls") == "policy-glossary-collapse"
    assert gbi_app.toggle_policy_glossary(1, False) == (True, "true")
    assert gbi_app.toggle_policy_glossary(2, True) == (False, "false")

    # All three tab panels expose role="tabpanel"
    for panel_id in ("tab-1-panel", "tab-market-panel", "tab-2-panel"):
        panel = _find_by_id(layout, panel_id)
        assert panel is not None
        assert panel.to_plotly_json()["props"].get("role") == "tabpanel"


def test_toggle_tab_panels_callback_switches_visibility():
    assert gbi_app.toggle_tab_panels("tab-1") == (
        {"display": "block"},
        {"display": "none"},
        {"display": "none"},
    )
    assert gbi_app.toggle_tab_panels("tab-market") == (
        {"display": "none"},
        {"display": "block"},
        {"display": "none"},
    )
    assert gbi_app.toggle_tab_panels("tab-2") == (
        {"display": "none"},
        {"display": "none"},
        {"display": "block"},
    )


def test_a11y_js_asset_exists_with_mutation_observer():
    asset_path = REPO_ROOT / "assets" / "a11y.js"
    assert asset_path.is_file()
    content = asset_path.read_text(encoding="utf-8")
    assert "MutationObserver" in content
    assert "directory-table-heading" in content
    assert "Filter by " in content
    assert "aria-labelledby" in content
    assert "Escape" in content
    for dropdown_id in (
        "jurisdiction-search",
        "metric-toggle",
        "demo-filter",
        "funding-filter",
    ):
        assert dropdown_id in content


def test_a11y_js_filters_plotly_svg_mutations_and_coalesces_with_raf():
    content = (REPO_ROOT / "assets" / "a11y.js").read_text(encoding="utf-8")
    assert "requestAnimationFrame" in content
    assert "setTimeout" in content
    for ignored_selector in (
        ".js-plotly-plot",
        ".hoverlayer",
        "svg",
        ".tooltip",
        '[role="tooltip"]',
        ".rc-slider-tooltip",
    ):
        assert ignored_selector in content
