"""Tests for keyboard program selection, DataTable drawer activation, and funding filter sync."""

import os
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import dash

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


def test_tab1_program_selector_and_open_details_opens_offcanvas():
    jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    fake_ctx = type("Ctx", (), {"triggered_id": "open-details-btn"})()

    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app.display_keyboard_program_details(
            open_btn_clicks=1,
            selected_rows=[],
            open_table_btn_clicks=None,
            is_open=False,
            selected_program=jurisdiction,
            table_data=gbi_app.df_table.to_dict("records"),
        )

    assert is_open is True
    assert content is not dash.no_update


def test_tab3_datatable_row_selection_opens_offcanvas():
    records = gbi_app.df_table.to_dict("records")
    fake_ctx = type("Ctx", (), {"triggered_id": "datatable-interactivity"})()

    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app.display_keyboard_program_details(
            open_btn_clicks=None,
            selected_rows=[0],
            open_table_btn_clicks=None,
            is_open=False,
            selected_program=None,
            table_data=records,
        )

    assert is_open is True
    assert content is not dash.no_update


def test_sync_funding_filter_from_donut_click_and_reset():
    all_categories = gbi_app.df["Funding_Category"].unique().tolist()
    target_category = all_categories[0]

    # Clicking a donut slice updates funding-filter to [target_category]
    updated = gbi_app.sync_funding_from_donut(
        donut_click={"points": [{"label": target_category}]},
        current_funding=all_categories,
    )
    assert updated == [target_category]

    # Clicking the same slice again returns dash.no_update (prevents redundant loops)
    duplicate = gbi_app.sync_funding_from_donut(
        donut_click={"points": [{"label": target_category}]},
        current_funding=[target_category],
    )
    assert duplicate is dash.no_update

    # Clicking Reset All Filters clears funding-filter to [] (empty-as-all) and clickData to None
    _, _, _, reset_funding, reset_click = gbi_app.reset_all_filters(reset_clicks=1)
    assert reset_funding == []
    assert reset_click is None


def test_update_dashboards_keeps_program_selector_options_in_sync():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    one_funding = [gbi_app.df["Funding_Category"].unique()[0]]

    fig_map, fig_donut, fig_matrix, program_options, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", statuses, demos, one_funding, 0, "tab-1"
    )
    direct_options = gbi_app.build_jurisdiction_options(
        gbi_app.filter_dataframe(statuses, demos, one_funding)
    )
    assert fig_map is not None
    assert fig_donut is not None
    assert fig_matrix is not None

    expected_jurisdictions = sorted(
        gbi_app.df[gbi_app.df["Funding_Category"].isin(one_funding)]["Jurisdiction"].unique()
    )
    assert [opt["value"] for opt in program_options] == expected_jurisdictions
    assert direct_options == program_options


def test_tab3_open_table_details_button_is_wired_and_opens_offcanvas():
    records = gbi_app.df_table.to_dict("records")
    fake_ctx = type("Ctx", (), {"triggered_id": "open-table-details-btn"})()

    # Verify the Dash callback map registers open-table-details-btn.n_clicks as an input
    callback_inputs = {
        f"{inp['id']}.{inp['property']}"
        for meta in gbi_app.app.callback_map.values()
        for inp in meta.get("inputs", [])
        if isinstance(inp.get("id"), str)
    }
    assert "open-table-details-btn.n_clicks" in callback_inputs

    with patch.object(gbi_app, "ctx", fake_ctx):
        is_open, content = gbi_app._keyboard_program_details_callback(
            open_btn_clicks=None,
            selected_rows=[0],
            open_table_btn_clicks=1,
            is_open=False,
            selected_program=None,
            derived_virtual_data=records,
            table_data=records,
        )

    assert is_open is True
    assert content is not dash.no_update


def _collect_layout_ids(component):
    """Recursively collect every Dash component id in a layout tree."""
    ids = []
    if component is None or isinstance(component, (str, int, float, bool)):
        return ids
    if isinstance(component, (list, tuple)):
        for item in component:
            ids.extend(_collect_layout_ids(item))
        return ids
    if isinstance(component, dict):
        if "id" in component and component["id"] is not None:
            ids.append(component["id"])
        for value in component.values():
            ids.extend(_collect_layout_ids(value))
        return ids

    comp_id = getattr(component, "id", None)
    if comp_id is not None:
        ids.append(comp_id)

    children = getattr(component, "children", None)
    if children is not None:
        ids.extend(_collect_layout_ids(children))
    return ids


def test_app_layout_has_unique_component_ids_and_no_program_selector():
    raw_ids = _collect_layout_ids(gbi_app.app.layout)
    normalized_ids = [
        tuple(sorted(comp_id.items())) if isinstance(comp_id, dict) else comp_id
        for comp_id in raw_ids
    ]

    seen = set()
    duplicates = []
    for comp_id in normalized_ids:
        if comp_id in seen:
            duplicates.append(comp_id)
        seen.add(comp_id)

    assert duplicates == [], f"Duplicate Dash component IDs found in app.layout: {duplicates}"
    assert "program-selector" not in seen
    assert "program-selector-label" not in seen
    assert normalized_ids.count("open-details-btn") == 1
    assert normalized_ids.count("reset-chart-btn") == 1
    assert normalized_ids.count("jurisdiction-search") == 1


def test_open_details_button_with_empty_search_is_noop():
    fake_ctx = type("Ctx", (), {"triggered_id": "open-details-btn"})()

    for empty_val in (None, "", "   "):
        with patch.object(gbi_app, "ctx", fake_ctx):
            is_open, content = gbi_app.display_keyboard_program_details(
                open_btn_clicks=1,
                selected_rows=[],
                open_table_btn_clicks=None,
                is_open=False,
                selected_program=empty_val,
                table_data=gbi_app.df_table.to_dict("records"),
            )
        assert is_open is False
        assert content is dash.no_update


def test_a11y_js_wires_range_slider_and_datatable_control_labels():
    layout_ids = set(_collect_layout_ids(gbi_app.app.layout))
    expected_sliders = (
        ("monthly-payment-filter", "monthly-payment-filter-label", "Monthly Payment"),
        ("cohort-size-filter", "cohort-size-filter-label", "Cohort Size"),
        ("launch-year-filter", "launch-year-filter-label", "Launch Year"),
    )
    for slider_id, label_id, _name in expected_sliders:
        assert slider_id in layout_ids, f"Missing slider ID {slider_id} in app.layout"
        assert label_id in layout_ids, f"Missing label ID {label_id} in app.layout"

    a11y_js = (REPO_ROOT / "assets" / "a11y.js").read_text(encoding="utf-8")
    assert "RANGE_SLIDER_LABEL_MAP" in a11y_js
    assert "function applyRangeSliderLabels()" in a11y_js
    assert "applyRangeSliderLabels();" in a11y_js
    for slider_id, label_id, name in expected_sliders:
        assert f'containerId: "{slider_id}"' in a11y_js
        assert f'labelId: "{label_id}"' in a11y_js
        assert f'name: "{name}"' in a11y_js

    assert 'setAttrIfChanged(container, "role", "group")' in a11y_js
    assert 'setAttrIfChanged(container, "aria-labelledby", labelId)' in a11y_js
    assert "Minimum ${name}" in a11y_js
    assert "Maximum ${name}" in a11y_js

    # DataTable row selection radios with Jurisdiction text and row fallback + current-page input
    assert '.dash-select-cell input[type="radio"]' in a11y_js
    assert 'td[data-dash-column="Jurisdiction"]' in a11y_js
    assert "Select ${jurisdictionText}" in a11y_js
    assert "Select row ${idx + 1}" in a11y_js
    assert '".current-page"' in a11y_js
    assert '"Current page number"' in a11y_js
    assert "characterData: true" in a11y_js
