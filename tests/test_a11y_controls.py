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
    click_ctx = type("Ctx", (), {"triggered_id": "funding-donut"})()
    with patch.object(gbi_app, "ctx", click_ctx):
        updated = gbi_app.sync_funding_filter(
            donut_click={"points": [{"label": target_category}]},
            reset_clicks=None,
            current_funding=all_categories,
        )
    assert updated == [target_category]

    # Clicking the same slice again returns dash.no_update (prevents redundant loops)
    with patch.object(gbi_app, "ctx", click_ctx):
        duplicate = gbi_app.sync_funding_filter(
            donut_click={"points": [{"label": target_category}]},
            reset_clicks=None,
            current_funding=[target_category],
        )
    assert duplicate is dash.no_update

    # Clicking Reset All Filters clears funding-filter to [] (empty-as-all)
    reset_ctx = type("Ctx", (), {"triggered": [{"prop_id": "reset-chart-btn.n_clicks"}]})()
    with patch.object(dash, "callback_context", reset_ctx):
        reset_val = gbi_app.sync_funding_filter(
            donut_click=None,
            reset_clicks=1,
            current_funding=[target_category],
        )
    assert reset_val == []


def test_update_dashboards_keeps_program_selector_options_in_sync():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    one_funding = [gbi_app.df["Funding_Category"].unique()[0]]

    fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
        "Opportunity_Score", statuses, demos, one_funding
    )
    program_options = gbi_app.build_program_selector_options(statuses, demos, one_funding)
    assert fig_map is not None
    assert fig_donut is not None
    assert fig_matrix is not None

    expected_jurisdictions = sorted(
        gbi_app.df[gbi_app.df["Funding_Category"].isin(one_funding)]["Jurisdiction"].unique()
    )
    assert [opt["value"] for opt in program_options] == expected_jurisdictions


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
