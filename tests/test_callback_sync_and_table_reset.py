"""Regression tests for shared store callback alignment, sorted/filtered pinning, and table reset."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import dash

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

gbi_app = importlib.import_module("app")


def _find_callback_output_key(
    required_substrings: tuple[str, ...],
    required_inputs: tuple[tuple[str, str], ...] = (),
) -> str:
    for key, meta in gbi_app.app.callback_map.items():
        if not all(sub in key for sub in required_substrings):
            continue
        if required_inputs:
            cb_inputs = {(inp["id"], inp["property"]) for inp in meta.get("inputs", [])}
            if not all(req in cb_inputs for req in required_inputs):
                continue
        return key
    raise AssertionError(
        f"No registered callback matching outputs={required_substrings!r}, inputs={required_inputs!r}"
    )


def _build_dash_payload(
    output_key: str,
    input_overrides: dict,
    state_overrides: dict | None = None,
    changed_prop_ids: list[str] | None = None,
):
    meta = gbi_app.app.callback_map[output_key]
    raw_outputs = meta["output"]
    if isinstance(raw_outputs, list):
        outputs = [{"id": o.component_id, "property": o.component_property} for o in raw_outputs]
    else:
        outputs = {"id": raw_outputs.component_id, "property": raw_outputs.component_property}

    inputs = []
    changed = []
    for inp in meta["inputs"]:
        key = f"{inp['id']}.{inp['property']}"
        val = input_overrides.get(key)
        inputs.append({"id": inp["id"], "property": inp["property"], "value": val})
        if key in input_overrides:
            changed.append(key)

    state = []
    state_map = state_overrides or {}
    for st in meta.get("state", []):
        key = f"{st['id']}.{st['property']}"
        state.append({"id": st["id"], "property": st["property"], "value": state_map.get(key)})

    return {
        "output": output_key,
        "outputs": outputs,
        "inputs": inputs,
        "changedPropIds": changed_prop_ids
        or changed
        or [f"{inputs[0]['id']}.{inputs[0]['property']}"],
        "state": state,
    }


def _run_with_triggered(prop_id: str, value, func, *args, **kwargs):
    trigger_id = prop_id.rsplit(".", 1)[0]
    fake_ctx = type(
        "Ctx",
        (),
        {
            "triggered_id": trigger_id,
            "triggered": [{"prop_id": prop_id, "value": value}],
        },
    )()
    with patch.object(gbi_app, "ctx", fake_ctx):
        return func(*args, **kwargs)


def test_callback_map_wiring_aligns_stores_and_states():
    dash_key = _find_callback_output_key(
        ("gbi-map.figure", "funding-donut.figure", "risk-matrix.figure")
    )
    dash_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[dash_key]["inputs"]
    }
    assert ("funding-filter", "value") in dash_inputs
    assert ("funding-donut", "clickData") not in dash_inputs

    vendor_key = _find_callback_output_key(
        ("vendor-bar-chart.figure", "vendor-chart-header.children")
    )
    vendor_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[vendor_key]["inputs"]
    }
    assert ("shared-filter-store", "data") in vendor_inputs
    assert ("partner-layer-selector", "value") in vendor_inputs

    shared_filter_key = _find_callback_output_key(("shared-filter-store.data",))
    shared_filter_inputs = {
        (inp["id"], inp["property"])
        for inp in gbi_app.app.callback_map[shared_filter_key]["inputs"]
    }
    assert ("funding-filter", "value") in shared_filter_inputs
    assert ("donut-funding-store", "data") in shared_filter_inputs

    reset_filters_key = _find_callback_output_key(("funding-filter.value", "status-filter.value"))
    reset_filters_inputs = {
        (inp["id"], inp["property"])
        for inp in gbi_app.app.callback_map[reset_filters_key]["inputs"]
    }
    assert ("tab2-reset-filters-btn", "n_clicks") in reset_filters_inputs
    assert ("directory-reset-btn", "n_clicks") in reset_filters_inputs
    assert ("reset-chart-btn", "n_clicks") in reset_filters_inputs

    active_jur_key = _find_callback_output_key(
        ("active-jurisdiction-store.data",),
        required_inputs=(("datatable-interactivity", "selected_rows"),),
    )
    active_jur_states = {
        (st["id"], st["property"]) for st in gbi_app.app.callback_map[active_jur_key]["state"]
    }
    assert ("datatable-interactivity", "derived_virtual_data") in active_jur_states

    table_reset_key = _find_callback_output_key(
        (
            "datatable-interactivity.filter_query",
            "datatable-interactivity.sort_by",
            "datatable-interactivity.selected_rows",
        )
    )
    table_reset_inputs = {
        (inp["id"], inp["property"]) for inp in gbi_app.app.callback_map[table_reset_key]["inputs"]
    }
    assert table_reset_inputs == {
        ("reset-chart-btn", "n_clicks"),
        ("tab2-reset-filters-btn", "n_clicks"),
        ("directory-reset-btn", "n_clicks"),
    }


def test_tab1_donut_click_then_funding_dropdown_edit_keeps_all_views_in_sync():
    donut_slice = "Public ARPA"
    next_funding = "Private Philanthropy"
    assert donut_slice in gbi_app.ALLOWED_FUNDING
    assert next_funding in gbi_app.ALLOWED_FUNDING

    # Step 1: User clicks a slice in funding-donut (routed via sync_funding_from_donut)
    funding_after_donut = gbi_app.sync_funding_from_donut({"points": [{"label": donut_slice}]}, [])
    assert funding_after_donut == [donut_slice]

    # Verify Tab 2 vendor charts reflect the active donut cross-filter
    donut_filter_state = gbi_app.sync_shared_filter_state(
        gbi_app.ALL_STATUSES, [], funding_after_donut, None
    )
    fig_intake_donut, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market",
        "Intake_Partner",
        donut_filter_state,
    )
    expected_donut_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES, [], funding_after_donut, None
    )
    expected_donut_intake = expected_donut_df[
        expected_donut_df["Intake_Partner"].notna()
        & (
            ~expected_donut_df["Intake_Partner"]
            .astype(str)
            .str.strip()
            .isin(gbi_app.EXCLUDED_PARTNERS | {""})
        )
    ]
    if not expected_donut_intake.empty:
        assert int(sum(fig_intake_donut.data[0].x)) == len(expected_donut_intake)

    # Step 2: User switches funding-filter dropdown to a different funding category
    shared_state = gbi_app.sync_shared_filter_state(gbi_app.ALL_STATUSES, [], [next_funding], None)
    stored_after_dropdown = shared_state["donut_funding"]
    assert stored_after_dropdown is None

    expected_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES, [], [next_funding], stored_after_dropdown
    )
    assert len(expected_df) > 0
    assert set(expected_df["Funding_Category"].unique()) == {next_funding}

    # Tab 1 charts + search options
    fig_map, fig_donut, fig_matrix, search_opts, _, _ = gbi_app._update_dashboards_callback(
        gbi_app.DEFAULT_METRIC,
        gbi_app.ALL_STATUSES,
        [],
        [next_funding],
        0,
        "tab-1",
    )
    assert len(search_opts) == len(expected_df)
    assert sum(
        len(trace.hovertext) for trace in fig_map.data if trace.hovertext is not None
    ) == len(expected_df)
    assert set(fig_donut.data[0].labels) == {next_funding}
    assert len(fig_donut.data[0].labels) == len(expected_df)
    assert sum(len(trace.x) for trace in fig_matrix.data if trace.x is not None) == len(expected_df)

    # Tab 1 KPI strip + badges
    _, tab1_badge, _, tab2_summary, _ = gbi_app.update_kpi_and_badges_callback(
        gbi_app.ALL_STATUSES,
        [],
        [next_funding],
        stored_after_dropdown,
    )
    assert f"{len(expected_df)} / {gbi_app.TOTAL_PROGRAMS}" in tab1_badge
    assert f"{len(expected_df)} / {gbi_app.TOTAL_PROGRAMS}" in str(tab2_summary)

    # Tab 2 vendor bar chart
    fig_intake, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market",
        "Intake_Partner",
        shared_state,
    )
    expected_intake = expected_df[
        expected_df["Intake_Partner"].notna()
        & (
            ~expected_df["Intake_Partner"]
            .astype(str)
            .str.strip()
            .isin(gbi_app.EXCLUDED_PARTNERS | {""})
        )
    ]
    if not expected_intake.empty:
        assert int(sum(fig_intake.data[0].x)) == len(expected_intake)

    # Tab 3 directory table via shared-filter-store
    dir_records, _, dir_badge, _ = gbi_app.sync_directory_from_filter_store(
        shared_state, active_tab="tab-2"
    )
    assert len(dir_records) == len(expected_df)
    assert f"{len(expected_df)} / {gbi_app.TOTAL_PROGRAMS}" in dir_badge


def test_tab2_reset_button_clears_donut_funding_store_and_table_state():
    reset_metric, reset_statuses, reset_demos, reset_funding, reset_click = (
        gbi_app.reset_all_filters(None, 1, None)
    )
    assert reset_metric == gbi_app.DEFAULT_METRIC
    assert reset_statuses == gbi_app.ALL_STATUSES
    assert reset_demos == []
    assert reset_funding == []
    assert reset_click is None

    # Table reset callback clears filter_query, sort_by, and selected_rows for all 3 reset buttons
    assert gbi_app.reset_directory_table_state(1, None, None) == ("", [], [])
    assert gbi_app.reset_directory_table_state(None, 1, None) == ("", [], [])
    assert gbi_app.reset_directory_table_state(None, None, 1) == ("", [], [])
    assert gbi_app.reset_directory_table_state(None, None, None) == (
        dash.no_update,
        dash.no_update,
        dash.no_update,
    )

    # reset_all_filters preserves its 5-tuple signature
    assert len(gbi_app.reset_all_filters(None, None, 1)) == 5


def test_tab3_sorted_and_filtered_pinning_uses_derived_virtual_data():
    raw_table_data = gbi_app.build_table_records(gbi_app.df)
    sorted_filtered_data = gbi_app.build_table_records(
        gbi_app.df[gbi_app.df["Status"] == "Active Pilot"].sort_values(
            "Jurisdiction", ascending=False
        )
    )
    assert len(sorted_filtered_data) >= 2
    expected_pilot = sorted_filtered_data[1]["Jurisdiction"]
    assert raw_table_data[1]["Jurisdiction"] != expected_pilot

    # Drawer callback resolves selected_rows[0] against derived_virtual_data
    is_open, content = _run_with_triggered(
        "datatable-interactivity.selected_rows",
        [1],
        gbi_app._keyboard_program_details_callback,
        None,
        [1],
        None,
        False,
        None,
        sorted_filtered_data,
        raw_table_data,
    )
    assert is_open is True
    assert expected_pilot in str(content)

    # sync_active_jurisdiction resolves the exact same pilot (even if active_cell is populated)
    active_jur = _run_with_triggered(
        "datatable-interactivity.selected_rows",
        [1],
        gbi_app.sync_active_jurisdiction,
        None,
        None,
        {"row": 0, "column": 0, "row_id": raw_table_data[0]["Jurisdiction"]},
        None,
        None,
        [1],
        None,
        sorted_filtered_data,
        raw_table_data,
        None,
        sorted_filtered_data,
    )
    assert active_jur == expected_pilot

    # Also via open-table-details-btn
    active_jur_btn = _run_with_triggered(
        "open-table-details-btn.n_clicks",
        1,
        gbi_app.sync_active_jurisdiction,
        None,
        None,
        None,
        None,
        None,
        [1],
        1,
        sorted_filtered_data,
        raw_table_data,
        None,
        sorted_filtered_data,
    )
    assert active_jur_btn == expected_pilot

    # Pinning from the drawer pins that exact jurisdiction
    pinned, limit_msg, _ = _run_with_triggered(
        "offcanvas-pin-btn.n_clicks",
        1,
        gbi_app.manage_pinned_pilots,
        1,
        [],
        [],
        None,
        None,
        active_jur,
        [],
    )
    assert pinned == [expected_pilot]
    assert limit_msg is None

    # Fallback to table_data only when derived_virtual_data is absent (None)
    fallback_jur = _run_with_triggered(
        "datatable-interactivity.selected_rows",
        [1],
        gbi_app.sync_active_jurisdiction,
        None,
        None,
        None,
        None,
        None,
        [1],
        None,
        None,
        raw_table_data,
        None,
        None,
    )
    assert fallback_jur == raw_table_data[1]["Jurisdiction"]

    # Empty derived_virtual_data ([]) does NOT fall back to unfiltered table_data
    empty_virtual_jur = _run_with_triggered(
        "datatable-interactivity.selected_rows",
        [0],
        gbi_app.sync_active_jurisdiction,
        None,
        None,
        None,
        None,
        None,
        [0],
        None,
        [],
        raw_table_data,
        "Previous Pilot",
        [],
    )
    assert empty_virtual_jur == "Previous Pilot"


def test_http_callbacks_for_table_reset_and_sorted_active_jurisdiction():
    server = gbi_app.app.server
    prev_testing = server.testing
    server.testing = False
    try:
        client = server.test_client()

        # 1. directory-reset-btn clears filter_query, sort_by, and selected_rows via HTTP
        reset_key = _find_callback_output_key(
            (
                "datatable-interactivity.filter_query",
                "datatable-interactivity.sort_by",
                "datatable-interactivity.selected_rows",
            )
        )
        reset_payload = _build_dash_payload(
            reset_key,
            {"directory-reset-btn.n_clicks": 1},
            changed_prop_ids=["directory-reset-btn.n_clicks"],
        )
        reset_resp = client.post("/_dash-update-component", json=reset_payload)
        assert reset_resp.status_code == 200
        reset_body = reset_resp.get_json()["response"]["datatable-interactivity"]
        assert reset_body["filter_query"] == ""
        assert reset_body["sort_by"] == []
        assert reset_body["selected_rows"] == []

        # 2. sync_active_jurisdiction resolves derived_virtual_data via HTTP
        raw_table_data = gbi_app.build_table_records(gbi_app.df)
        reversed_data = list(reversed(raw_table_data))
        expected = reversed_data[0]["Jurisdiction"]
        assert raw_table_data[0]["Jurisdiction"] != expected

        active_key = _find_callback_output_key(
            ("active-jurisdiction-store.data",),
            required_inputs=(("datatable-interactivity", "selected_rows"),),
        )
        active_payload = _build_dash_payload(
            active_key,
            {"datatable-interactivity.selected_rows": [0]},
            state_overrides={
                "datatable-interactivity.data": raw_table_data,
                "datatable-interactivity.derived_virtual_data": reversed_data,
                "datatable-interactivity.derived_viewport_data": reversed_data[:15],
                "active-jurisdiction-store.data": None,
            },
            changed_prop_ids=["datatable-interactivity.selected_rows"],
        )
        active_resp = client.post("/_dash-update-component", json=active_payload)
        assert active_resp.status_code == 200
        assert active_resp.get_json()["response"]["active-jurisdiction-store"]["data"] == expected
    finally:
        server.testing = prev_testing


def test_unpack_shared_filter_state_valid_full_dict():
    full_state = {
        "statuses": ["Active Pilot"],
        "states": ["NC", "VA"],
        "preemption": ["Moderate Scrutiny"],
        "waiver": ["Elevated"],
        "demos": ["Families"],
        "funding": ["Public ARPA"],
        "donut_funding": "Public ARPA",
        "payment_range": [500, 1000],
        "include_unspecified": False,
        "cohort_range": [50, 200],
        "launch_year_range": [2021, 2024],
        "evaluated_only": True,
        "outcome_themes": ["Housing Stability"],
    }
    assert gbi_app._unpack_shared_filter_state(full_state) == full_state


def test_unpack_shared_filter_state_partial_and_empty_dict_defaults():
    expected_defaults = {
        "statuses": gbi_app.ALL_STATUSES,
        "states": [],
        "preemption": [],
        "waiver": [],
        "demos": gbi_app.ALL_DEMOS,
        "funding": gbi_app.ALL_FUNDING,
        "donut_funding": None,
        "payment_range": gbi_app.DEFAULT_PAYMENT_RANGE,
        "include_unspecified": True,
        "cohort_range": gbi_app.DEFAULT_COHORT_RANGE,
        "launch_year_range": gbi_app.DEFAULT_LAUNCH_YEAR_RANGE,
        "evaluated_only": False,
        "outcome_themes": [],
    }
    assert gbi_app._unpack_shared_filter_state({}) == expected_defaults

    partial = {
        "statuses": ["Active Pilot"],
        "evaluated_only": True,
        "outcome_themes": ["Employment"],
    }
    unpacked = gbi_app._unpack_shared_filter_state(partial)
    assert unpacked == {**expected_defaults, **partial}


def test_unpack_shared_filter_state_preserves_explicit_none_and_empty_values():
    explicit_state = {
        "statuses": None,
        "states": None,
        "preemption": None,
        "waiver": None,
        "demos": [],
        "funding": [],
        "donut_funding": None,
        "payment_range": None,
        "include_unspecified": None,
        "cohort_range": None,
        "launch_year_range": None,
        "evaluated_only": None,
        "outcome_themes": None,
    }
    unpacked = gbi_app._unpack_shared_filter_state(explicit_state)
    assert unpacked == explicit_state

    empty_themes_state = {"outcome_themes": []}
    unpacked_empty = gbi_app._unpack_shared_filter_state(empty_themes_state)
    assert unpacked_empty["outcome_themes"] == []
    assert unpacked_empty["outcome_themes"] is empty_themes_state["outcome_themes"]


def test_unpack_shared_filter_state_non_dict_inputs_and_fresh_outcome_themes():
    expected_defaults = {
        "statuses": gbi_app.ALL_STATUSES,
        "states": [],
        "preemption": [],
        "waiver": [],
        "demos": gbi_app.ALL_DEMOS,
        "funding": gbi_app.ALL_FUNDING,
        "donut_funding": None,
        "payment_range": gbi_app.DEFAULT_PAYMENT_RANGE,
        "include_unspecified": True,
        "cohort_range": gbi_app.DEFAULT_COHORT_RANGE,
        "launch_year_range": gbi_app.DEFAULT_LAUNCH_YEAR_RANGE,
        "evaluated_only": False,
        "outcome_themes": [],
    }
    for invalid_input in (None, [], ["Active Pilot"], "invalid", 123):
        assert gbi_app._unpack_shared_filter_state(invalid_input) == expected_defaults

    first = gbi_app._unpack_shared_filter_state(None)
    second = gbi_app._unpack_shared_filter_state({})
    assert first["outcome_themes"] is not second["outcome_themes"]
    first["outcome_themes"].append("Mutated")
    assert second["outcome_themes"] == []
    assert gbi_app._unpack_shared_filter_state(None)["outcome_themes"] == []
