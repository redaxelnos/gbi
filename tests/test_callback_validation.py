"""Unit and dynamic HTTP tests for shared server-side Dash callback validation helpers."""

import importlib
import sys
from pathlib import Path
from unittest.mock import patch

import dash
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

gbi_app = importlib.import_module("app")


def _find_callback_output_key(required_substrings: tuple[str, ...]) -> str:
    """Locate the registered Dash callback_map key matching all required substrings."""
    for key in gbi_app.app.callback_map:
        if all(sub in key for sub in required_substrings):
            return key
    raise AssertionError(f"No registered callback matching {required_substrings!r}")


def _build_dash_payload(
    output_key: str, input_overrides: dict, state_overrides: dict | None = None
):
    """Build a valid /_dash-update-component JSON payload from app.callback_map metadata."""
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
        if isinstance(inp["id"], str) and '["ALL"]' in inp["id"]:
            inputs.append(input_overrides.get(key, []))
            if key in input_overrides:
                changed.append(key)
            continue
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
        "changedPropIds": changed
        or ([f"{inputs[0]['id']}.{inputs[0]['property']}"] if inputs else []),
        "state": state,
    }


def test_module_level_allowlists_match_dataset_and_metrics():
    assert gbi_app.ALLOWED_METRICS == frozenset(
        {
            "Need_Index",
            "Viability_Score",
            "Opportunity_Score",
            "Cohort_Size",
            "Effectiveness_Score",
        }
    )
    assert gbi_app.ALLOWED_STATUSES == frozenset(gbi_app.ALL_STATUSES)
    assert gbi_app.ALLOWED_DEMOS == frozenset(gbi_app.ALL_DEMOS)
    assert gbi_app.ALLOWED_FUNDING == frozenset(gbi_app.ALL_FUNDING)
    assert gbi_app.ALLOWED_JURISDICTIONS == frozenset(
        gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    )


@pytest.mark.parametrize(
    ("raw_values", "expected"),
    [
        (None, []),
        ("Active Pilot", []),
        (123, []),
        ({"Active Pilot": True}, []),
        ([], []),
        (["INVALID_STATUS"], []),
        (["Active Pilot", "INVALID_STATUS", 42, None], ["Active Pilot"]),
        (("Active Pilot", "Completed", "Active Pilot"), ["Active Pilot", "Completed"]),
    ],
)
def test_normalize_filter_values(raw_values, expected):
    assert gbi_app.normalize_filter_values(raw_values, gbi_app.ALLOWED_STATUSES) == expected


@pytest.mark.parametrize(
    ("raw_metric", "expected"),
    [
        ("Need_Index", "Need_Index"),
        ("Viability_Score", "Viability_Score"),
        ("Opportunity_Score", "Opportunity_Score"),
        ("Cohort_Size", "Cohort_Size"),
        ("INVALID_COLUMN", "Opportunity_Score"),
        ("Lat", "Opportunity_Score"),
        ("Lon", "Opportunity_Score"),
        (None, "Opportunity_Score"),
        (123, "Opportunity_Score"),
        (["Need_Index"], "Opportunity_Score"),
    ],
)
def test_validate_metric(raw_metric, expected):
    assert gbi_app.validate_metric(raw_metric) == expected


@pytest.mark.parametrize(
    ("click_data", "kwargs", "expected"),
    [
        (None, {"field": "label"}, None),
        ("not-a-dict", {"field": "label"}, None),
        ({}, {"field": "label"}, None),
        ({"points": None}, {"field": "label"}, None),
        ({"points": []}, {"field": "label"}, None),
        ({"points": ["not-a-dict"]}, {"field": "label"}, None),
        ({"points": [{}]}, {"field": "label"}, None),
        ({"points": [{"label": "   "}]}, {"field": "label"}, None),
        ({"points": [{"label": 123}]}, {"field": "label"}, None),
        ({"points": [{"label": "Public ARPA"}]}, {"field": "label"}, "Public ARPA"),
        ({"points": [{"hovertext": "Stockton, CA"}]}, {"field": "hovertext"}, "Stockton, CA"),
        ({"points": [{"customdata": []}]}, {"customdata_index": 0}, None),
        ({"points": [{"customdata": "scalar"}]}, {"customdata_index": 0}, None),
        ({"points": [{"customdata": [42]}]}, {"customdata_index": 0}, None),
        ({"points": [{"customdata": ["Stockton, CA"]}]}, {"customdata_index": 0}, "Stockton, CA"),
    ],
)
def test_extract_click_value(click_data, kwargs, expected):
    assert gbi_app.extract_click_value(click_data, **kwargs) == expected


def test_callbacks_handle_none_and_scalar_filters_without_type_error():
    fig, status_msg, alert_msg = gbi_app.render_vendor_chart("tab-market", None, "scalar", 42)
    assert fig is not None
    assert status_msg == ""
    assert alert_msg != ""

    malformed_state = {"statuses": "Active Pilot", "demos": None, "funding": 99}
    fig_intake, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", malformed_state
    )
    fig_disb, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", malformed_state
    )
    assert fig_intake is not None
    assert fig_disb is not None

    fig_map, fig_donut, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", None, "scalar", 123, 0, "tab-1", donut_funding={"points": []}
    )
    assert fig_map is not None
    assert fig_donut is not None
    assert fig_matrix is not None


def test_update_dashboards_rejects_non_allowlisted_metric_columns():
    for bad_metric in ("INVALID_COLUMN", "Lat", "Lon", None, 999):
        fig_map, fig_donut, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
            bad_metric, gbi_app.ALL_STATUSES, [], [], 0, "tab-1"
        )
        assert fig_map is not None
        assert fig_donut is not None
        assert fig_matrix is not None
        colorbar_title = fig_map.layout.coloraxis.colorbar.title.text
        assert colorbar_title == gbi_app.METRIC_LEGEND_LABELS["Opportunity_Score"]
        assert colorbar_title != "Value"


def test_pinned_pilot_store_malformed_values_are_sanitized():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    assert len(valid_pilots) >= 2

    assert gbi_app.sanitize_pinned_pilots(12345) == []
    assert gbi_app.sanitize_pinned_pilots({"pilot": valid_pilots[0]}) == []
    assert gbi_app.sanitize_pinned_pilots(
        [valid_pilots[0], 12345, None, "", valid_pilots[0], valid_pilots[1]]
    ) == [valid_pilots[0], valid_pilots[1]]

    pinned, message = gbi_app.update_pinned_pilots_list(12345, "toggle", valid_pilots[0])
    assert pinned == [valid_pilots[0]]
    assert message is None


def test_display_click_data_ignores_malformed_and_unknown_markers():
    for trigger_id, map_click, matrix_click in [
        ("gbi-map", {"points": []}, None),
        ("gbi-map", {"points": [{"hovertext": "INVALID_MARKER"}]}, None),
        ("gbi-map", "malformed", None),
        ("risk-matrix", None, {"points": []}),
        ("risk-matrix", None, {"points": [{"customdata": []}]}),
        ("risk-matrix", None, {"points": [{"customdata": ["INVALID_MARKER"]}]}),
    ]:
        fake_ctx = type("Ctx", (), {"triggered_id": trigger_id})()
        with patch.object(gbi_app, "ctx", fake_ctx):
            is_open, content = gbi_app.display_click_data(map_click, matrix_click, False)
        assert is_open is False
        assert content is dash.no_update


def test_http_dash_update_component_malformed_payloads_return_non_500():
    server = gbi_app.app.server
    prev_testing = server.testing
    server.testing = False
    try:
        client = server.test_client()

        # 1. Vendor chart callback with status-filter.value = None and tabs.active_tab = "tab-market"
        vendor_key = _find_callback_output_key(("vendor-bar-chart.figure",))
        vendor_payload = _build_dash_payload(
            vendor_key,
            {
                "tabs.active_tab": "tab-market",
                "status-filter.value": None,
                "demo-filter.value": None,
                "funding-filter.value": None,
            },
        )
        vendor_resp = client.post("/_dash-update-component", json=vendor_payload)
        assert vendor_resp.status_code == 200

        # 2. Dashboards callback with INVALID_COLUMN and with non-dropdown column "Lat"
        dash_key = _find_callback_output_key(
            ("gbi-map.figure", "funding-donut.figure", "risk-matrix.figure")
        )
        for bad_metric in ("INVALID_COLUMN", "Lat"):
            dash_payload = _build_dash_payload(
                dash_key,
                {
                    "metric-toggle.value": bad_metric,
                    "status-filter.value": gbi_app.ALL_STATUSES,
                    "demo-filter.value": [],
                    "funding-filter.value": [],
                    "funding-donut.clickData": None,
                    "reset-chart-btn.n_clicks": 0,
                },
            )
            dash_resp = client.post("/_dash-update-component", json=dash_payload)
            assert dash_resp.status_code == 200
            body = dash_resp.get_json()
            map_fig = body["response"]["gbi-map"]["figure"]
            colorbar_title = (
                map_fig.get("layout", {})
                .get("coloraxis", {})
                .get("colorbar", {})
                .get("title", {})
                .get("text")
            )
            assert colorbar_title == gbi_app.METRIC_LEGEND_LABELS["Opportunity_Score"]
            assert colorbar_title != "Value"

        # 3. Dashboards callback with funding-donut.clickData = {"points": []}
        donut_empty_payload = _build_dash_payload(
            dash_key,
            {
                "metric-toggle.value": "Opportunity_Score",
                "status-filter.value": gbi_app.ALL_STATUSES,
                "demo-filter.value": [],
                "funding-filter.value": [],
                "funding-donut.clickData": {"points": []},
                "reset-chart-btn.n_clicks": 0,
            },
        )
        donut_resp = client.post("/_dash-update-component", json=donut_empty_payload)
        assert donut_resp.status_code == 200

        # 4. Offcanvas click callback with INVALID_MARKER and with {"points": []}
        click_key = _find_callback_output_key(
            ("offcanvas-details.is_open", "offcanvas-content.children")
        )
        for click_val in (
            {"points": [{"hovertext": "INVALID_MARKER"}]},
            {"points": []},
        ):
            click_payload = _build_dash_payload(
                click_key,
                {
                    "gbi-map.clickData": click_val,
                    "risk-matrix.clickData": None,
                    "datatable-interactivity.active_cell": None,
                },
                {
                    "offcanvas-details.is_open": False,
                    "datatable-interactivity.derived_viewport_data": None,
                    "datatable-interactivity.data": None,
                },
            )
            click_resp = client.post("/_dash-update-component", json=click_payload)
            assert click_resp.status_code == 200
    finally:
        server.testing = prev_testing


@pytest.mark.parametrize(
    ("raw_value", "expected"),
    [
        (None, []),
        (12345, []),
        (True, []),
        (False, []),
        ({"Stockton, CA": True}, []),
        ("Stockton, CA", []),
        ([], []),
        (["NONEXISTENT_CITY", "FAKE_PILOT"], []),
    ],
)
def test_sanitize_pinned_pilots_rejects_non_iterables_and_unknowns(raw_value, expected):
    assert gbi_app.sanitize_pinned_pilots(raw_value) == expected


def test_sanitize_pinned_pilots_deduplicates_filters_mixed_types_and_caps_max_pins():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    assert len(valid_pilots) >= gbi_app.MAX_PINNED_PILOTS + 2

    mixed = [
        valid_pilots[0],
        "NONEXISTENT_CITY",
        42,
        None,
        True,
        {"nested": "dict"},
        valid_pilots[0],
        valid_pilots[1],
    ]
    assert gbi_app.sanitize_pinned_pilots(mixed) == [valid_pilots[0], valid_pilots[1]]

    # Duplicates collapse to a single pin
    assert gbi_app.sanitize_pinned_pilots([valid_pilots[0]] * 20) == [valid_pilots[0]]

    # Lists and tuples larger than MAX_PINNED_PILOTS are sliced to MAX_PINNED_PILOTS
    over_limit = valid_pilots[: gbi_app.MAX_PINNED_PILOTS + 2]
    assert gbi_app.sanitize_pinned_pilots(over_limit) == valid_pilots[: gbi_app.MAX_PINNED_PILOTS]
    assert (
        gbi_app.sanitize_pinned_pilots(tuple(over_limit))
        == valid_pilots[: gbi_app.MAX_PINNED_PILOTS]
    )

    # Non-positive max_pins returns empty list
    assert gbi_app.sanitize_pinned_pilots(valid_pilots[:2], max_pins=0) == []


def test_update_pinned_pilots_list_sanitizes_inputs_and_preserves_limit_warning():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()

    # Non-iterable pinned_pilots must not raise TypeError
    for bad_store in (None, 12345, True, {"a": 1}, valid_pilots[0]):
        updated, msg = gbi_app.update_pinned_pilots_list(bad_store, "toggle", valid_pilots[0])
        assert updated == [valid_pilots[0]]
        assert msg is None

        cleared, clear_msg = gbi_app.update_pinned_pilots_list(bad_store, "clear")
        assert cleared == []
        assert clear_msg is None

        removed, remove_msg = gbi_app.update_pinned_pilots_list(
            bad_store, "remove", valid_pilots[0]
        )
        assert removed == []
        assert remove_msg is None

    # Unknown jurisdiction is ignored on toggle
    updated, msg = gbi_app.update_pinned_pilots_list(
        [valid_pilots[0]], "toggle", "NONEXISTENT_CITY"
    )
    assert updated == [valid_pilots[0]]
    assert msg is None

    # 4 valid unique jurisdictions + 5th valid jurisdiction preserves limit warning
    four_valid = valid_pilots[: gbi_app.MAX_PINNED_PILOTS]
    fifth_valid = valid_pilots[gbi_app.MAX_PINNED_PILOTS]
    updated, msg = gbi_app.update_pinned_pilots_list(four_valid, "toggle", fifth_valid)
    assert updated == four_valid
    assert msg is not None
    assert "Comparison limit reached" in msg

    # Duplicate/over-limit store payloads are sanitized before toggling
    updated_dup, msg_dup = gbi_app.update_pinned_pilots_list(
        [valid_pilots[0]] * 20, "toggle", valid_pilots[1]
    )
    assert updated_dup == [valid_pilots[0], valid_pilots[1]]
    assert msg_dup is None


def test_sync_and_comparison_helpers_sanitize_untrusted_store_payloads():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    fake_20 = [f"NONEXISTENT_MARKER_{i}" for i in range(20)]
    dup_20 = [valid_pilots[0]] * 20
    over_limit = valid_pilots[: gbi_app.MAX_PINNED_PILOTS + 2]

    # Non-iterable and 20 fake markers render placeholder span (not a list of chips)
    for payload in (12345, None, True, {"x": 1}, fake_20):
        chips = gbi_app.build_comparison_tray_chips(payload)
        assert not isinstance(chips, list)
        modal_body = gbi_app.build_comparison_modal_body(payload)
        assert modal_body.to_plotly_json()["type"] == "Alert"

    # 20 duplicates deduplicate to 1 pin -> modal shows <2 pilots alert
    ui_dup = gbi_app.sync_pinned_comparison_ui(dup_20, valid_pilots[0], None)
    assert ui_dup[3] == f"1 / {gbi_app.MAX_PINNED_PILOTS} pinned"
    assert ui_dup[5] == f"1 / {gbi_app.MAX_PINNED_PILOTS}"
    assert isinstance(ui_dup[7], list)
    assert len(ui_dup[7]) == 1
    assert ui_dup[10] is True  # compare button disabled with only 1 unique pin
    assert ui_dup[12].to_plotly_json()["type"] == "Alert"

    # More than MAX_PINNED_PILOTS valid jurisdictions are capped to MAX_PINNED_PILOTS
    ui_over = gbi_app.sync_pinned_comparison_ui(over_limit, valid_pilots[0], None)
    assert ui_over[3] == f"{gbi_app.MAX_PINNED_PILOTS} / {gbi_app.MAX_PINNED_PILOTS} pinned"
    assert isinstance(ui_over[7], list)
    assert len(ui_over[7]) == gbi_app.MAX_PINNED_PILOTS


def test_http_pinned_pilots_store_sanitization_and_bounds():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    server = gbi_app.app.server
    prev_testing = server.testing
    server.testing = False
    try:
        client = server.test_client()

        # 1. Non-iterable pinned-pilots-store.data to manage_pinned_pilots returns HTTP 200 (not 500)
        manage_key = _find_callback_output_key(
            ("pinned-pilots-store.data", "pin-limit-message-store.data")
        )
        manage_payload = _build_dash_payload(
            manage_key,
            {"offcanvas-pin-btn.n_clicks": 1},
            {
                "active-jurisdiction-store.data": valid_pilots[0],
                "pinned-pilots-store.data": 12345,
            },
        )
        resp_type = client.post("/_dash-update-component", json=manage_payload)
        assert resp_type.status_code == 200
        assert resp_type.get_json()["response"]["pinned-pilots-store"]["data"] == [valid_pilots[0]]

        # 2. 20 nonexistent markers to sync_pinned_comparison_ui must not render > MAX_PINNED_PILOTS chips
        sync_key = _find_callback_output_key(
            ("comparison-tray-chips.children", "comparison-modal-body.children")
        )
        fake_payload = _build_dash_payload(
            sync_key,
            {
                "pinned-pilots-store.data": [f"FAKE_MARKER_{i}" for i in range(20)],
                "active-jurisdiction-store.data": None,
                "pin-limit-message-store.data": None,
            },
        )
        resp_fake = client.post("/_dash-update-component", json=fake_payload)
        assert resp_fake.status_code == 200
        fake_response = resp_fake.get_json()["response"]
        assert not isinstance(fake_response["comparison-tray-chips"]["children"], list)
        assert fake_response["comparison-modal-body"]["children"]["type"] == "Alert"

        # 3. 20 duplicates of a valid jurisdiction must deduplicate to 1 pin (modal shows <2 pilots alert)
        dup_payload = _build_dash_payload(
            sync_key,
            {
                "pinned-pilots-store.data": [valid_pilots[0]] * 20,
                "active-jurisdiction-store.data": valid_pilots[0],
                "pin-limit-message-store.data": None,
            },
        )
        resp_dup = client.post("/_dash-update-component", json=dup_payload)
        assert resp_dup.status_code == 200
        dup_response = resp_dup.get_json()["response"]
        assert len(dup_response["comparison-tray-chips"]["children"]) == 1
        assert dup_response["comparison-modal-body"]["children"]["type"] == "Alert"

        # 4. toggle_comparison_modal with 20 duplicates of 1 valid jurisdiction stays closed (False)
        modal_key = _find_callback_output_key(("comparison-modal.is_open",))
        modal_dup_payload = _build_dash_payload(
            modal_key,
            {
                "open-compare-modal-btn.n_clicks": 1,
                "close-compare-modal-btn.n_clicks": 0,
                "pinned-pilots-store.data": [valid_pilots[0]] * 20,
            },
            {"comparison-modal.is_open": False},
        )
        modal_dup_payload["changedPropIds"] = ["open-compare-modal-btn.n_clicks"]
        resp_modal = client.post("/_dash-update-component", json=modal_dup_payload)
        assert resp_modal.status_code == 200
        assert resp_modal.get_json()["response"]["comparison-modal"]["is_open"] is False

        # 5. Over-limit list of valid unique jurisdictions is capped to MAX_PINNED_PILOTS chips
        over_payload = _build_dash_payload(
            sync_key,
            {
                "pinned-pilots-store.data": valid_pilots[: gbi_app.MAX_PINNED_PILOTS + 3],
                "active-jurisdiction-store.data": valid_pilots[0],
                "pin-limit-message-store.data": None,
            },
        )
        resp_over = client.post("/_dash-update-component", json=over_payload)
        assert resp_over.status_code == 200
        over_chips = resp_over.get_json()["response"]["comparison-tray-chips"]["children"]
        assert isinstance(over_chips, list)
        assert len(over_chips) == gbi_app.MAX_PINNED_PILOTS
    finally:
        server.testing = prev_testing
