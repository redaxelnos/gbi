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
        {"Need_Index", "Viability_Score", "Opportunity_Score", "Cohort_Size"}
    )
    assert gbi_app.ALLOWED_STATUSES == frozenset(gbi_app.ALL_STATUSES)
    assert gbi_app.ALLOWED_DEMOS == frozenset(gbi_app.ALL_DEMOS)
    assert gbi_app.ALLOWED_FUNDING == frozenset(gbi_app.ALL_FUNDING)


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

    fig_intake, fig_disb = gbi_app.render_vendor_charts("tab-market", "Active Pilot", None, 99)
    assert fig_intake is not None
    assert fig_disb is not None

    fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
        "Opportunity_Score", None, "scalar", 123, {"points": []}
    )
    assert fig_map is not None
    assert fig_donut is not None
    assert fig_matrix is not None


def test_update_dashboards_rejects_non_allowlisted_metric_columns():
    for bad_metric in ("INVALID_COLUMN", "Lat", "Lon", None, 999):
        fig_map, fig_donut, fig_matrix = gbi_app.update_dashboards(
            bad_metric, gbi_app.ALL_STATUSES, [], [], None
        )
        assert fig_map is not None
        assert fig_donut is not None
        assert fig_matrix is not None
        colorbar_title = fig_map.layout.coloraxis.colorbar.title.text
        assert colorbar_title == gbi_app.METRIC_LEGEND_LABELS["Opportunity_Score"]
        assert colorbar_title != "Value"


def test_pinned_pilot_store_malformed_values_are_sanitized():
    assert gbi_app.sanitize_pinned_pilots(12345) == []
    assert gbi_app.sanitize_pinned_pilots({"pilot": "Stockton, CA"}) == []
    assert gbi_app.sanitize_pinned_pilots(
        ["Stockton, CA", 12345, None, "", "Stockton, CA", "Oakland, CA"]
    ) == ["Stockton, CA", "Oakland, CA"]

    pinned, message = gbi_app.update_pinned_pilots_list(12345, "toggle", "Stockton, CA")
    assert pinned == ["Stockton, CA"]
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
