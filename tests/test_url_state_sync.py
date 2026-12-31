"""Tests for query-parameter URL state sync and copy-link controls."""

from urllib.parse import parse_qs, quote_plus

import dash
import pytest

import app as gbi_app


def _serialize_component(component):
    if hasattr(component, "to_plotly_json"):
        return _serialize_component(component.to_plotly_json())
    if isinstance(component, dict):
        return {k: _serialize_component(v) for k, v in component.items()}
    if isinstance(component, (list, tuple)):
        return [_serialize_component(v) for v in component]
    return component


def _find_all_components(component, predicate):
    data = _serialize_component(component)
    matches = []

    def _walk(node):
        if isinstance(node, dict):
            if predicate(node):
                matches.append(node)
            for value in node.values():
                _walk(value)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return matches


def _find_by_id(component, target_id):
    matches = _find_all_components(
        component,
        lambda node: node.get("props", {}).get("id") == target_id,
    )
    return matches[0] if matches else None


def test_layout_has_single_location_and_copy_link_controls():
    locations = _find_all_components(
        gbi_app.app.layout,
        lambda node: node.get("type") == "Location",
    )
    assert len(locations) == 1
    assert locations[0]["props"]["id"] == "url"
    assert locations[0]["props"]["refresh"] is False

    view_btn = _find_by_id(gbi_app.app.layout, "copy-view-link-btn")
    pilot_btn = _find_by_id(gbi_app.app.layout, "copy-pilot-link-btn")
    compare_btn = _find_by_id(gbi_app.app.layout, "copy-comparison-link-btn")
    assert view_btn is not None
    assert pilot_btn is not None
    assert compare_btn is not None
    assert view_btn["props"]["color"] == "outline-primary"
    assert pilot_btn["props"]["color"] == "outline-success"
    assert compare_btn["props"]["color"] == "outline-success"
    assert pilot_btn["props"]["disabled"] is True

    assert _find_by_id(gbi_app.app.layout, "copy-pilot-link-feedback") is not None
    assert _find_by_id(gbi_app.app.layout, "copy-comparison-link-feedback") is not None


def test_serialize_omits_defaults_for_concise_url():
    assert (
        gbi_app.serialize_url_state(
            tab=gbi_app.DEFAULT_TAB,
            metric=gbi_app.DEFAULT_METRIC,
            statuses=gbi_app.ALL_STATUSES,
            demos=[],
            funding=[],
            donut=None,
            pilot=None,
            compare=[],
        )
        == ""
    )


def test_serialize_and_parse_roundtrip_all_parameters_and_canonical_order():
    pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    pilot_open = "Los Angeles County, CA (Breathe)"
    if pilot_open not in gbi_app.ALLOWED_JURISDICTIONS:
        pilot_open = pilots[0]
    compare_pair = pilots[:2]
    status_subset = [gbi_app.ALL_STATUSES[0]]
    demo_subset = [gbi_app.ALL_DEMOS[0]]
    funding_subset = [gbi_app.ALL_FUNDING[0]]
    donut_slice = gbi_app.ALL_FUNDING[0]

    query = gbi_app.serialize_url_state(
        tab="tab-2",
        metric="Need_Index",
        statuses=status_subset,
        demos=demo_subset,
        funding=funding_subset,
        evaluated_only=True,
        themes=["Housing Stability", "Food Security"],
        donut=donut_slice,
        pilot=pilot_open,
        compare=compare_pair,
    )
    assert query.startswith("?")

    keys_in_order = []
    for pair in query.lstrip("?").split("&"):
        key = pair.split("=", 1)[0]
        if key not in keys_in_order:
            keys_in_order.append(key)
    assert keys_in_order == list(gbi_app.URL_PARAM_ORDER)

    parsed = gbi_app.parse_url_state(query)
    assert parsed == {
        "tab": "tab-2",
        "metric": "Need_Index",
        "statuses": status_subset,
        "demos": demo_subset,
        "funding": funding_subset,
        "evaluated_only": True,
        "themes": ["Housing Stability", "Food Security"],
        "donut": donut_slice,
        "pilot": pilot_open,
        "compare": compare_pair,
    }


def test_parse_url_state_ignores_invalid_values_and_enforces_max_pins():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    assert len(valid_pilots) >= 5

    raw_query = (
        "?unknown=foo"
        "&tab=invalid-tab"
        "&metric=Lat"
        "&status=NOT_A_STATUS"
        f"&status={gbi_app.ALL_STATUSES[0]}"
        "&demo=NOPE"
        "&funding=FAKE"
        "&donut=FAKE_DONUT"
        "&pilot=Nonexistent%2C+ZZ"
        + "".join(f"&compare={quote_plus(p)}" for p in valid_pilots[:5])
        + "&compare=Fake+City"
    )
    parsed = gbi_app.parse_url_state(raw_query)
    assert parsed["tab"] == gbi_app.DEFAULT_TAB
    assert parsed["metric"] == gbi_app.DEFAULT_METRIC
    assert parsed["statuses"] == [gbi_app.ALL_STATUSES[0]]
    assert parsed["demos"] == []
    assert parsed["funding"] == []
    assert parsed["donut"] is None
    assert parsed["pilot"] is None
    assert len(parsed["compare"]) == gbi_app.MAX_PINNED_PILOTS
    assert parsed["compare"] == valid_pilots[: gbi_app.MAX_PINNED_PILOTS]


def test_parse_url_state_status_all_invalid_falls_back_to_default_while_empty_is_preserved():
    parsed_invalid = gbi_app.parse_url_state("?status=BOGUS_STATUS")
    assert parsed_invalid["statuses"] == list(gbi_app.ALL_STATUSES)

    parsed_empty = gbi_app.parse_url_state("?status=")
    assert parsed_empty["statuses"] == []

    serialized_empty = gbi_app.serialize_url_state(statuses=[])
    assert serialized_empty == "?status="
    assert parse_qs(serialized_empty.lstrip("?"), keep_blank_values=True) == {"status": [""]}


def test_hydrate_state_from_url_populates_controls_drawer_and_comparison_modal():
    pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    query = gbi_app.serialize_url_state(
        tab="tab-market",
        metric="Viability_Score",
        statuses=[gbi_app.ALL_STATUSES[0]],
        demos=[gbi_app.ALL_DEMOS[0]],
        funding=[gbi_app.ALL_FUNDING[0]],
        donut=gbi_app.ALL_FUNDING[0],
        pilot=pilots[0],
        compare=pilots[:2],
    )

    result = gbi_app.hydrate_state_from_url(
        query,
        current_tab=gbi_app.DEFAULT_TAB,
        current_metric=gbi_app.DEFAULT_METRIC,
        current_statuses=gbi_app.ALL_STATUSES,
        current_demos=[],
        current_funding=[],
        current_pilot=None,
        current_offcanvas_open=False,
        current_pinned=[],
        current_modal_open=False,
    )
    (
        next_tab,
        next_metric,
        next_statuses,
        next_demos,
        next_funding,
        next_pilot,
        next_offcanvas_open,
        next_offcanvas_content,
        next_pinned,
        next_modal_open,
        next_evaluated,
        next_themes,
    ) = result

    assert next_tab == "tab-market"
    assert next_metric == "Viability_Score"
    assert next_statuses == [gbi_app.ALL_STATUSES[0]]
    assert next_demos == [gbi_app.ALL_DEMOS[0]]
    assert next_funding == [gbi_app.ALL_FUNDING[0]]
    assert next_pilot == pilots[0]
    assert next_offcanvas_open is True
    assert next_offcanvas_content is not dash.no_update
    assert next_pinned == pilots[:2]
    assert next_modal_open is True
    assert next_evaluated is dash.no_update
    assert next_themes is dash.no_update

    # Legacy ?donut= parameter hydrates into funding-filter when funding is omitted
    donut_only_result = gbi_app.hydrate_state_from_url(
        f"?donut={quote_plus(gbi_app.ALL_FUNDING[0])}",
        current_tab=gbi_app.DEFAULT_TAB,
        current_metric=gbi_app.DEFAULT_METRIC,
        current_statuses=gbi_app.ALL_STATUSES,
        current_demos=[],
        current_funding=[],
        current_pilot=None,
        current_offcanvas_open=False,
        current_pinned=[],
        current_modal_open=False,
    )
    assert donut_only_result[4] == [gbi_app.ALL_FUNDING[0]]


def test_hydrate_and_sync_prevent_callback_loops_and_support_back_navigation():
    pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    query = gbi_app.serialize_url_state(
        tab="tab-2",
        metric="Need_Index",
        statuses=[gbi_app.ALL_STATUSES[0]],
        pilot=pilots[0],
        compare=pilots[:2],
    )

    # Already-synced state produces all no_update in hydration (breaks loops)
    hydrated_same = gbi_app.hydrate_state_from_url(
        query,
        current_tab="tab-2",
        current_metric="Need_Index",
        current_statuses=[gbi_app.ALL_STATUSES[0]],
        current_demos=[],
        current_funding=[],
        current_pilot=pilots[0],
        current_offcanvas_open=True,
        current_pinned=pilots[:2],
        current_modal_open=True,
    )
    assert all(item is dash.no_update for item in hydrated_same)

    # Already-synced URL produces no_update in serialization (breaks loops)
    assert (
        gbi_app.sync_state_to_url(
            active_tab="tab-2",
            selected_metric="Need_Index",
            selected_statuses=[gbi_app.ALL_STATUSES[0]],
            selected_demos=[],
            selected_funding=[],
            donut_funding=None,
            active_jurisdiction=pilots[0],
            offcanvas_is_open=True,
            pinned_pilots=pilots[:2],
            current_search=query,
        )
        is dash.no_update
    )

    # Closing offcanvas removes pilot from serialized URL
    without_pilot = gbi_app.sync_state_to_url(
        active_tab="tab-2",
        selected_metric="Need_Index",
        selected_statuses=[gbi_app.ALL_STATUSES[0]],
        selected_demos=[],
        selected_funding=[],
        donut_funding=None,
        active_jurisdiction=pilots[0],
        offcanvas_is_open=False,
        pinned_pilots=pilots[:2],
        current_search=query,
    )
    assert "pilot=" not in without_pilot
    assert "compare=" in without_pilot

    # Browser Back to default URL ("") closes drawer and modal cleanly
    back_to_default = gbi_app.hydrate_state_from_url(
        "",
        current_tab="tab-2",
        current_metric="Need_Index",
        current_statuses=[gbi_app.ALL_STATUSES[0]],
        current_demos=[],
        current_funding=[],
        current_pilot=pilots[0],
        current_offcanvas_open=True,
        current_pinned=pilots[:2],
        current_modal_open=True,
    )
    assert back_to_default[0] == gbi_app.DEFAULT_TAB
    assert back_to_default[1] == gbi_app.DEFAULT_METRIC
    assert back_to_default[2] == list(gbi_app.ALL_STATUSES)
    assert back_to_default[5] is None
    assert back_to_default[6] is False
    assert back_to_default[8] == []
    assert back_to_default[9] is False


@pytest.mark.parametrize(
    ("active_jurisdiction", "expected_disabled"),
    [
        (None, True),
        ("", True),
        ("Unknown City, ZZ", True),
        (gbi_app.df["Jurisdiction"].dropna().iloc[0], False),
    ],
)
def test_sync_copy_pilot_button_disabled(active_jurisdiction, expected_disabled):
    assert gbi_app.sync_copy_pilot_button_disabled(active_jurisdiction) is expected_disabled
