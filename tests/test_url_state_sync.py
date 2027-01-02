"""Tests for query-parameter URL state sync and copy-link controls."""

import json
import shutil
import subprocess
from pathlib import Path
from urllib.parse import parse_qs, quote_plus

import dash
import pytest

import app as gbi_app

REPO_ROOT = Path(__file__).resolve().parent.parent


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
            payment_range=gbi_app.DEFAULT_PAYMENT_RANGE,
            include_unspecified=True,
            cohort_range=gbi_app.DEFAULT_COHORT_RANGE,
            launch_year_range=gbi_app.DEFAULT_LAUNCH_YEAR_RANGE,
            primary_view=gbi_app.DEFAULT_PRIMARY_VIEW,
            partner_layer=gbi_app.DEFAULT_PARTNER_LAYER,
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
        payment_range=[500, 900],
        include_unspecified=False,
        cohort_range=[100, 2000],
        launch_year_range=[2020, 2025],
        primary_view="timeline",
        partner_layer="Disbursement_Partner",
        states=["NC", "VA"],
        preemption=["Moderate Scrutiny"],
        waiver=["Elevated"],
    )
    assert query.startswith("?")

    keys_in_order = []
    for pair in query.lstrip("?").split("&"):
        key = pair.split("=", 1)[0]
        if key not in keys_in_order:
            keys_in_order.append(key)
    assert len(gbi_app.URL_PARAM_ORDER) == 19
    assert keys_in_order == list(gbi_app.URL_PARAM_ORDER)

    parsed = gbi_app.parse_url_state(query)
    assert parsed == {
        "tab": "tab-2",
        "metric": "Need_Index",
        "statuses": status_subset,
        "states": ["NC", "VA"],
        "preemption": ["Moderate Scrutiny"],
        "waiver": ["Elevated"],
        "demos": demo_subset,
        "funding": funding_subset,
        "evaluated_only": True,
        "themes": ["Housing Stability", "Food Security"],
        "donut": donut_slice,
        "pilot": pilot_open,
        "compare": compare_pair,
        "payment_range": [500, 900],
        "include_unspecified": False,
        "cohort_range": [100, 2000],
        "launch_year_range": [2020, 2025],
        "primary_view": "timeline",
        "partner_layer": "Disbursement_Partner",
    }


def test_parse_url_state_ignores_invalid_values_and_enforces_max_pins():
    valid_pilots = gbi_app.df["Jurisdiction"].dropna().unique().tolist()
    assert len(valid_pilots) >= 5

    raw_query = (
        "?unknown=foo"
        "&tab=invalid-tab"
        "&view=invalid-view"
        "&partner=Invalid_Partner"
        "&metric=Lat"
        "&status=NOT_A_STATUS"
        f"&status={gbi_app.ALL_STATUSES[0]}"
        "&demo=NOPE"
        "&funding=FAKE"
        "&payment=bad-range"
        "&unspecified=maybe"
        "&cohort=999999-1"
        "&years=2035-1990"
        "&donut=FAKE_DONUT"
        "&pilot=Nonexistent%2C+ZZ"
        + "".join(f"&compare={quote_plus(p)}" for p in valid_pilots[:5])
        + "&compare=Fake+City"
    )
    parsed = gbi_app.parse_url_state(raw_query)
    assert parsed["tab"] == gbi_app.DEFAULT_TAB
    assert parsed["primary_view"] == gbi_app.DEFAULT_PRIMARY_VIEW
    assert parsed["partner_layer"] == gbi_app.DEFAULT_PARTNER_LAYER
    assert parsed["metric"] == gbi_app.DEFAULT_METRIC
    assert parsed["statuses"] == [gbi_app.ALL_STATUSES[0]]
    assert parsed["demos"] == []
    assert parsed["funding"] == []
    assert parsed["payment_range"] == list(gbi_app.DEFAULT_PAYMENT_RANGE)
    assert parsed["include_unspecified"] is True
    assert parsed["cohort_range"] == [gbi_app.COHORT_RANGE_MIN, gbi_app.COHORT_RANGE_MAX]
    assert parsed["launch_year_range"] == [gbi_app.LAUNCH_YEAR_MIN, gbi_app.LAUNCH_YEAR_MAX]
    assert parsed["donut"] is None
    assert parsed["pilot"] is None
    assert len(parsed["compare"]) == gbi_app.MAX_PINNED_PILOTS
    assert parsed["compare"] == valid_pilots[: gbi_app.MAX_PINNED_PILOTS]


def test_parse_and_serialize_clamps_ranges_and_normalizes_boolean_flag():
    clamped = gbi_app.parse_url_state(
        "?payment=100-750&cohort=50000-500&years=2024-2010&unspecified=false"
    )
    assert clamped["payment_range"] == [gbi_app.PAYMENT_RANGE_MIN, 750]
    assert clamped["cohort_range"] == [500, gbi_app.COHORT_RANGE_MAX]
    assert clamped["launch_year_range"] == [gbi_app.LAUNCH_YEAR_MIN, 2024]
    assert clamped["include_unspecified"] is False

    # Out-of-bounds values that clamp back to full default bounds are omitted on serialize
    assert (
        gbi_app.serialize_url_state(
            payment_range=[0, 5000],
            include_unspecified=True,
            cohort_range=[0, 99999],
            launch_year_range=[1900, 2099],
            primary_view="bogus",
            partner_layer="bogus",
        )
        == ""
    )

    # Outcomes Synthesis primary view round-trips cleanly
    outcomes_query = gbi_app.serialize_url_state(primary_view="outcomes")
    assert outcomes_query == "?view=outcomes"
    assert gbi_app.parse_url_state(outcomes_query)["primary_view"] == "outcomes"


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
        payment_range=[450, 850],
        include_unspecified=False,
        cohort_range=[200, 3000],
        launch_year_range=[2021, 2026],
        primary_view="timeline",
        partner_layer="Disbursement_Partner",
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
        current_payment_range=gbi_app.DEFAULT_PAYMENT_RANGE,
        current_include_unspecified=True,
        current_cohort_range=gbi_app.DEFAULT_COHORT_RANGE,
        current_launch_year_range=gbi_app.DEFAULT_LAUNCH_YEAR_RANGE,
        current_primary_view=gbi_app.DEFAULT_PRIMARY_VIEW,
        current_partner_layer=gbi_app.DEFAULT_PARTNER_LAYER,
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
        next_payment_range,
        next_include_unspecified,
        next_cohort_range,
        next_launch_year_range,
        next_primary_view,
        next_partner_layer,
        next_states,
        next_preemption,
        next_waiver,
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
    assert next_payment_range == [450, 850]
    assert next_include_unspecified is False
    assert next_cohort_range == [200, 3000]
    assert next_launch_year_range == [2021, 2026]
    assert next_primary_view == "timeline"
    assert next_partner_layer == "Disbursement_Partner"
    assert next_states is dash.no_update
    assert next_preemption is dash.no_update
    assert next_waiver is dash.no_update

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
        payment_range=[500, 900],
        include_unspecified=False,
        cohort_range=[100, 2000],
        launch_year_range=[2020, 2025],
        primary_view="timeline",
        partner_layer="Disbursement_Partner",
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
        current_payment_range=[500, 900],
        current_include_unspecified=False,
        current_cohort_range=[100, 2000],
        current_launch_year_range=[2020, 2025],
        current_primary_view="timeline",
        current_partner_layer="Disbursement_Partner",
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
            payment_range=[500, 900],
            include_unspecified=False,
            cohort_range=[100, 2000],
            launch_year_range=[2020, 2025],
            primary_view="timeline",
            partner_layer="Disbursement_Partner",
            current_search=query,
        )
        is dash.no_update
    )

    # Closing offcanvas removes pilot from serialized URL while preserving other filters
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
        payment_range=[500, 900],
        include_unspecified=False,
        cohort_range=[100, 2000],
        launch_year_range=[2020, 2025],
        primary_view="timeline",
        partner_layer="Disbursement_Partner",
        current_search=query,
    )
    assert "pilot=" not in without_pilot
    assert "compare=" in without_pilot
    assert "payment=500-900" in without_pilot
    assert "unspecified=0" in without_pilot
    assert "cohort=100-2000" in without_pilot
    assert "years=2020-2025" in without_pilot
    assert "view=timeline" in without_pilot
    assert "partner=Disbursement_Partner" in without_pilot

    # Browser Back to default URL ("") closes drawer/modal and resets all 14 controls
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
        current_payment_range=[500, 900],
        current_include_unspecified=False,
        current_cohort_range=[100, 2000],
        current_launch_year_range=[2020, 2025],
        current_primary_view="timeline",
        current_partner_layer="Disbursement_Partner",
    )
    assert back_to_default[0] == gbi_app.DEFAULT_TAB
    assert back_to_default[1] == gbi_app.DEFAULT_METRIC
    assert back_to_default[2] == list(gbi_app.ALL_STATUSES)
    assert back_to_default[5] is None
    assert back_to_default[6] is False
    assert back_to_default[8] == []
    assert back_to_default[9] is False
    assert back_to_default[10] is dash.no_update
    assert back_to_default[11] is dash.no_update
    assert back_to_default[12] == list(gbi_app.DEFAULT_PAYMENT_RANGE)
    assert back_to_default[13] is True
    assert back_to_default[14] == list(gbi_app.DEFAULT_COHORT_RANGE)
    assert back_to_default[15] == list(gbi_app.DEFAULT_LAUNCH_YEAR_RANGE)
    assert back_to_default[16] == gbi_app.DEFAULT_PRIMARY_VIEW
    assert back_to_default[17] == gbi_app.DEFAULT_PARTNER_LAYER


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


def test_clipboard_copy_handlers_report_errors_and_reset_on_url_change():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node executable not available")

    a11y_js_path = REPO_ROOT / "assets" / "a11y.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");

const code = fs.readFileSync(process.argv[1], "utf8");

function createEnv({ clipboardBehavior, execCommandBehavior }) {
  const appended = [];
  const body = {
    appendChild(el) {
      el.parentNode = body;
      appended.push(el);
    },
    removeChild(el) {
      el.parentNode = null;
      const idx = appended.indexOf(el);
      if (idx >= 0) appended.splice(idx, 1);
    },
  };
  const doc = {
    readyState: "complete",
    body,
    getElementById: () => null,
    querySelectorAll: () => [],
    addEventListener: () => {},
    createElement: () => ({
      value: "",
      style: {},
      setAttribute() {},
      select() {},
      parentNode: null,
    }),
    execCommand(cmd) {
      if (execCommandBehavior === "throw") {
        throw new Error("execCommand blocked");
      }
      return execCommandBehavior === "true" && cmd === "copy";
    },
  };

  let nav = {};
  if (clipboardBehavior === "resolve") {
    nav = { clipboard: { writeText: () => Promise.resolve() } };
  } else if (clipboardBehavior === "reject") {
    nav = { clipboard: { writeText: () => Promise.reject(new Error("denied")) } };
  }

  const NO_UPDATE = "__NO_UPDATE__";
  const win = {
    location: { origin: "https://example.org", pathname: "/", search: "?view=timeline" },
    dash_clientside: { no_update: NO_UPDATE, callback_context: { triggered: [] } },
  };
  const sandbox = {
    window: win,
    document: doc,
    navigator: nav,
    MutationObserver: class {
      observe() {}
    },
    Promise,
  };
  vm.runInNewContext(code, sandbox);
  return { win, appended, NO_UPDATE };
}

(async () => {
  const results = {};

  // 1. Both clipboard API and execCommand fail -> error state on all 3 copy handlers
  {
    const { win, appended } = createEnv({
      clipboardBehavior: "reject",
      execCommandBehavior: "false",
    });
    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-view-link-btn.n_clicks" }],
    };
    results.viewFail = await win.dash_clientside.gbiUrl.copyViewLink(1, "?view=timeline");

    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-pilot-link-btn.n_clicks" }],
    };
    results.pilotFail = await win.dash_clientside.gbiUrl.copyPilotLink(
      1,
      "Austin, TX",
      true,
      "?view=timeline"
    );

    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-comparison-link-btn.n_clicks" }],
    };
    results.compareFail = await win.dash_clientside.gbiUrl.copyComparisonLink(
      1,
      ["Austin, TX", "Denver, CO"],
      true,
      "?view=timeline"
    );
    results.leakedNodesAfterFalse = appended.length;
  }

  // 2. execCommand throws -> textarea cleaned up and failure reported
  {
    const { win, appended } = createEnv({
      clipboardBehavior: "none",
      execCommandBehavior: "throw",
    });
    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-view-link-btn.n_clicks" }],
    };
    results.viewThrowFail = await win.dash_clientside.gbiUrl.copyViewLink(1, "?payment=500-900");
    results.leakedNodesAfterThrow = appended.length;
  }

  // 3. Clipboard API resolves -> Link copied on all 3 handlers
  {
    const { win } = createEnv({
      clipboardBehavior: "resolve",
      execCommandBehavior: "false",
    });
    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-view-link-btn.n_clicks" }],
    };
    results.viewSuccess = await win.dash_clientside.gbiUrl.copyViewLink(1, "?view=timeline");

    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-pilot-link-btn.n_clicks" }],
    };
    results.pilotSuccess = await win.dash_clientside.gbiUrl.copyPilotLink(
      1,
      "Austin, TX",
      true,
      "?view=timeline"
    );

    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-comparison-link-btn.n_clicks" }],
    };
    results.compareSuccess = await win.dash_clientside.gbiUrl.copyComparisonLink(
      1,
      ["Austin, TX", "Denver, CO"],
      true,
      "?view=timeline"
    );
  }

  // 4. Clipboard API rejects but execCommand fallback succeeds -> Link copied
  {
    const { win } = createEnv({
      clipboardBehavior: "reject",
      execCommandBehavior: "true",
    });
    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "copy-view-link-btn.n_clicks" }],
    };
    results.fallbackSuccess = await win.dash_clientside.gbiUrl.copyViewLink(1, "?view=timeline");
  }

  // 5. url.search trigger resets all 3 copy controls
  {
    const { win } = createEnv({
      clipboardBehavior: "resolve",
      execCommandBehavior: "true",
    });
    win.dash_clientside.callback_context = {
      triggered: [{ prop_id: "url.search" }],
    };
    results.viewReset = await win.dash_clientside.gbiUrl.copyViewLink(1, "?payment=500-900");
    results.pilotReset = await win.dash_clientside.gbiUrl.copyPilotLink(
      1,
      "Austin, TX",
      true,
      "?payment=500-900"
    );
    results.compareReset = await win.dash_clientside.gbiUrl.copyComparisonLink(
      1,
      ["Austin, TX", "Denver, CO"],
      true,
      "?payment=500-900"
    );
  }

  console.log(JSON.stringify(results));
})();
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(a11y_js_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    out = json.loads(proc.stdout)

    # Failure cases never show "Link copied" and instruct user to use address bar
    assert out["viewFail"][0][1] != "Link copied"
    assert "Copy failed" in out["viewFail"][0][1]
    assert "address bar" in out["viewFail"][1].lower()

    assert out["pilotFail"][0][1] == "Copy failed"
    assert "Copy failed" in out["pilotFail"][1]["props"]["children"][1]
    assert "address bar" in out["pilotFail"][2].lower()

    assert out["compareFail"][0][1] == "Copy failed"
    assert "Copy failed" in out["compareFail"][1]["props"]["children"][1]
    assert "address bar" in out["compareFail"][2].lower()

    assert out["viewThrowFail"][0][1] != "Link copied"
    assert "Copy failed" in out["viewThrowFail"][0][1]
    assert out["leakedNodesAfterFalse"] == 0
    assert out["leakedNodesAfterThrow"] == 0

    # Success cases show "Link copied"
    assert out["viewSuccess"][0][1] == "Link copied"
    assert out["pilotSuccess"][0][1] == "Link copied"
    assert out["pilotSuccess"][1]["props"]["children"][1] == "Link copied"
    assert out["compareSuccess"][0][1] == "Link copied"
    assert out["compareSuccess"][1]["props"]["children"][1] == "Link copied"
    assert out["fallbackSuccess"][0][1] == "Link copied"

    # url.search resets all 3 buttons to default labels
    assert out["viewReset"][0][1] == "Copy View Link"
    assert out["viewReset"][1] == "__NO_UPDATE__"
    assert out["pilotReset"][0][1] == "Copy Pilot Link"
    assert out["pilotReset"][1] is None
    assert out["pilotReset"][2] == "__NO_UPDATE__"
    assert out["compareReset"][0][1] == "Copy Comparison Link"
    assert out["compareReset"][1] is None
    assert out["compareReset"][2] == "__NO_UPDATE__"
