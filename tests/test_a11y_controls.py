"""Tests for keyboard program selection, DataTable drawer activation, and funding filter sync."""

import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from unittest.mock import patch

import dash
import pytest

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


def test_a11y_js_filters_hover_mutations_and_coalesces_raf():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node executable not available")

    a11y_js_path = REPO_ROOT / "assets" / "a11y.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");

const code = fs.readFileSync(process.argv[1], "utf8");

function selectorMatchesEl(el, selector) {
  return selector.split(",").some((raw) => {
    const part = raw.trim();
    if (!part) return false;
    if (part.startsWith("#")) return el.id === part.slice(1);
    if (part.startsWith(".")) return (el.classes || []).includes(part.slice(1));
    if (part === '[role="tooltip"]') return el.role === "tooltip";
    return (el.tagName || "").toLowerCase() === part.toLowerCase();
  });
}

function makeEl({ id = "", classes = [], tagName = "DIV", role = "", parent = null, descendants = [] } = {}) {
  const el = {
    nodeType: 1,
    id,
    classes,
    tagName,
    role,
    parentElement: parent,
    parentNode: parent,
    matches(sel) {
      return selectorMatchesEl(el, sel);
    },
    closest(sel) {
      let cur = el;
      while (cur) {
        if (cur.nodeType === 1 && selectorMatchesEl(cur, sel)) return cur;
        cur = cur.parentElement;
      }
      return null;
    },
    querySelector(sel) {
      for (const child of descendants) {
        if (child.matches(sel)) return child;
        const nested = child.querySelector(sel);
        if (nested) return nested;
      }
      return null;
    },
  };
  return el;
}

function createHarness({ withRaf = true } = {}) {
  let observerCb = null;
  const queriedIds = [];
  const rafQueue = [];
  const timeoutQueue = [];

  const body = makeEl({ tagName: "BODY" });
  const doc = {
    readyState: "complete",
    body,
    getElementById(id) {
      queriedIds.push(id);
      return null;
    },
    querySelectorAll() {
      return [];
    },
    addEventListener() {},
  };

  const win = {
    location: { origin: "https://example.org", pathname: "/", search: "" },
    dash_clientside: {},
  };
  if (withRaf) {
    win.requestAnimationFrame = (fn) => {
      rafQueue.push(fn);
      return rafQueue.length;
    };
  }

  const sandbox = {
    window: win,
    document: doc,
    navigator: {},
    setTimeout(fn) {
      timeoutQueue.push(fn);
      return timeoutQueue.length;
    },
    MutationObserver: class {
      constructor(cb) {
        observerCb = cb;
      }
      observe() {}
    },
  };
  if (withRaf) {
    sandbox.requestAnimationFrame = win.requestAnimationFrame;
  }

  vm.runInNewContext(code, sandbox);
  queriedIds.length = 0;

  return { body, observerCb, queriedIds, rafQueue, timeoutQueue };
}

const results = {};

// 1. Burst Plotly/SVG/tooltip mutations trigger zero rescans and zero rAF calls
{
  const { body, observerCb, queriedIds, rafQueue } = createHarness({ withRaf: true });
  const plot = makeEl({ classes: ["js-plotly-plot"], parent: body });
  const hover = makeEl({ classes: ["hoverlayer"], parent: plot });
  const svgEl = makeEl({ tagName: "SVG", parent: plot });
  const svgText = { nodeType: 3, parentElement: svgEl };
  const bsTooltip = makeEl({ classes: ["tooltip"], role: "tooltip", parent: body });
  const slider = makeEl({ id: "monthly-payment-filter", parent: body });
  const sliderTooltip = makeEl({ classes: ["rc-slider-tooltip"], parent: slider });

  for (let i = 0; i < 200; i++) {
    observerCb([
      { type: "childList", target: hover, addedNodes: [hover], removedNodes: [] },
      { type: "characterData", target: svgText, addedNodes: [], removedNodes: [] },
      { type: "childList", target: body, addedNodes: [bsTooltip], removedNodes: [] },
      { type: "childList", target: slider, addedNodes: [sliderTooltip], removedNodes: [] },
    ]);
  }
  results.burstHover = { rafCount: rafQueue.length, queriedCount: queriedIds.length };
}

// 2. characterData outside DataTable/Offcanvas is ignored; inside DataTable/Offcanvas runs only that section
{
  const { body, observerCb, queriedIds, rafQueue } = createHarness({ withRaf: true });
  const unrelated = makeEl({ id: "kpi-card", parent: body });
  observerCb([{ type: "characterData", target: { nodeType: 3, parentElement: unrelated } }]);
  const unrelatedRaf = rafQueue.length;

  const dt = makeEl({ id: "datatable-interactivity", parent: body });
  const dtCell = makeEl({ tagName: "TD", parent: dt });
  observerCb([{ type: "characterData", target: { nodeType: 3, parentElement: dtCell } }]);
  const dtRaf = rafQueue.length;
  while (rafQueue.length) rafQueue.shift()();
  const dtQueried = queriedIds.slice();
  queriedIds.length = 0;

  const offcanvas = makeEl({ id: "offcanvas-details", parent: body });
  const offTitle = makeEl({ classes: ["offcanvas-title"], parent: offcanvas });
  observerCb([{ type: "characterData", target: { nodeType: 3, parentElement: offTitle } }]);
  const offRaf = rafQueue.length;
  while (rafQueue.length) rafQueue.shift()();
  const offQueried = queriedIds.slice();

  results.charData = { unrelatedRaf, dtRaf, dtQueried, offRaf, offQueried };
}

// 3. Multiple relevant mutations coalesce into a single rAF flush
{
  const { body, observerCb, queriedIds, rafQueue } = createHarness({ withRaf: true });
  const dropdown = makeEl({ id: "jurisdiction-search", parent: body });
  const slider = makeEl({ id: "cohort-size-filter", parent: body });
  const childA = makeEl({ tagName: "INPUT", parent: dropdown });
  const childB = makeEl({ tagName: "DIV", parent: slider });

  observerCb([{ type: "childList", target: dropdown, addedNodes: [childA], removedNodes: [] }]);
  observerCb([{ type: "childList", target: slider, addedNodes: [childB], removedNodes: [] }]);
  const rafBeforeFlush = rafQueue.length;
  while (rafQueue.length) rafQueue.shift()();

  results.coalesced = {
    rafBeforeFlush,
    queriedIds: queriedIds.slice(),
  };
}

// 4. Ancestor mount containing a managed ID marks all sections dirty as a safe fallback
{
  const { body, observerCb, queriedIds, rafQueue } = createHarness({ withRaf: true });
  const dt = makeEl({ id: "datatable-interactivity" });
  const tabWrapper = makeEl({ id: "tab-2-panel", descendants: [dt] });

  observerCb([{ type: "childList", target: body, addedNodes: [tabWrapper], removedNodes: [] }]);
  const rafCount = rafQueue.length;
  while (rafQueue.length) rafQueue.shift()();

  results.ancestorMount = {
    rafCount,
    hasDropdown: queriedIds.includes("jurisdiction-search"),
    hasSlider: queriedIds.includes("monthly-payment-filter"),
    hasTabs: queriedIds.includes("tabs"),
    hasDataTable: queriedIds.includes("datatable-interactivity"),
    hasOffcanvas: queriedIds.includes("offcanvas-details"),
  };
}

// 5. Fallback to setTimeout when requestAnimationFrame is unavailable
{
  const { body, observerCb, queriedIds, timeoutQueue } = createHarness({ withRaf: false });
  const offcanvas = makeEl({ id: "offcanvas-details", parent: body });
  const title = makeEl({ classes: ["offcanvas-title"], parent: offcanvas });
  observerCb([{ type: "childList", target: offcanvas, addedNodes: [title], removedNodes: [] }]);
  const timeoutCount = timeoutQueue.length;
  while (timeoutQueue.length) timeoutQueue.shift()();

  results.setTimeoutFallback = { timeoutCount, queriedIds: queriedIds.slice() };
}

process.stdout.write(JSON.stringify(results));
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(a11y_js_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    results = json.loads(proc.stdout)

    assert results["burstHover"] == {"rafCount": 0, "queriedCount": 0}

    assert results["charData"]["unrelatedRaf"] == 0
    assert results["charData"]["dtRaf"] == 1
    assert results["charData"]["dtQueried"] == ["datatable-interactivity"]
    assert results["charData"]["offRaf"] == 1
    assert results["charData"]["offQueried"] == ["offcanvas-details"]

    assert results["coalesced"]["rafBeforeFlush"] == 1
    assert "jurisdiction-search" in results["coalesced"]["queriedIds"]
    assert "cohort-size-filter" in results["coalesced"]["queriedIds"]
    assert "datatable-interactivity" not in results["coalesced"]["queriedIds"]
    assert "offcanvas-details" not in results["coalesced"]["queriedIds"]

    assert results["ancestorMount"] == {
        "rafCount": 1,
        "hasDropdown": True,
        "hasSlider": True,
        "hasTabs": True,
        "hasDataTable": True,
        "hasOffcanvas": True,
    }

    assert results["setTimeoutFallback"]["timeoutCount"] == 1
    assert results["setTimeoutFallback"]["queriedIds"] == ["offcanvas-details"]


def _walk_components(component):
    """Yield every Dash component object in a layout tree."""
    if component is None or isinstance(component, (str, int, float, bool)):
        return
    if isinstance(component, (list, tuple)):
        for item in component:
            yield from _walk_components(item)
        return
    if isinstance(component, dict):
        for value in component.values():
            yield from _walk_components(value)
        return

    yield component
    children = getattr(component, "children", None)
    if children is not None:
        yield from _walk_components(children)


def _extract_text(component) -> str:
    """Flatten visible text inside a Dash component tree."""
    if component is None or isinstance(component, bool):
        return ""
    if isinstance(component, (str, int, float)):
        return str(component)
    if isinstance(component, (list, tuple)):
        return "".join(_extract_text(item) for item in component)
    children = getattr(component, "children", None)
    return _extract_text(children) if children is not None else ""


def test_every_dcc_dropdown_in_layout_has_label_wiring():
    from dash import dcc, html

    dropdown_ids = []
    labels_by_for = {}
    for comp in _walk_components(gbi_app.app.layout):
        if isinstance(comp, dcc.Dropdown) and isinstance(getattr(comp, "id", None), str):
            dropdown_ids.append(comp.id)
        if isinstance(comp, html.Label):
            html_for = getattr(comp, "htmlFor", None)
            if isinstance(html_for, str) and html_for:
                labels_by_for[html_for] = getattr(comp, "id", None)

    assert dropdown_ids, "Expected at least one dcc.Dropdown in app.layout"
    assert "outcome-themes-filter" in dropdown_ids

    a11y_js = (REPO_ROOT / "assets" / "a11y.js").read_text(encoding="utf-8")
    for dropdown_id in dropdown_ids:
        assert dropdown_id in labels_by_for, (
            f"dcc.Dropdown(id='{dropdown_id}') is missing an html.Label with htmlFor='{dropdown_id}'"
        )
        label_id = labels_by_for[dropdown_id]
        assert label_id, f"html.Label for '{dropdown_id}' must define an explicit id"
        assert f'containerId: "{dropdown_id}"' in a11y_js, (
            f"dcc.Dropdown(id='{dropdown_id}') is missing from DROPDOWN_LABEL_MAP in assets/a11y.js"
        )
        assert f'labelId: "{label_id}"' in a11y_js, (
            f"Label id '{label_id}' for '{dropdown_id}' is missing from DROPDOWN_LABEL_MAP in assets/a11y.js"
        )

    assert 'document.querySelectorAll("label[for]")' in a11y_js


def test_section_8_evaluation_outcomes_uses_fieldset_and_legend():
    from dash import html

    matching_fieldsets = []
    for comp in _walk_components(gbi_app.app.layout):
        if isinstance(comp, html.Fieldset):
            legends = [c for c in _walk_components(comp) if isinstance(c, html.Legend)]
            if any("11. Evaluation & Outcomes:" in _extract_text(leg) for leg in legends):
                matching_fieldsets.append(comp)

    assert len(matching_fieldsets) == 1, (
        "Section '11. Evaluation & Outcomes:' must be wrapped in a single html.Fieldset with html.Legend"
    )
    fieldset_ids = set(_collect_layout_ids(matching_fieldsets[0]))
    assert "evaluated-only-filter" in fieldset_ids
    assert "outcome-themes-filter" in fieldset_ids
    assert "outcome-themes-filter-label" in fieldset_ids


def test_comparison_modal_primary_source_links_preserve_label_in_name():
    from dash import html

    pilots_with_sources = (
        gbi_app.df[gbi_app.df["Source_URL"].astype(str).str.startswith("http")]["Jurisdiction"]
        .dropna()
        .unique()
        .tolist()[:3]
    )
    assert len(pilots_with_sources) >= 2

    body = gbi_app.build_comparison_modal_body(pilots_with_sources)
    primary_source_rows = [
        tr
        for tr in _walk_components(body)
        if isinstance(tr, html.Tr) and "Primary Source" in _extract_text(tr)
    ]
    assert len(primary_source_rows) == 1

    links = [c for c in _walk_components(primary_source_rows[0]) if isinstance(c, html.A)]
    assert len(links) == len(pilots_with_sources)

    for link, jurisdiction in zip(links, pilots_with_sources, strict=True):
        visible_text = _extract_text(link).strip()
        aria_label = getattr(link, "aria-label", None)
        if aria_label is None and hasattr(link, "to_plotly_json"):
            aria_label = link.to_plotly_json().get("props", {}).get("aria-label")
        assert visible_text == "Open primary source"
        assert aria_label == f"Open primary source for {jurisdiction}"
        assert aria_label.lower().startswith(visible_text.lower())


def test_a11y_js_and_css_expose_table_sort_keyboard_semantics():
    a11y_js = (REPO_ROOT / "assets" / "a11y.js").read_text(encoding="utf-8")
    assert ".column-header--sort" in a11y_js
    assert 'setAttrIfChanged(th, "aria-sort", sortDirection)' in a11y_js
    assert 'setAttrIfChanged(sortControl, "role", "button")' in a11y_js
    assert 'setAttrIfChanged(sortControl, "tabindex", "0")' in a11y_js
    assert 'setAttrIfChanged(iconNode, "aria-hidden", "true")' in a11y_js
    assert 'event.key === "Enter"' in a11y_js
    assert 'event.key === " "' in a11y_js

    css = (REPO_ROOT / "assets" / "accessible_theme.css").read_text(encoding="utf-8")
    assert ".column-header--sort:focus" in css
    assert ".column-header--sort:focus-visible" in css
    assert "outline: 2px solid #2c3e50;" in css


def test_a11y_js_datatable_sort_and_dropdown_autolink_behavior():
    node_bin = shutil.which("node")
    if not node_bin:
        pytest.skip("node executable not available")

    a11y_js_path = REPO_ROOT / "assets" / "a11y.js"
    harness = r"""
const fs = require("fs");
const vm = require("vm");

const code = fs.readFileSync(process.argv[1], "utf8");

function makeNode({ tagName = "DIV", id = "", attrs = {}, textContent = "", children = [] } = {}) {
  const attrMap = new Map(Object.entries(attrs));
  if (id) attrMap.set("id", id);
  const listeners = new Map();
  let clickCount = 0;

  const node = {
    nodeType: 1,
    tagName: tagName.toUpperCase(),
    id,
    textContent,
    children,
    getAttribute(name) {
      return attrMap.has(name) ? attrMap.get(name) : null;
    },
    setAttribute(name, val) {
      attrMap.set(name, String(val));
      if (name === "id") node.id = String(val);
    },
    matches(selector) {
      return selector.split(",").some((raw) => {
        const part = raw.trim();
        if (!part) return false;
        if (part === "th.dash-header") {
          return node.tagName === "TH" && (node.getAttribute("class") || "").split(/\s+/).includes("dash-header");
        }
        if (part === "label[for]") {
          return node.tagName === "LABEL" && node.getAttribute("for") !== null;
        }
        if (part === "[data-icon]") {
          return node.getAttribute("data-icon") !== null;
        }
        if (part === '[role="combobox"]') {
          return node.getAttribute("role") === "combobox";
        }
        if (part.startsWith(".")) {
          return (node.getAttribute("class") || "").split(/\s+/).includes(part.slice(1));
        }
        return node.tagName.toLowerCase() === part.toLowerCase();
      });
    },
    querySelectorAll(selector) {
      const out = [];
      function visit(list) {
        for (const child of list) {
          if (child.matches(selector)) out.push(child);
          if (child.children && child.children.length) visit(child.children);
        }
      }
      visit(node.children);
      return out;
    },
    querySelector(selector) {
      const all = node.querySelectorAll(selector);
      return all.length ? all[0] : null;
    },
    addEventListener(type, fn) {
      if (!listeners.has(type)) listeners.set(type, []);
      listeners.get(type).push(fn);
    },
    dispatch(type, event) {
      for (const fn of listeners.get(type) || []) fn(event);
    },
    click() {
      clickCount += 1;
      node.dispatch("click", {});
    },
    get clickCount() {
      return clickCount;
    },
  };
  return node;
}

const iconUnsorted = makeNode({ tagName: "SVG", attrs: { class: "svg-inline--fa fa-sort", "data-icon": "sort" } });
const sortUnsorted = makeNode({ tagName: "SPAN", attrs: { class: "column-header--sort" }, children: [iconUnsorted] });
const thJurisdiction = makeNode({
  tagName: "TH",
  attrs: { class: "dash-header", "data-dash-column": "Jurisdiction" },
  children: [
    sortUnsorted,
    makeNode({ tagName: "SPAN", attrs: { class: "column-header-name" }, textContent: "Jurisdiction" }),
  ],
});

const iconAsc = makeNode({ tagName: "SVG", attrs: { class: "svg-inline--fa fa-sort-up", "data-icon": "sort-up" } });
const sortAsc = makeNode({ tagName: "SPAN", attrs: { class: "column-header--sort" }, children: [iconAsc] });
const thCohort = makeNode({
  tagName: "TH",
  attrs: { class: "dash-header", "data-dash-column": "Cohort_Size" },
  children: [
    sortAsc,
    makeNode({ tagName: "SPAN", attrs: { class: "column-header-name" }, textContent: "Cohort Size" }),
  ],
});

const iconDesc = makeNode({ tagName: "SVG", attrs: { class: "svg-inline--fa fa-sort-down", "data-icon": "sort-down" } });
const sortDesc = makeNode({ tagName: "SPAN", attrs: { class: "column-header--sort" }, children: [iconDesc] });
const thOpp = makeNode({
  tagName: "TH",
  attrs: { class: "dash-header", "data-dash-column": "Opportunity_Score" },
  children: [
    sortDesc,
    makeNode({ tagName: "SPAN", attrs: { class: "column-header-name" }, textContent: "Opportunity Score" }),
  ],
});

const tableContainer = makeNode({
  id: "datatable-interactivity",
  children: [thJurisdiction, thCohort, thOpp],
});

const outcomeLabel = makeNode({
  tagName: "LABEL",
  id: "outcome-themes-filter-label",
  attrs: { for: "outcome-themes-filter" },
  textContent: "Outcome Themes:",
});
const outcomeInput = makeNode({ tagName: "INPUT", attrs: { role: "combobox" } });
const outcomeDropdown = makeNode({
  id: "outcome-themes-filter",
  attrs: { class: "dash-dropdown" },
  children: [outcomeInput],
});

const dynamicLabel = makeNode({
  tagName: "LABEL",
  attrs: { for: "future-custom-dropdown" },
  textContent: "Future Filter:",
});
const dynamicInput = makeNode({ tagName: "INPUT", attrs: { role: "combobox" } });
const dynamicDropdown = makeNode({
  id: "future-custom-dropdown",
  attrs: { class: "dash-dropdown" },
  children: [dynamicInput],
});

const byId = new Map([
  ["datatable-interactivity", tableContainer],
  ["outcome-themes-filter-label", outcomeLabel],
  ["outcome-themes-filter", outcomeDropdown],
  ["future-custom-dropdown", dynamicDropdown],
]);

const body = makeNode({
  tagName: "BODY",
  children: [tableContainer, outcomeLabel, outcomeDropdown, dynamicLabel, dynamicDropdown],
});

const doc = {
  readyState: "complete",
  body,
  getElementById(id) {
    return byId.get(id) || null;
  },
  querySelectorAll(sel) {
    return body.querySelectorAll(sel);
  },
  addEventListener() {},
};

const win = {
  location: { origin: "https://example.org", pathname: "/", search: "" },
  dash_clientside: {},
  requestAnimationFrame(fn) {
    fn();
    return 1;
  },
};

vm.runInNewContext(code, {
  window: win,
  document: doc,
  navigator: {},
  requestAnimationFrame: win.requestAnimationFrame,
  setTimeout(fn) {
    fn();
    return 1;
  },
  MutationObserver: class {
    observe() {}
  },
});

let enterPrevented = false;
sortUnsorted.dispatch("keydown", { key: "Enter", preventDefault() { enterPrevented = true; } });
let spacePrevented = false;
sortUnsorted.dispatch("keydown", { key: " ", preventDefault() { spacePrevented = true; } });

const results = {
  thJurisdictionSort: thJurisdiction.getAttribute("aria-sort"),
  thCohortSort: thCohort.getAttribute("aria-sort"),
  thOppSort: thOpp.getAttribute("aria-sort"),
  sortUnsortedRole: sortUnsorted.getAttribute("role"),
  sortUnsortedTabindex: sortUnsorted.getAttribute("tabindex"),
  sortUnsortedLabel: sortUnsorted.getAttribute("aria-label"),
  sortAscLabel: sortAsc.getAttribute("aria-label"),
  sortDescLabel: sortDesc.getAttribute("aria-label"),
  iconAriaHidden: iconUnsorted.getAttribute("aria-hidden"),
  iconFocusable: iconUnsorted.getAttribute("focusable"),
  enterPrevented,
  spacePrevented,
  clickCount: sortUnsorted.clickCount,
  outcomeInputLabelledBy: outcomeInput.getAttribute("aria-labelledby"),
  dynamicLabelId: dynamicLabel.getAttribute("id"),
  dynamicInputLabelledBy: dynamicInput.getAttribute("aria-labelledby"),
};

process.stdout.write(JSON.stringify(results));
"""
    proc = subprocess.run(
        [node_bin, "-e", harness, str(a11y_js_path)],
        check=True,
        capture_output=True,
        text=True,
    )
    results = json.loads(proc.stdout)

    assert results == {
        "thJurisdictionSort": "none",
        "thCohortSort": "ascending",
        "thOppSort": "descending",
        "sortUnsortedRole": "button",
        "sortUnsortedTabindex": "0",
        "sortUnsortedLabel": "Sort by Jurisdiction, currently unsorted",
        "sortAscLabel": "Sort by Cohort Size, currently sorted ascending",
        "sortDescLabel": "Sort by Opportunity Score, currently sorted descending",
        "iconAriaHidden": "true",
        "iconFocusable": "false",
        "enterPrevented": True,
        "spacePrevented": True,
        "clickCount": 2,
        "outcomeInputLabelledBy": "outcome-themes-filter-label",
        "dynamicLabelId": "future-custom-dropdown-label",
        "dynamicInputLabelledBy": "future-custom-dropdown-label",
    }
