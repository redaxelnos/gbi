"""Tests for sidebar range filters, Pilot Timelines view, and cited exports."""

import csv
import datetime
import io
import json
from collections import Counter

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


def _extract_text(component):
    return json.dumps(_serialize_component(component), ensure_ascii=False)


def _collect_all_ids(component) -> list[str]:
    ids: list[str] = []
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            comp_id = node.get("props", {}).get("id")
            if isinstance(comp_id, str):
                ids.append(comp_id)
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return ids


def _find_anchors(component) -> list[dict]:
    anchors = []
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("type") == "A" and node.get("namespace") == "dash_html_components":
                anchors.append(node.get("props", {}))
            for v in node.values():
                _walk(v)
        elif isinstance(node, list):
            for item in node:
                _walk(item)

    _walk(data)
    return anchors


def test_layout_has_no_duplicate_component_ids_and_preserves_three_tabs():
    all_ids = _collect_all_ids(gbi_app.app.layout)
    duplicates = {comp_id: count for comp_id, count in Counter(all_ids).items() if count > 1}
    assert duplicates == {}, f"Duplicate component IDs found in layout: {duplicates}"
    assert "reset-chart-btn" in all_ids
    assert "monthly-payment-filter" in all_ids
    assert "include-unspecified-amounts" in all_ids
    assert "cohort-size-filter" in all_ids
    assert "launch-year-filter" in all_ids
    assert "primary-view-toggle" in all_ids
    assert "pilot-timeline-chart" in all_ids
    assert "download-full-csv-btn" in all_ids
    assert "export-comparison-md-btn" in all_ids
    assert "export-comparison-csv-btn" in all_ids


def test_all_40_timelines_parse_cleanly_at_load_time():
    assert len(gbi_app.df) == 40
    assert gbi_app.df["Timeline_Start"].notna().all()
    assert gbi_app.df["Timeline_End"].notna().all()
    assert gbi_app.df["Launch_Year"].notna().all()
    assert set(gbi_app.df["Timeline_Category"].unique()).issubset(
        {"Ongoing", "Completed", "Halted", "Proposed"}
    )
    assert gbi_app.df["Launch_Year"].min() >= gbi_app.LAUNCH_YEAR_MIN
    assert gbi_app.df["Launch_Year"].max() <= gbi_app.LAUNCH_YEAR_MAX

    # Spot-check tricky timeline formats
    denver = gbi_app.parse_timeline_entry("July 2021 \u2013 Dec 2023")
    assert denver["Timeline_Start"] == datetime.date(2021, 7, 1)
    assert denver["Timeline_End"] == datetime.date(2023, 12, 31)
    assert denver["Launch_Year"] == 2021
    assert denver["Timeline_Category"] == "Completed"
    assert denver["Timeline_Is_Milestone"] is False

    cook = gbi_app.parse_timeline_entry("Nov 2025 \u2013 Present (Permanent)")
    assert cook["Timeline_Start"] == datetime.date(2025, 11, 1)
    assert cook["Timeline_Category"] == "Ongoing"
    assert cook["Timeline_Is_Milestone"] is False

    halted = gbi_app.parse_timeline_entry("Halted 2024")
    assert halted["Launch_Year"] == 2024
    assert halted["Timeline_Category"] == "Halted"
    assert halted["Timeline_Is_Milestone"] is True

    terminated = gbi_app.parse_timeline_entry("Terminated 2024")
    assert terminated["Launch_Year"] == 2024
    assert terminated["Timeline_Category"] == "Halted"
    assert terminated["Timeline_Is_Milestone"] is True

    proposed = gbi_app.parse_timeline_entry("Proposed 2026/2027")
    assert proposed["Launch_Year"] == 2026
    assert proposed["Timeline_Category"] == "Proposed"
    assert proposed["Timeline_Is_Milestone"] is True


def test_range_filters_unspecified_checkbox_and_reset_consistency():
    # Default returns all 40 pilots including Durham, NC and Richmond, VA
    all_df = gbi_app.filter_dataframe(gbi_app.ALL_STATUSES, [], [])
    assert len(all_df) == 40
    assert {"Durham, NC", "Richmond, VA"}.issubset(set(all_df["Jurisdiction"]))

    # Unchecking "Include unspecified amounts" removes Durham, NC and Richmond, VA
    specified_only = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        include_unspecified=False,
    )
    assert len(specified_only) == 38
    assert "Durham, NC" not in set(specified_only["Jurisdiction"])
    assert "Richmond, VA" not in set(specified_only["Jurisdiction"])

    # Combined range filter: $500-$1,000, cohort >= 500, launch year 2021-2025, excluding unspecified
    filtered = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        payment_range=[500, 1000],
        include_unspecified=False,
        cohort_range=[500, 5000],
        launch_year_range=[2021, 2025],
    )
    assert not filtered.empty
    assert (filtered["Monthly_Amount_Max"] >= 500).all()
    assert (filtered["Monthly_Amount_Min"] <= 1000).all()
    assert (filtered["Cohort_Size"] >= 500).all()
    assert filtered["Launch_Year"].between(2021, 2025).all()

    # Cross-tab consistency: KPI strip, badges, Tab 1 timeline, Tab 2, Tab 3 table all match count
    kpis, tab1_badge, tab1_color, tab2_summary, _ = gbi_app.update_kpi_and_badges_callback(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        [500, 1000],
        False,
        [500, 5000],
        [2021, 2025],
    )
    assert tab1_color == "primary"
    assert f"{len(filtered)} / 40 programs" in tab1_badge
    assert "Payment: $500-$1,000" in tab1_badge
    assert "Cohort: 500-5,000" in tab1_badge
    assert "Launch Year: 2021-2025" in tab1_badge
    assert "Unspecified Amounts: Excluded" in tab1_badge
    assert f"{len(filtered)}" in _extract_text(kpis)
    assert f"({len(filtered)} / 40 programs)" in _extract_text(tab2_summary)

    shared_state = gbi_app.sync_shared_filter_state(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        [500, 1000],
        False,
        [500, 5000],
        [2021, 2025],
    )
    records, page, dir_badge, _ = gbi_app.sync_directory_from_filter_store(shared_state)
    assert page == 0
    assert len(records) == len(filtered)
    assert f"{len(filtered)} / 40 programs" in dir_badge

    # Reset restores defaults
    pay_reset, unspec_reset, cohort_reset, year_reset = gbi_app.reset_range_filters(1)
    assert pay_reset == gbi_app.DEFAULT_PAYMENT_RANGE
    assert unspec_reset is True
    assert cohort_reset == gbi_app.DEFAULT_COHORT_RANGE
    assert year_reset == gbi_app.DEFAULT_LAUNCH_YEAR_RANGE


@pytest.mark.parametrize(
    "bad_range",
    [None, "bad", 123, [500], [500, 600, 700], [True, False], ["a", "b"]],
)
def test_normalize_numeric_range_handles_malformed_inputs(bad_range):
    assert gbi_app.normalize_numeric_range(bad_range, 350, 1000) == [350, 1000]


def test_pilot_timelines_toggle_figure_and_click_opens_offcanvas():
    assert gbi_app.toggle_primary_view("map") == ({"display": "block"}, {"display": "none"})
    assert gbi_app.toggle_primary_view("timeline") == ({"display": "none"}, {"display": "block"})

    fig, summary, table = gbi_app.update_pilot_timeline_callback(gbi_app.ALL_STATUSES, [], [], None)
    assert len(fig.data) >= 2
    plotted_jurisdictions = set()
    for trace in fig.data:
        plotted_jurisdictions.update(trace.y)
    assert len(plotted_jurisdictions) == 40
    assert "Durham, NC" in plotted_jurisdictions
    assert "Richmond, VA" in plotted_jurisdictions
    assert "40 guaranteed income programs" in _extract_text(summary)
    assert "Durham, NC" in _extract_text(table)

    # Clicking a timeline bar/marker opens offcanvas and sets active jurisdiction
    target = "Chicago, IL (Resilient Communities)"
    is_open, content = gbi_app.open_offcanvas_from_timeline(
        {
            "points": [
                {"customdata": [target, "Completed", "$500", "5,000", "Apr 2022 \u2013 Apr 2023"]}
            ]
        },
        False,
    )
    assert is_open is True
    assert target in _extract_text(content)

    active = gbi_app.sync_active_jurisdiction_from_timeline(
        {"points": [{"customdata": [target]}]}, None
    )
    assert active == target

    # Malformed clickData does not crash or open offcanvas
    is_open_bad, content_bad = gbi_app.open_offcanvas_from_timeline({"points": []}, False)
    assert is_open_bad is False
    assert content_bad is dash.no_update


def test_comparison_modal_includes_citations_and_exports_md_and_csv():
    pinned = [
        "Chicago, IL (Resilient Communities)",
        "Durham, NC",
    ]
    body = gbi_app.build_comparison_modal_body(pinned)
    text = _extract_text(body)
    for label in (
        "Evaluation Summary",
        "Evaluation Report",
        "Primary Source",
        "Last Verified Date",
    ):
        assert label in text
    assert "UChicago Inclusive Economy Lab" in text
    assert "Not yet evaluated" in text
    assert "2027-01-01" in text

    anchors = _find_anchors(body)
    # Chicago has Eval_Link + Source_URL; Durham has Source_URL only
    assert len(anchors) == 3
    for anchor in anchors:
        assert anchor["target"] == "_blank"
        assert anchor["rel"] == "noopener noreferrer"
        assert anchor["href"].startswith("https://")

    # Markdown brief download
    md_payload = gbi_app.download_comparison_markdown(1, None, pinned)
    assert md_payload["filename"] == "gbi_cited_comparison_brief.md"
    md_content = md_payload["content"]
    assert "Chicago, IL (Resilient Communities)" in md_content
    assert "Durham, NC" in md_content
    assert "Eval_Summary" in md_content
    assert "Eval_Link" in md_content
    assert "Source_URL" in md_content
    assert "Last_Verified_Date" in md_content
    assert (
        "https://inclusiveeconomy.uchicago.edu/research/chicago-resilient-communities-pilot/"
        in md_content
    )
    assert "Not yet evaluated" in md_content

    # Cited CSV download
    csv_payload = gbi_app.download_comparison_csv(1, pinned)
    assert csv_payload["filename"] == "gbi_cited_comparison.csv"
    rows = list(csv.DictReader(io.StringIO(csv_payload["content"])))
    assert len(rows) == 2
    assert list(rows[0].keys()) == list(gbi_app.FULL_EXPORT_COLUMNS)
    assert len(rows[0].keys()) == 34
    for citation_col in (
        "Eval_Summary",
        "Eval_Link",
        "Eval_Link_Status",
        "Source_URL",
        "Source_Link_Status",
        "Last_Verified_Date",
    ):
        assert citation_col in rows[0]

    # < 2 pins disables export buttons and returns no_update
    assert gbi_app.sync_export_buttons_disabled([pinned[0]]) == (True, True, True)
    assert gbi_app.sync_export_buttons_disabled(pinned) == (False, False, False)
    assert gbi_app.download_comparison_markdown(1, None, [pinned[0]]) is dash.no_update
    assert gbi_app.download_comparison_csv(1, [pinned[0]]) is dash.no_update


def test_comparison_modal_and_markdown_export_indicate_archived_and_unverified_links(monkeypatch):
    patched_df = gbi_app.df.copy()
    mask_chi = patched_df["Jurisdiction"] == "Chicago, IL (Resilient Communities)"
    mask_dur = patched_df["Jurisdiction"] == "Durham, NC"
    patched_df.loc[mask_chi, "Eval_Link"] = (
        "https://web.archive.org/web/20240601000000/https://example.org/chicago-eval"
    )
    patched_df.loc[mask_chi, "Eval_Link_Status"] = "archived"
    patched_df.loc[mask_dur, "Source_Link_Status"] = "unverified"
    monkeypatch.setattr(gbi_app, "df", patched_df)

    pinned = ["Chicago, IL (Resilient Communities)", "Durham, NC"]
    modal_text = _extract_text(gbi_app.build_comparison_modal_body(pinned))
    assert '"Archived"' in modal_text
    assert '"Unverified Link"' in modal_text

    md = gbi_app.build_cited_comparison_markdown(pinned)
    assert "(Archived)" in md
    assert "(Unverified link)" in md


def test_tab3_full_cited_csv_exports_34_columns_for_filtered_rows():
    # Visible DataTable has 14 columns including State, Preemption_Risk, and Waiver_Exposure
    assert len(gbi_app.TABLE_COLUMNS) == 14

    filtered_state = gbi_app.sync_shared_filter_state(
        ["Completed"],
        [],
        [],
        None,
        [500, 1000],
        False,
        [100, 5000],
        [2018, 2027],
    )
    expected_df = gbi_app.filter_dataframe(
        ["Completed"],
        [],
        [],
        None,
        payment_range=[500, 1000],
        include_unspecified=False,
        cohort_range=[100, 5000],
        launch_year_range=[2018, 2027],
    )

    payload = gbi_app.download_full_directory_csv(1, filtered_state)
    assert payload["filename"] == "gbi_full_cited_directory_34cols.csv"
    parsed_rows = list(csv.DictReader(io.StringIO(payload["content"])))
    assert len(parsed_rows) == len(expected_df)
    assert list(parsed_rows[0].keys()) == list(gbi_app.FULL_EXPORT_COLUMNS)
    assert len(parsed_rows[0].keys()) == 34
    for citation_col in (
        "Eval_Summary",
        "Eval_Link",
        "Eval_Link_Status",
        "Source_URL",
        "Source_Link_Status",
        "Last_Verified_Date",
    ):
        assert citation_col in parsed_rows[0]


def test_load_economic_context_valid_missing_and_malformed(tmp_path):
    loaded = gbi_app.load_economic_context()
    assert loaded["metadata"]["unemployment_series_id"] == "LNS14000000"
    assert loaded["metadata"]["cpi_series_id"] == "CUSR0000SA0"
    assert len(loaded["series"]) >= 32
    dates = [pt["date"] for pt in loaded["series"]]
    assert dates[0].startswith("2018-")
    assert dates[-1].startswith("2026-")

    marker_labels = {m["label"] for m in loaded["policy_markers"]}
    assert {
        "COVID-19 Pandemic Onset",
        "ARPA Enacted",
        "ARPA Obligation Deadline",
    }.issubset(marker_labels)

    # Missing file falls back safely
    missing = gbi_app.load_economic_context(str(tmp_path / "does_not_exist.json"))
    assert missing == {"metadata": {}, "series": [], "policy_markers": []}

    # Malformed JSON falls back safely
    bad_file = tmp_path / "malformed.json"
    bad_file.write_text("{not valid json", encoding="utf-8")
    malformed = gbi_app.load_economic_context(str(bad_file))
    assert malformed == {"metadata": {}, "series": [], "policy_markers": []}


def test_timeline_economic_overlay_subplot_markers_summary_and_edge_cases():
    # Unique ID check and placement inside timeline-view-container
    all_ids = _collect_all_ids(gbi_app.app.layout)
    assert Counter(all_ids)["timeline-economic-overlay-toggle"] == 1

    serialized = _serialize_component(gbi_app.app.layout)

    def _find_by_id(node, target_id):
        if isinstance(node, dict):
            if node.get("props", {}).get("id") == target_id:
                return node
            for val in node.values():
                found = _find_by_id(val, target_id)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _find_by_id(item, target_id)
                if found is not None:
                    return found
        return None

    timeline_container = _find_by_id(serialized, "timeline-view-container")
    map_container = _find_by_id(serialized, "map-view-container")
    assert timeline_container is not None
    assert map_container is not None
    toggle_node = _find_by_id(timeline_container, "timeline-economic-overlay-toggle")
    assert toggle_node is not None
    assert _find_by_id(map_container, "timeline-economic-overlay-toggle") is None
    assert toggle_node["props"]["value"] == []
    assert toggle_node["props"]["switch"] is True

    # Overlay enabled via callback renders stacked 2-row subplot + economic summary
    fig_on, summary_on, table_on = gbi_app.update_pilot_timeline_callback(
        gbi_app.ALL_STATUSES, [], [], None, economic_overlay_value=["show"]
    )
    econ_traces = [
        t
        for t in fig_on.data
        if t.name in {"U.S. Unemployment Rate (%)", "CPI-U Inflation YoY (%)"}
    ]
    assert len(econ_traces) == 2
    unemp_trace = next(t for t in econ_traces if t.name == "U.S. Unemployment Rate (%)")
    cpi_trace = next(t for t in econ_traces if t.name == "CPI-U Inflation YoY (%)")

    assert unemp_trace.line.color in gbi_app.ACCESSIBLE_CHART_PALETTE
    assert cpi_trace.line.color in gbi_app.ACCESSIBLE_CHART_PALETTE
    assert unemp_trace.line.color != cpi_trace.line.color
    assert unemp_trace.line.dash != cpi_trace.line.dash
    assert unemp_trace.marker.symbol != cpi_trace.marker.symbol
    assert unemp_trace.yaxis in (None, "y")
    assert cpi_trace.yaxis in (None, "y")

    pilot_traces = [t for t in fig_on.data if t not in econ_traces]
    plotted_jurisdictions = set()
    for trace in pilot_traces:
        assert trace.yaxis == "y2"
        plotted_jurisdictions.update(trace.y)
    assert len(plotted_jurisdictions) == 40

    # Synchronized date axes and policy-era vertical reference lines + annotations
    assert list(fig_on.layout.xaxis.range) == ["2018-01-01", "2027-12-31"]
    assert list(fig_on.layout.xaxis2.range) == ["2018-01-01", "2027-12-31"]
    assert len(fig_on.layout.shapes) == 3
    shape_dates = {s.x0 for s in fig_on.layout.shapes}
    assert shape_dates == {"2020-03-15", "2021-03-11", "2024-12-31"}
    annotation_texts = " ".join(a.text for a in fig_on.layout.annotations)
    assert "COVID-19" in annotation_texts
    assert "ARPA Enacted" in annotation_texts
    assert "ARPA Deadline" in annotation_texts

    summary_text = _extract_text(summary_on)
    assert "LNS14000000" in summary_text
    assert "CUSR0000SA0" in summary_text
    assert "13.0%" in summary_text
    assert "8.6%" in summary_text
    assert "COVID-19 Pandemic Onset" in summary_text
    assert "ARPA Enacted" in summary_text
    assert "ARPA Obligation Deadline" in summary_text
    assert "Durham, NC" in _extract_text(table_on)

    # Empty filtered_df returns empty figure with no orphan economic traces
    empty_fig = gbi_app.build_pilot_timeline_figure(
        gbi_app.df.iloc[0:0], show_economic_context=True
    )
    assert len(empty_fig.data) == 0
    assert len(empty_fig.layout.shapes) == 0

    # Missing/empty economic context gracefully falls back to standard single-panel timeline
    fallback_fig = gbi_app.build_pilot_timeline_figure(
        gbi_app.df,
        show_economic_context=True,
        economic_context={"metadata": {}, "series": [], "policy_markers": []},
    )
    assert all(
        t.name not in {"U.S. Unemployment Rate (%)", "CPI-U Inflation YoY (%)"}
        for t in fallback_fig.data
    )
    assert len(fallback_fig.layout.shapes) == 0


def test_economic_trace_clicks_are_safe_noops_in_timeline_handlers():
    # Numeric y value from unemployment/CPI line point
    econ_click_numeric = {"points": [{"x": "2020-05-15", "y": 13.0, "text": "2020 Q2"}]}
    is_open, content = gbi_app.open_offcanvas_from_timeline(econ_click_numeric, False)
    assert is_open is False
    assert content is dash.no_update

    active = gbi_app.sync_active_jurisdiction_from_timeline(econ_click_numeric, "Durham, NC")
    assert active == "Durham, NC"

    # Non-jurisdiction string y value
    econ_click_str = {"points": [{"x": "2022-05-15", "y": "CPI-U Inflation YoY (%)"}]}
    is_open_str, content_str = gbi_app.open_offcanvas_from_timeline(econ_click_str, False)
    assert is_open_str is False
    assert content_str is dash.no_update

    active_str = gbi_app.sync_active_jurisdiction_from_timeline(econ_click_str, None)
    assert active_str is None
