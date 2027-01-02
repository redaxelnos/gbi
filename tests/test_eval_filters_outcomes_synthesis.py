"""Unit tests for evaluation filters, Effectiveness_Score map overlay, and Outcomes Synthesis."""

from __future__ import annotations

import json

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


def _extract_text(component) -> str:
    return json.dumps(_serialize_component(component), ensure_ascii=False)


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


def test_extract_outcome_themes_deterministic_and_covers_all_evaluated_pilots():
    assert gbi_app.extract_outcome_themes(None) == ()
    assert gbi_app.extract_outcome_themes(float("nan")) == ()
    assert gbi_app.extract_outcome_themes("") == ()
    assert gbi_app.extract_outcome_themes("No matching keywords here.") == ()

    # Multi-theme extraction preserves canonical OUTCOME_THEMES order
    themes = gbi_app.extract_outcome_themes(
        "Participants improved food security, maintained housing stability, "
        "paid down debt, and reduced depressive symptoms."
    )
    assert themes == (
        "Housing Stability",
        "Food Security",
        "Mental Health and Stress",
        "Debt and Savings",
    )

    evaluated_df = gbi_app.df[gbi_app.df["Effectiveness_Score"].notna()]
    assert len(evaluated_df) == 20
    # Every evaluated pilot in the master database maps to at least one standardized theme
    assert all(len(t) >= 1 for t in evaluated_df["Outcome_Themes"])
    # Unevaluated pilots have no derived outcome themes
    unevaluated_df = gbi_app.df[gbi_app.df["Effectiveness_Score"].isna()]
    assert all(t == () for t in unevaluated_df["Outcome_Themes"])


def test_evaluated_only_and_outcome_theme_filtering_and_kpi_badges():
    # Evaluated pilots only filters to exact 20 pilots with non-null Effectiveness_Score
    eval_df = gbi_app.filter_dataframe(gbi_app.ALL_STATUSES, [], [], None, evaluated_only=True)
    assert len(eval_df) == 20
    assert eval_df["Effectiveness_Score"].notna().all()

    kpi_cards, badge_text, badge_color, tab2_summary, _ = gbi_app.update_kpi_and_badges_callback(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        evaluated_only=True,
        selected_themes=["Housing Stability"],
    )
    housing_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        evaluated_only=True,
        selected_themes=["Housing Stability"],
    )
    assert len(housing_df) > 0
    assert all("Housing Stability" in t for t in housing_df["Outcome_Themes"])
    assert "Evaluation: Evaluated only" in badge_text
    assert "Outcome Themes: Housing Stability" in badge_text
    assert f"{len(housing_df)} / {gbi_app.TOTAL_PROGRAMS} programs" in badge_text
    assert badge_color == "primary"
    assert "Housing Stability" in _extract_text(tab2_summary)
    assert f"{len(housing_df)}" in _extract_text(kpi_cards)

    # Multi-select themes match union of selected themes; invalid themes are ignored
    multi_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        selected_themes=["Housing Stability", "Food Security", "INVALID_THEME"],
    )
    assert len(multi_df) >= len(housing_df)
    assert all(
        ("Housing Stability" in t or "Food Security" in t) for t in multi_df["Outcome_Themes"]
    )

    # Reset eval filters restores defaults
    assert gbi_app.reset_eval_filters(1) == (False, [])
    assert gbi_app.reset_eval_filters(None, None, None) == (dash.no_update, dash.no_update)


def test_effectiveness_score_map_overlay_and_a11y_summary():
    # Metric dropdown includes Effectiveness_Score
    metric_toggle = _find_by_id(gbi_app.app.layout, "metric-toggle")
    assert metric_toggle is not None
    option_values = [opt["value"] for opt in metric_toggle["props"]["options"]]
    assert "Effectiveness_Score" in option_values

    fig_map, _, _, _, status_msg, alert_msg = gbi_app._update_dashboards_callback(
        "Effectiveness_Score",
        gbi_app.ALL_STATUSES,
        [],
        [],
        0,
        "tab-1",
    )
    primary_trace = fig_map.data[-1]
    assert len(primary_trace.lat) == 20
    scores = [float(row[5]) for row in primary_trace.customdata]
    assert min(scores) == 87.0
    assert max(scores) == 94.0
    assert "Effectiveness Score: %{customdata[5]} / 100" in primary_trace.hovertemplate
    assert "20 evaluated programs" in status_msg
    assert alert_msg == ""

    map_summary, map_table = gbi_app._build_map_a11y_summary(gbi_app.df, "Effectiveness_Score")
    summary_text = _extract_text(map_summary)
    table_text = _extract_text(map_table)
    assert "20 evaluated guaranteed income programs" in summary_text
    assert "20 unevaluated programs excluded" in summary_text
    assert "Stockton, CA (SEED)" in table_text
    assert "King County, WA (GRIT)" not in table_text

    # Zero evaluated pilots (e.g., Active Pilot only) yields explicit empty map figure & alert
    active_only_df = gbi_app.filter_dataframe(["Active Pilot"], [], [], None)
    empty_fig = gbi_app._build_map_figure(active_only_df, "Effectiveness_Score")
    assert len(empty_fig.data) == 0
    assert (
        "No matching pilots have published evaluation scores"
        in empty_fig.layout.annotations[0].text
    )
    empty_summary, empty_table = gbi_app._build_map_a11y_summary(
        active_only_df, "Effectiveness_Score"
    )
    assert "0 evaluated programs" in _extract_text(empty_summary)
    assert "No matching pilots have published evaluations." in _extract_text(empty_table)


def test_url_state_roundtrip_and_allowlist_validation_for_eval_filters():
    query = gbi_app.serialize_url_state(
        metric="Effectiveness_Score",
        evaluated_only=True,
        themes=["Food Security", "Housing Stability", "Not A Theme"],
    )
    assert "metric=Effectiveness_Score" in query
    assert "evaluated=1" in query
    # Canonical ordering places Housing Stability before Food Security
    assert query.index("Housing+Stability") < query.index("Food+Security")
    assert "Not+A+Theme" not in query

    parsed = gbi_app.parse_url_state(query + "&theme=Injected&evaluated=1")
    assert parsed["metric"] == "Effectiveness_Score"
    assert parsed["evaluated_only"] is True
    assert parsed["themes"] == ["Housing Stability", "Food Security"]

    # Hydration populates evaluated-only and outcome-themes controls
    hydrated = gbi_app.hydrate_state_from_url(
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
        current_evaluated_only=False,
        current_themes=[],
    )
    assert hydrated[1] == "Effectiveness_Score"
    assert hydrated[10] is True
    assert hydrated[11] == ["Housing Stability", "Food Security"]

    # sync_state_to_url round-trips back to identical query string
    synced = gbi_app.sync_state_to_url(
        active_tab=gbi_app.DEFAULT_TAB,
        selected_metric="Effectiveness_Score",
        selected_statuses=gbi_app.ALL_STATUSES,
        selected_demos=[],
        selected_funding=[],
        donut_funding=None,
        active_jurisdiction=None,
        offcanvas_is_open=False,
        pinned_pilots=[],
        evaluated_only=True,
        selected_themes=["Housing Stability", "Food Security"],
        current_search="",
    )
    assert synced == query


def test_outcomes_synthesis_mode_charts_table_links_and_empty_state():
    # Primary view toggle includes Outcomes Synthesis and switches containers cleanly
    toggle = _find_by_id(gbi_app.app.layout, "primary-view-toggle")
    assert toggle is not None
    assert "outcomes" in [opt["value"] for opt in toggle["props"]["options"]]

    assert gbi_app.toggle_primary_view("outcomes") == ({"display": "none"}, {"display": "none"})
    assert gbi_app.toggle_outcomes_view("outcomes") == {"display": "block"}
    assert gbi_app.toggle_outcomes_view("map") == {"display": "none"}

    # Full dataset Outcomes Synthesis populates both charts, a11y tables, and 20-row synthesis table
    (
        empty_state,
        content_style,
        theme_fig,
        theme_summary,
        theme_table,
        score_fig,
        score_summary,
        score_table,
        synthesis_table,
    ) = gbi_app.update_outcomes_synthesis_callback(gbi_app.ALL_STATUSES, [], [], None)
    assert empty_state is None
    assert content_style == {"display": "block"}
    assert len(theme_fig.data) >= 1
    assert len(score_fig.data) >= 1
    assert "20 evaluated pilots" in _extract_text(theme_summary)
    assert "Housing Stability" in _extract_text(theme_table)
    assert "87 to 94" in _extract_text(score_summary)
    assert "Stockton, CA (SEED)" in _extract_text(score_table)

    synth_text = _extract_text(synthesis_table)
    assert "Stockton, CA (SEED)" in synth_text
    assert "https://www.penncgir.org/seed-stockton-ca" in synth_text
    links = _find_all_components(synthesis_table, lambda node: node.get("type") == "A")
    assert len(links) == 20
    assert all(
        link["props"]["href"].startswith(("http://", "https://"))
        and link["props"]["rel"] == "noopener noreferrer"
        and link["props"]["target"] == "_blank"
        for link in links
    )

    # Archived / Wayback Eval_Link renders an Archived badge alongside the report link
    archived_df = gbi_app.df[gbi_app.df["Effectiveness_Score"].notna()].head(1).copy()
    archived_df["Eval_Link"] = "https://web.archive.org/web/20240101000000/https://example.org/eval"
    archived_df["Eval_Link_Status"] = "archived"
    archived_table = gbi_app.build_outcomes_synthesis_table(archived_df)
    assert '"Archived"' in _extract_text(archived_table)

    # Unsafe Eval_Link URLs are never rendered as anchor hrefs
    unsafe_df = gbi_app.df[gbi_app.df["Effectiveness_Score"].notna()].head(1).copy()
    unsafe_df["Eval_Link"] = "javascript:alert(1)"
    unsafe_table = gbi_app.build_outcomes_synthesis_table(unsafe_df)
    unsafe_links = _find_all_components(unsafe_table, lambda node: node.get("type") == "A")
    assert unsafe_links == []
    assert "Unavailable" in _extract_text(unsafe_table)

    # Zero evaluated pilots (e.g., Active Pilot filter) shows explicit empty state
    (
        empty_alert,
        empty_style,
        empty_theme_fig,
        empty_theme_summary,
        _,
        empty_score_fig,
        _,
        _,
        empty_synth_table,
    ) = gbi_app.update_outcomes_synthesis_callback(["Active Pilot"], [], [], None)
    assert empty_alert is not None
    assert "No matching pilots have published evaluations." in _extract_text(empty_alert)
    assert empty_style == {"display": "none"}
    assert len(empty_theme_fig.data) == 0
    assert len(empty_score_fig.data) == 0
    assert "No matching pilots have published evaluations" in _extract_text(empty_theme_summary)
    assert _find_all_components(empty_synth_table, lambda node: node.get("type") == "Tr") == []


def test_outcomes_synthesis_drawer_shortcuts_open_offcanvas(monkeypatch):
    target = "Stockton, CA (SEED)"
    monkeypatch.setattr(
        gbi_app,
        "_get_triggered_id",
        lambda: {"type": "outcomes-open-drawer", "jurisdiction": target},
    )
    is_open, content = gbi_app.open_offcanvas_from_outcomes(None, [1], False)
    assert is_open is True
    assert target in _extract_text(content)
    assert gbi_app.sync_active_jurisdiction_from_outcomes(None, [1], None) == target

    # Score chart bar click also opens drawer
    monkeypatch.setattr(gbi_app, "_get_triggered_id", lambda: "outcomes-score-chart")
    score_click = {"points": [{"customdata": [target, "General Low-Income", 125, 94]}]}
    is_open_chart, content_chart = gbi_app.open_offcanvas_from_outcomes(score_click, None, False)
    assert is_open_chart is True
    assert target in _extract_text(content_chart)
    assert gbi_app.sync_active_jurisdiction_from_outcomes(score_click, None, None) == target


@pytest.mark.parametrize(
    "bad_filter_payload",
    [
        {"evaluated_only": "not-a-bool", "outcome_themes": "Housing Stability"},
        {"evaluated_only": None, "outcome_themes": [123, "Unknown Theme"]},
    ],
)
def test_shared_filter_store_normalizes_malformed_eval_payloads(bad_filter_payload):
    state = gbi_app.sync_shared_filter_state(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        evaluated_only=bad_filter_payload["evaluated_only"],
        selected_themes=bad_filter_payload["outcome_themes"],
    )
    assert state["evaluated_only"] is False
    assert state["outcome_themes"] == []
