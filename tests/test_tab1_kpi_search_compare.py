import json
from unittest.mock import patch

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


def _find_component_by_id(component, target_id):
    data = _serialize_component(component)

    def _walk(node):
        if isinstance(node, dict):
            if node.get("props", {}).get("id") == target_id:
                return node
            for v in node.values():
                found = _walk(v)
                if found is not None:
                    return found
        elif isinstance(node, list):
            for item in node:
                found = _walk(item)
                if found is not None:
                    return found
        return None

    return _walk(data)


def _run_with_triggered(prop_id, value, func, *args):
    raw_id = prop_id.rsplit(".", 1)[0]
    try:
        parsed = json.loads(raw_id)
    except json.JSONDecodeError:
        triggered_id = raw_id
    else:
        triggered_id = parsed if isinstance(parsed, dict) else raw_id
    fake_ctx = type(
        "Ctx",
        (),
        {
            "triggered_id": triggered_id,
            "triggered": [{"prop_id": prop_id, "value": value}],
        },
    )()
    with patch.object(gbi_app, "ctx", fake_ctx):
        return func(*args)


@pytest.mark.parametrize(
    ("raw_value", "expected_amount", "expected_non_standard"),
    [
        ("$500", 500.0, False),
        ("$1,000", 1000.0, False),
        ("$350", 350.0, False),
        ("$375", 375.0, False),
        ("$528", 528.0, False),
        ("$1,500 prenatal + $500/mo", 500.0, True),
        ("$500 - $1,000 tiered", 750.0, True),
        ("TBD", None, True),
        ("", None, True),
        (None, None, True),
        (float("nan"), None, True),
    ],
)
def test_parse_monthly_disbursement_all_formats(raw_value, expected_amount, expected_non_standard):
    amount, is_non_standard = gbi_app.parse_monthly_disbursement(raw_value)
    assert amount == expected_amount
    assert is_non_standard is expected_non_standard


def test_tab1_kpi_banner_default_40_records():
    kpis = gbi_app.compute_tab1_kpis(gbi_app.df)
    assert kpis["pilot_count"] == 40
    assert kpis["total_cohort"] == 22876
    assert kpis["valid_disbursement_count"] == 38
    assert kpis["non_standard_disbursement_count"] == 4
    assert kpis["avg_disbursement"] == pytest.approx(22953.0 / 38.0)
    assert kpis["avg_opportunity_score"] == pytest.approx(
        float(gbi_app.df["Opportunity_Score"].mean())
    )

    banner = gbi_app.build_kpi_cards(gbi_app.df)
    text = _extract_text(banner)
    assert "40" in text
    assert "22,876" in text
    assert "$604/mo" in text
    assert "4 non-standard" in text
    assert f"{gbi_app.df['Opportunity_Score'].mean():.1f} / 100" in text


def test_tab1_kpi_banner_reactive_to_filters_donut_reset_and_empty():
    # Consolidated KPI strip & lookup dropdown (no duplicate banner or selector)
    assert _find_component_by_id(gbi_app.app.layout, "kpi-summary-strip") is not None
    assert _find_component_by_id(gbi_app.app.layout, "tab1-kpi-banner") is None
    assert _find_component_by_id(gbi_app.app.layout, "program-selector") is None

    # Active Pilot filter
    _, _, _, search_opts, _, _ = gbi_app._update_dashboards_callback(
        gbi_app.DEFAULT_METRIC,
        ["Active Pilot"],
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
        None,
    )
    banner_active, _, _, _, _ = gbi_app.update_kpi_and_badges_callback(
        ["Active Pilot"],
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
    )
    active_df = gbi_app.filter_dataframe(
        ["Active Pilot"], gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, None
    )
    active_text = _extract_text(banner_active)
    assert f"{len(active_df)}" in active_text
    assert f"{int(active_df['Cohort_Size'].sum()):,}" in active_text
    assert len(search_opts) == len(active_df)

    # Donut slice override
    _, _, _, donut_opts, _, _ = gbi_app._update_dashboards_callback(
        gbi_app.DEFAULT_METRIC,
        gbi_app.ALL_STATUSES,
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        "Public ARPA",
        None,
    )
    banner_donut, _, _, _, _ = gbi_app.update_kpi_and_badges_callback(
        gbi_app.ALL_STATUSES,
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        "Public ARPA",
    )
    arpa_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, "Public ARPA"
    )
    assert f"{len(arpa_df)}" in _extract_text(banner_donut)
    assert len(donut_opts) == len(arpa_df)

    # Empty filter result -> 0 counts and N/A averages without crashing
    _, _, _, empty_opts, _, alert_msg = gbi_app._update_dashboards_callback(
        gbi_app.DEFAULT_METRIC,
        [],
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
        None,
    )
    banner_empty, _, _, _, _ = gbi_app.update_kpi_and_badges_callback(
        [],
        gbi_app.ALL_DEMOS,
        gbi_app.ALL_FUNDING,
        None,
    )
    empty_text = _extract_text(banner_empty)
    assert '"0"' in empty_text
    assert "N/A" in empty_text
    assert empty_opts == []
    assert "No programs match" in alert_msg


def test_quick_jurisdiction_search_layout_and_opens_offcanvas_with_disbursement():
    dropdown = _find_component_by_id(gbi_app.app.layout, "jurisdiction-search")
    assert dropdown is not None
    assert dropdown["props"]["searchable"] is True
    assert len(dropdown["props"]["options"]) == 40
    assert _find_component_by_id(gbi_app.app.layout, "open-details-btn") is not None
    assert not hasattr(gbi_app, "open_offcanvas_from_search")

    # Changing jurisdiction-search must not automatically open offcanvas-details (WCAG 3.2.2)
    for meta in gbi_app.app.callback_map.values():
        input_ids = {
            f"{inp['id']}.{inp['property']}"
            for inp in meta.get("inputs", [])
            if isinstance(inp.get("id"), str)
        }
        output_ids = {
            f"{out['id']}.{out['property']}"
            for out in (
                meta.get("output", [])
                if isinstance(meta.get("output"), list)
                else [meta.get("output")]
            )
            if isinstance(out, dict) and isinstance(out.get("id"), str)
        }
        if "jurisdiction-search.value" in input_ids:
            assert "offcanvas-details.is_open" not in output_ids

    target = "Flint, MI (Rx Kids)"
    is_open, content = _run_with_triggered(
        "open-details-btn.n_clicks",
        1,
        gbi_app._keyboard_program_details_callback,
        1,
        [],
        None,
        False,
        target,
        None,
        None,
    )
    active_jurisdiction = _run_with_triggered(
        "jurisdiction-search.value",
        target,
        gbi_app.sync_active_jurisdiction,
        None,
        None,
        None,
        target,
        None,
        None,
        None,
    )
    assert is_open is True
    assert active_jurisdiction == target
    serialized = _extract_text(content)
    assert target in serialized
    assert "$1,500 prenatal + $500/mo" in serialized


def test_pin_unpin_max_4_limit_and_clear_workflow():
    pilots = gbi_app.df["Jurisdiction"].head(5).tolist()
    pinned = []

    # Pin first 4 pilots
    for idx in range(4):
        pinned, msg, status_msg = _run_with_triggered(
            "offcanvas-pin-btn.n_clicks",
            idx + 1,
            gbi_app.manage_pinned_pilots,
            idx + 1,
            [],
            [],
            None,
            None,
            pilots[idx],
            pinned,
        )
        assert len(pinned) == idx + 1
        assert msg is None
        assert pilots[idx] in status_msg

    # Attempt to pin a 5th pilot -> blocked with inline limit message, existing pins preserved
    pinned_after_fifth, limit_msg, limit_status = _run_with_triggered(
        "offcanvas-pin-btn.n_clicks",
        5,
        gbi_app.manage_pinned_pilots,
        5,
        [],
        [],
        None,
        None,
        pilots[4],
        pinned,
    )
    assert pinned_after_fifth == pilots[:4]
    assert limit_msg is not None
    assert "limit" in limit_msg.lower()
    assert "4" in limit_msg
    assert limit_status == limit_msg

    # Verify UI sync displays inline limit feedback and enables Compare button
    ui_outputs = gbi_app.sync_pinned_comparison_ui(pinned_after_fifth, pilots[4], limit_msg)
    offcanvas_feedback = ui_outputs[4]
    tray_feedback = ui_outputs[8]
    compare_disabled = ui_outputs[10]
    clear_disabled = ui_outputs[11]
    assert "limit" in _extract_text(offcanvas_feedback).lower()
    assert "limit" in _extract_text(tray_feedback).lower()
    assert compare_disabled is False
    assert clear_disabled is False

    # Remove one individual pin via tray chip
    chip_prop = (
        json.dumps({"index": pilots[1], "type": "unpin-chip-btn"}, separators=(",", ":"))
        + ".n_clicks"
    )
    pinned_after_remove, msg_after_remove, remove_status = _run_with_triggered(
        chip_prop,
        1,
        gbi_app.manage_pinned_pilots,
        5,
        [0, 1, 0, 0],
        [],
        None,
        None,
        pilots[4],
        pinned_after_fifth,
    )
    assert pilots[1] not in pinned_after_remove
    assert len(pinned_after_remove) == 3
    assert msg_after_remove is None
    assert pilots[1] in remove_status

    # Clear all pins
    pinned_cleared, msg_cleared, clear_status = _run_with_triggered(
        "clear-pins-btn.n_clicks",
        1,
        gbi_app.manage_pinned_pilots,
        5,
        [],
        [],
        1,
        None,
        pilots[4],
        pinned_after_remove,
    )
    assert pinned_cleared == []
    assert msg_cleared is None
    assert "cleared" in clear_status.lower()


def test_comparison_modal_renders_all_required_fields_and_fallbacks():
    # Include a pilot with Evaluation Score + raw tiered/compound Disbursement_Monthly + missing Effectiveness_Score
    pinned = [
        "Denver, CO (Basic Income Project)",
        "Flint, MI (Rx Kids)",
        "Durham, NC",
    ]
    modal_body = gbi_app.build_comparison_modal_body(pinned)
    text = _extract_text(modal_body)

    # All 3 jurisdictions present
    for name in pinned:
        assert name in text

    # All 12 required field labels present
    for label in [
        "Status",
        "Demographic",
        "Cohort Size",
        "Monthly Disbursement",
        "Timeline",
        "Funding Category",
        "Intake Partner",
        "Disbursement Partner",
        "Need Index",
        "Viability Score",
        "Opportunity Score",
        "Effectiveness Score",
    ]:
        assert label in text

    # Verbatim Disbursement_Monthly strings preserved
    assert "$500 - $1,000 tiered" in text
    assert "$1,500 prenatal + $500/mo" in text
    assert "TBD" in text

    # Missing Effectiveness_Score shows clear fallback text
    assert "Not yet evaluated" in text

    # Modal opens when >= 2 pilots pinned and closes if < 2
    assert (
        _run_with_triggered(
            "open-compare-modal-btn.n_clicks",
            1,
            gbi_app.toggle_comparison_modal,
            1,
            None,
            pinned,
            False,
        )
        is True
    )
    assert (
        _run_with_triggered(
            "close-compare-modal-btn.n_clicks",
            1,
            gbi_app.toggle_comparison_modal,
            1,
            1,
            pinned,
            True,
        )
        is False
    )
    assert (
        _run_with_triggered(
            "pinned-pilots-store.data",
            [pinned[0]],
            gbi_app.toggle_comparison_modal,
            1,
            None,
            [pinned[0]],
            True,
        )
        is False
    )


def test_manage_pinned_pilots_handles_missing_empty_and_falsy_ctx():
    pilots = gbi_app.df["Jurisdiction"].head(2).tolist()
    no_op = (dash.no_update, dash.no_update, dash.no_update)

    # Direct call outside a Dash callback context returns no_update without raising
    assert gbi_app.manage_pinned_pilots(1, [], [], None, None, pilots[0], []) == no_op

    # Empty triggered list returns no_update
    empty_ctx = type("Ctx", (), {"triggered_id": None, "triggered": []})()
    with patch.object(gbi_app, "ctx", empty_ctx):
        assert gbi_app.manage_pinned_pilots(1, [], [], None, None, pilots[0], []) == no_op

    # Falsy click values (None and 0) on static and pattern-matching ALL buttons return no_update
    chip_prop = (
        json.dumps({"index": pilots[0], "type": "unpin-chip-btn"}, separators=(",", ":"))
        + ".n_clicks"
    )
    for prop_id in ("offcanvas-pin-btn.n_clicks", chip_prop):
        for falsy_val in (None, 0):
            res = _run_with_triggered(
                prop_id,
                falsy_val,
                gbi_app.manage_pinned_pilots,
                falsy_val,
                [falsy_val],
                [],
                None,
                None,
                pilots[0],
                [pilots[0]],
            )
            assert res == no_op


def test_manage_pinned_pilots_handles_pattern_matching_dict_ids():
    pilots = gbi_app.df["Jurisdiction"].head(3).tolist()
    # Include a jurisdiction containing a period if present in the dataset
    dotted = [j for j in gbi_app.df["Jurisdiction"].tolist() if "." in j]
    target = dotted[0] if dotted else pilots[0]
    other = next(j for j in pilots if j != target)
    initial_pins = [target, other]

    modal_unpin_prop = (
        json.dumps({"index": target, "type": "modal-unpin-btn"}, separators=(",", ":"))
        + ".n_clicks"
    )
    updated, limit_msg, status_msg = _run_with_triggered(
        modal_unpin_prop,
        1,
        gbi_app.manage_pinned_pilots,
        None,
        [],
        [1, 0],
        None,
        None,
        target,
        initial_pins,
    )
    assert updated == [other]
    assert limit_msg is None
    assert target in status_msg

    # Non-matching pattern-matching dict type returns no_update
    unknown_prop = (
        json.dumps({"index": target, "type": "other-btn"}, separators=(",", ":")) + ".n_clicks"
    )
    assert _run_with_triggered(
        unknown_prop,
        1,
        gbi_app.manage_pinned_pilots,
        None,
        [],
        [],
        None,
        None,
        target,
        initial_pins,
    ) == (dash.no_update, dash.no_update, dash.no_update)


def test_comparison_tray_hoisted_above_all_tab_panels_in_main_content():
    main_content = _find_component_by_id(gbi_app.app.layout, "main-content")
    assert main_content is not None

    children = main_content["props"]["children"]
    child_ids = [
        child.get("props", {}).get("id")
        for child in children
        if isinstance(child, dict) and isinstance(child.get("props"), dict)
    ]

    assert "comparison-tray-container" in child_ids
    for panel_id in ("tab-1-panel", "tab-market-panel", "tab-2-panel"):
        assert panel_id in child_ids
        assert child_ids.index("comparison-tray-container") < child_ids.index(panel_id)

    tray_container = _find_component_by_id(main_content, "comparison-tray-container")
    tray = _find_component_by_id(tray_container, "comparison-tray-bar")
    assert tray is not None

    # Tray must NOT be nested inside any individual tab panel
    for panel_id in ("tab-1-panel", "tab-market-panel", "tab-2-panel"):
        panel = _find_component_by_id(main_content, panel_id)
        assert _find_component_by_id(panel, "comparison-tray-bar") is None

    # All existing tray control IDs preserved
    for control_id in (
        "pinned-count-badge",
        "comparison-tray-chips",
        "open-compare-modal-btn",
        "tray-export-brief-btn",
        "clear-pins-btn",
        "comparison-tray-feedback",
    ):
        assert _find_component_by_id(tray, control_id) is not None

    # Switching tabs only hides inactive tab panels, not comparison-tray-bar
    for active_tab, expected in [
        ("tab-1", ({"display": "block"}, {"display": "none"}, {"display": "none"})),
        ("tab-market", ({"display": "none"}, {"display": "block"}, {"display": "none"})),
        ("tab-2", ({"display": "none"}, {"display": "none"}, {"display": "block"})),
    ]:
        assert gbi_app.toggle_tab_panels(active_tab) == expected


def test_offcanvas_compare_button_layout_sync_modal_open_and_drawer_close():
    pin_controls = _find_component_by_id(gbi_app.app.layout, "offcanvas-pin-controls")
    assert pin_controls is not None

    compare_btn = _find_component_by_id(pin_controls, "offcanvas-compare-btn")
    assert compare_btn is not None
    assert compare_btn["props"]["disabled"] is True
    assert "Compare (0)" in _extract_text(compare_btn)

    pilots = gbi_app.df["Jurisdiction"].head(2).tolist()

    # 0 pinned -> disabled
    ui_zero = gbi_app.sync_pinned_comparison_ui([], pilots[0], None)
    assert "Compare (0)" in _extract_text(ui_zero[13])
    assert ui_zero[14] is True
    assert gbi_app.sync_export_buttons_disabled([]) == (True, True, True)

    # 1 pinned -> disabled
    ui_one = gbi_app.sync_pinned_comparison_ui([pilots[0]], pilots[0], None)
    assert "Compare (1)" in _extract_text(ui_one[9])
    assert ui_one[10] is True
    assert "Compare (1)" in _extract_text(ui_one[13])
    assert ui_one[14] is True
    assert gbi_app.sync_export_buttons_disabled([pilots[0]]) == (True, True, True)

    # 2 pinned -> enabled
    ui_two = gbi_app.sync_pinned_comparison_ui(pilots, pilots[1], None)
    assert "Compare (2)" in _extract_text(ui_two[9])
    assert ui_two[10] is False
    assert "Compare (2)" in _extract_text(ui_two[13])
    assert ui_two[14] is False
    assert gbi_app.sync_export_buttons_disabled(pilots) == (False, False, False)

    # Clicking offcanvas-compare-btn with < 2 pinned keeps modal closed and drawer unchanged
    assert (
        _run_with_triggered(
            "offcanvas-compare-btn.n_clicks",
            1,
            gbi_app.toggle_comparison_modal,
            None,
            None,
            [pilots[0]],
            1,
            False,
        )
        is False
    )
    assert gbi_app.close_offcanvas_on_compare(1, [pilots[0]]) is dash.no_update
    assert gbi_app.close_offcanvas_on_compare(0, pilots) is dash.no_update
    assert gbi_app.close_offcanvas_on_compare(None, pilots) is dash.no_update

    # Clicking offcanvas-compare-btn with >= 2 pinned opens modal and closes offcanvas drawer
    assert (
        _run_with_triggered(
            "offcanvas-compare-btn.n_clicks",
            1,
            gbi_app.toggle_comparison_modal,
            None,
            None,
            pilots,
            1,
            False,
        )
        is True
    )
    assert gbi_app.close_offcanvas_on_compare(1, pilots) is False
