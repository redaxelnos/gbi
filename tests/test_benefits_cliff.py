"""Unit and integration tests for the offline Household Benefits Cliff Simulator."""

from __future__ import annotations

import json
import time

import dash
import pytest

import app as gbi_app
import benefits_cliff as bc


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


def test_benefit_rules_json_covers_all_50_states_and_dc_offline():
    rules = bc.load_benefit_rules()
    assert len(rules["states"]) == 51  # 50 states + DC
    for code in ("MI", "CA", "NY", "TX", "NC", "VA", "AK", "HI", "DC"):
        assert code in rules["states"]
    assert "federal_poverty_level" in rules
    assert "snap" in rules
    assert "medicaid" in rules
    assert "tanf" in rules
    assert "eitc" in rules
    assert "disclaimer" in rules["metadata"]


def test_snap_zero_mid_and_high_income_and_counted_vs_waived():
    # Zero income family of 3 in MI receives max SNAP allotment ($768)
    snap_zero = bc.calculate_snap(
        earned_income=0, counted_unearned=0, household_size=3, state_code="MI"
    )
    assert snap_zero == 768.0

    # At $2,200 earned income, counting a $500 stipend reduces SNAP by 30% of $500 ($150)
    snap_waived = bc.calculate_snap(
        earned_income=2200, counted_unearned=0, household_size=3, state_code="MI"
    )
    snap_counted = bc.calculate_snap(
        earned_income=2200, counted_unearned=500, household_size=3, state_code="MI"
    )
    assert snap_waived > 0
    assert snap_counted < snap_waived
    assert snap_waived - snap_counted == pytest.approx(150.0, abs=1.0)

    # High income ($6,000/mo) phases out SNAP completely
    snap_high = bc.calculate_snap(
        earned_income=6000, counted_unearned=0, household_size=3, state_code="MI"
    )
    assert snap_high == 0.0


def test_medicaid_expansion_vs_non_expansion_and_cliffs():
    # Expansion state (MI): adult (138% FPL) + 2 children (217% FPL) covered at $0
    med_mi_zero = bc.calculate_medicaid(0, 0, household_size=3, state_code="MI")
    assert med_mi_zero == 820.0  # $420 adult + 2 * $200 children

    # At $2,600 earned income + $500 counted stipend = $3,100 > MI adult 138% FPL (~$3,065), adult loses Medicaid
    med_mi_waived = bc.calculate_medicaid(2600, 0, household_size=3, state_code="MI")
    med_mi_counted = bc.calculate_medicaid(2600, 500, household_size=3, state_code="MI")
    assert med_mi_waived == 820.0
    assert med_mi_counted == 400.0  # Only children remain covered

    # Non-expansion state (TX, 16% FPL adult limit): adult loses Medicaid even at $600/mo
    med_tx_mid = bc.calculate_medicaid(600, 0, household_size=3, state_code="TX")
    assert med_tx_mid == 400.0

    # High income ($6,000/mo) phases out all Medicaid/CHIP
    assert bc.calculate_medicaid(6000, 0, household_size=3, state_code="MI") == 0.0


def test_tanf_single_adult_zero_and_family_dollar_for_dollar_stipend_offset():
    # Single adult (size 1, 0 children) receives $0 TANF
    assert bc.calculate_tanf(0, 0, household_size=1, state_code="MI") == 0.0

    # Zero-income family of 3 in MI receives max grant ($492) when waived, $0 when $500 stipend counted
    tanf_waived = bc.calculate_tanf(0, 0, household_size=3, state_code="MI")
    tanf_counted = bc.calculate_tanf(0, 500, household_size=3, state_code="MI")
    assert tanf_waived == 492.0
    assert tanf_counted == 0.0

    # High income ($6,000/mo) receives $0 TANF
    assert bc.calculate_tanf(6000, 0, household_size=3, state_code="MI") == 0.0


def test_eitc_zero_phase_in_phase_out_and_state_match():
    # Zero earned income receives $0 EITC
    assert bc.calculate_eitc(0, 0, household_size=3, state_code="MI") == 0.0

    # Mid income ($1,500/mo) receives federal + 30% MI match, higher than TX (0% state match)
    eitc_mi = bc.calculate_eitc(1500, 0, household_size=3, state_code="MI")
    eitc_tx = bc.calculate_eitc(1500, 0, household_size=3, state_code="TX")
    assert eitc_mi > eitc_tx > 0
    assert eitc_mi == pytest.approx(eitc_tx * 1.3, rel=1e-2)

    # High income ($6,000/mo = $72,000/yr) phases out EITC to $0
    assert bc.calculate_eitc(6000, 0, household_size=3, state_code="MI") == 0.0


def test_simulate_income_curve_detects_cliffs_and_meets_500ms_budget():
    t0 = time.perf_counter()
    sim = bc.simulate_income_curve(stipend=500, household_size=3, state_code="MI")
    snap = bc.calculate_household_snapshot(2600, 500, 3, "MI")
    fig = bc.build_benefits_cliff_figure(sim, 2600, "compare", "Flint, MI (Rx Kids)")
    table = bc.build_benefits_cliff_breakdown_table(snap, "compare")
    elapsed_ms = (time.perf_counter() - t0) * 1000.0

    assert elapsed_ms < 500.0
    assert len(sim["points"]) == 61  # $0 to $6,000 in $100 steps
    assert len(sim["cliffs_counted"]) > 0
    assert all(c["marginal_loss_pct"] > 50.0 for c in sim["cliffs_counted"])

    # Waived net gain equals full stipend; counted net gain is lower due to benefit loss
    assert snap["waived"]["net_gain"] == pytest.approx(500.0)
    assert snap["counted"]["net_gain"] < snap["waived"]["net_gain"]
    assert snap["waiver_savings"] > 0

    # Figure has traces, title, and cliff annotation; breakdown table has all 4 programs
    assert len(fig.data) >= 7
    assert "Flint, MI (Rx Kids)" in fig.layout.title.text
    table_text = _extract_text(table)
    for prog in ("SNAP", "Medicaid", "TANF", "EITC"):
        assert prog in table_text


def test_all_40_pilots_preset_extraction_and_non_numeric_default():
    rules = bc.load_benefit_rules()
    defaulted_pilots = []
    for _, row in gbi_app.df.iterrows():
        jurisdiction = str(row["Jurisdiction"])
        state = bc.extract_state_from_jurisdiction(jurisdiction, rules=rules)
        size = bc.infer_household_size(row.get("Demographic"))
        stipend, used_default = bc.extract_pilot_stipend(
            row.get("Monthly_Amount_Min"),
            row.get("Monthly_Amount_Max"),
        )
        assert state in rules["states"]
        assert 1 <= size <= 6
        assert 0 <= stipend <= 1500
        if used_default:
            defaulted_pilots.append(jurisdiction)
            assert stipend == 500

    # Exactly the 2 pilots without numeric amounts default cleanly to $500/mo
    assert set(defaulted_pilots) == {"Durham, NC", "Richmond, VA"}

    # Applying preset for Durham, NC returns $500 and inline note
    st, sz, stip, note = gbi_app.apply_cliff_pilot_preset("Durham, NC")
    assert st == "NC"
    assert stip == 500
    assert 1 <= sz <= 6
    assert "defaulting cleanly to $500/mo" in _extract_text(note)

    # Applying preset for Flint, MI (Rx Kids) returns MI, size 3, $500, no warning note
    st_flint, sz_flint, stip_flint, note_flint = gbi_app.apply_cliff_pilot_preset(
        "Flint, MI (Rx Kids)"
    )
    assert (st_flint, sz_flint, stip_flint, note_flint) == ("MI", 3, 500, "")


def test_view_toggle_drawer_button_callbacks_and_url_roundtrip():
    assert "cliff" in gbi_app.ALLOWED_PRIMARY_VIEWS
    assert gbi_app.toggle_primary_view("cliff") == ({"display": "none"}, {"display": "none"})
    assert gbi_app.toggle_cliff_view("cliff") == {"display": "block"}
    assert gbi_app.toggle_cliff_view("map") == {"display": "none"}

    # Offcanvas content renders Simulate Benefits Cliff button for Flint, MI (Rx Kids)
    flint_row = gbi_app.df[gbi_app.df["Jurisdiction"] == "Flint, MI (Rx Kids)"].iloc[0]
    drawer_content = gbi_app.build_offcanvas_content(flint_row)
    drawer_text = _extract_text(drawer_content)
    assert "Simulate Benefits Cliff" in drawer_text
    assert "offcanvas-simulate-cliff-btn" in drawer_text

    # Simulator callback updates cleanly across rule modes
    for mode in ("compare", "waived", "counted"):
        label, fig, summary, companion_tbl, breakdown_tbl = gbi_app.update_benefits_cliff_simulator(
            state_code="MI",
            household_size=3,
            earned_income=2200,
            stipend=500,
            rule_mode=mode,
            pilot_preset="Flint, MI (Rx Kids)",
            primary_view="cliff",
        )
        assert label == "$2,200/mo"
        assert len(fig.data) >= 6
        assert "Michigan" in _extract_text(summary)
        assert "Monthly Earned Income" in _extract_text(companion_tbl)
        assert "Waiver Savings" in _extract_text(breakdown_tbl)

    # URL serialization & hydration round-trip preserves view=cliff and pilot
    query = gbi_app.sync_state_to_url(
        active_tab=gbi_app.DEFAULT_TAB,
        selected_metric=gbi_app.DEFAULT_METRIC,
        selected_statuses=gbi_app.ALL_STATUSES,
        selected_demos=[],
        selected_funding=[],
        donut_funding=None,
        active_jurisdiction=None,
        offcanvas_is_open=False,
        pinned_pilots=[],
        primary_view="cliff",
        cliff_pilot="Flint, MI (Rx Kids)",
        current_search="",
    )
    assert "view=cliff" in query
    assert "pilot=" in query

    parsed = gbi_app.parse_url_state(query)
    assert parsed["primary_view"] == "cliff"
    assert parsed["pilot"] == "Flint, MI (Rx Kids)"

    # Hydrating view=cliff&pilot=... sets primary_view='cliff' and keeps drawer closed
    hydrated = gbi_app.hydrate_state_from_url(query)
    assert hydrated[16] == "cliff"
    assert hydrated[5] == "Flint, MI (Rx Kids)"
    assert hydrated[6] is dash.no_update  # drawer stays closed

    # Cliff preset hydration restores the selected pilot from URL
    hydrated_preset = gbi_app.hydrate_cliff_preset_from_url(query, current_preset="__custom__")
    assert hydrated_preset == "Flint, MI (Rx Kids)"
