"""Tests for structured State, Preemption Risk, and Benefits Waiver Exposure filters."""

from __future__ import annotations

import copy
import csv
import io
import json
from pathlib import Path

import dash
import pytest

import app as gbi_app
from scripts import build_csv, validate_data, validation_common

REPO_ROOT = Path(__file__).resolve().parents[1]


def _walk_components(node):
    if node is None:
        return
    if isinstance(node, (list, tuple)):
        for item in node:
            yield from _walk_components(item)
        return
    yield node
    children = getattr(node, "children", None)
    if children is not None:
        yield from _walk_components(children)


def _extract_text(node) -> str:
    if node is None:
        return ""
    if isinstance(node, (str, int, float)):
        return str(node)
    if isinstance(node, (list, tuple)):
        return " ".join(_extract_text(item) for item in node if item is not None)
    children = getattr(node, "children", None)
    return _extract_text(children)


def test_dataset_populates_40_pilots_across_22_states_and_3_tiers_each():
    assert len(gbi_app.df) == 40
    assert len(gbi_app.ALL_STATES) == 22
    assert gbi_app.ALL_PREEMPTION_RISKS == ["None", "Moderate Scrutiny", "Enjoined / Preempted"]
    assert gbi_app.ALL_WAIVER_EXPOSURES == ["None", "Moderate", "Elevated"]

    preemption_counts = gbi_app.df["Preemption_Risk"].value_counts().to_dict()
    assert preemption_counts == {
        "None": 25,
        "Moderate Scrutiny": 12,
        "Enjoined / Preempted": 3,
    }

    waiver_counts = gbi_app.df["Waiver_Exposure"].value_counts().to_dict()
    assert waiver_counts == {
        "None": 3,
        "Moderate": 30,
        "Elevated": 7,
    }

    # Verify every row's penalties match Viability_Math deterministically
    for _, row in gbi_app.df.iterrows():
        expected_preempt, expected_waiver = validation_common.parse_viability_penalties(
            row["Viability_Math"]
        )
        assert int(row["Preemption_Penalty"]) == expected_preempt
        assert int(row["Waiver_Penalty"]) == expected_waiver
        assert row["Preemption_Risk"] == validation_common.classify_preemption_risk(
            expected_preempt
        )
        assert row["Waiver_Exposure"] == validation_common.classify_waiver_exposure(expected_waiver)


def test_build_csv_and_validate_data_reject_penalty_or_tier_mismatches(tmp_path):
    payload = json.loads((REPO_ROOT / "data" / "gbi_programs.json").read_text(encoding="utf-8"))

    # Mismatched Preemption_Penalty vs Viability_Math
    bad_payload = copy.deepcopy(payload)
    bad_payload["programs"][0]["Preemption_Penalty"] = -15
    with pytest.raises(build_csv.ValidationError) as exc_info:
        build_csv.validate_dataset(bad_payload)
    assert any("Preemption_Penalty" in err for err in exc_info.value.errors)

    # Mismatched Waiver_Exposure vs Waiver_Penalty
    bad_waiver = copy.deepcopy(payload)
    bad_waiver["programs"][0]["Waiver_Exposure"] = "Elevated"
    with pytest.raises(build_csv.ValidationError) as exc_info2:
        build_csv.validate_dataset(bad_waiver)
    assert any("Waiver_Exposure" in err for err in exc_info2.value.errors)

    # Mismatched State vs Jurisdiction
    bad_state = copy.deepcopy(payload)
    bad_state["programs"][0]["State"] = "TX"
    with pytest.raises(build_csv.ValidationError) as exc_info3:
        build_csv.validate_dataset(bad_state)
    assert any("does not match Jurisdiction state" in err for err in exc_info3.value.errors)

    # CSV validator also catches penalty mismatch
    csv_path = tmp_path / "bad_penalties.csv"
    with open(REPO_ROOT / "gbi_master_database.csv", newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
        fieldnames = list(rows[0].keys())
    rows[0]["Waiver_Penalty"] = "-20"
    with open(csv_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    errors, _ = validate_data.validate_csv(str(csv_path))
    assert any("Waiver_Penalty" in err and "Viability_Math" in err for err in errors)


def test_filter_dataframe_by_preemption_state_and_waiver():
    # Acceptance criterion: Enjoined / Preempted returns exact 3 pilots
    enjoined_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        selected_preemption=["Enjoined / Preempted"],
    )
    assert set(enjoined_df["Jurisdiction"]) == {
        "Harris County, TX (Uplift Harris)",
        "Austin, TX (Austin GI)",
        "Polk County, IA (UpLift)",
    }

    # Acceptance criterion: State = VA returns Alexandria, VA and Richmond, VA
    va_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        selected_states=["VA"],
    )
    assert set(va_df["Jurisdiction"]) == {"Alexandria, VA (ARISE)", "Richmond, VA"}

    # Combined NC + VA + Moderate Scrutiny + Elevated waiver returns Durham, NC and Richmond, VA
    combined_df = gbi_app.filter_dataframe(
        gbi_app.ALL_STATUSES,
        [],
        [],
        selected_states=["NC", "VA"],
        selected_preemption=["Moderate Scrutiny"],
        selected_waiver=["Elevated"],
    )
    assert set(combined_df["Jurisdiction"]) == {"Durham, NC", "Richmond, VA"}


def test_url_state_roundtrip_and_hydration_for_state_preemption_waiver():
    query = "?state=NC&preemption=Moderate+Scrutiny&waiver=Elevated"
    parsed = gbi_app.parse_url_state(query)
    assert parsed["states"] == ["NC"]
    assert parsed["preemption"] == ["Moderate Scrutiny"]
    assert parsed["waiver"] == ["Elevated"]

    serialized = gbi_app.serialize_url_state(
        states=parsed["states"],
        preemption=parsed["preemption"],
        waiver=parsed["waiver"],
    )
    assert serialized == query

    # Default (empty or all selected) omits parameters
    assert gbi_app.serialize_url_state(states=[], preemption=[], waiver=[]) == ""
    assert (
        gbi_app.serialize_url_state(
            states=gbi_app.ALL_STATES,
            preemption=gbi_app.ALL_PREEMPTION_RISKS,
            waiver=gbi_app.ALL_WAIVER_EXPOSURES,
        )
        == ""
    )

    # Invalid values are ignored safely
    invalid_parsed = gbi_app.parse_url_state("?state=ZZ&preemption=FakeTier&waiver=Unknown")
    assert invalid_parsed["states"] == []
    assert invalid_parsed["preemption"] == []
    assert invalid_parsed["waiver"] == []

    # Hydrate and sync round-trip
    hydrated = gbi_app.hydrate_state_from_url(query)
    assert hydrated[-3] == ["NC"]
    assert hydrated[-2] == ["Moderate Scrutiny"]
    assert hydrated[-1] == ["Elevated"]

    synced = gbi_app.sync_state_to_url(
        gbi_app.DEFAULT_TAB,
        gbi_app.DEFAULT_METRIC,
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        None,
        False,
        [],
        selected_states=["NC"],
        selected_preemption=["Moderate Scrutiny"],
        selected_waiver=["Elevated"],
    )
    assert synced == query

    # Filtered dataset for that URL contains Durham, NC
    filtered = gbi_app.filter_dataframe(
        parsed["statuses"],
        parsed["demos"],
        parsed["funding"],
        selected_states=parsed["states"],
        selected_preemption=parsed["preemption"],
        selected_waiver=parsed["waiver"],
    )
    assert list(filtered["Jurisdiction"]) == ["Durham, NC"]


def test_active_filter_badge_and_reset_policy_filters():
    badge_text, badge_color = gbi_app.build_active_filter_badge(
        gbi_app.ALL_STATUSES,
        [],
        [],
        None,
        2,
        selected_states=["NC", "VA"],
        selected_preemption=["Moderate Scrutiny"],
        selected_waiver=["Elevated"],
    )
    assert badge_color == "primary"
    assert "State: NC, VA" in badge_text
    assert "Preemption: Moderate Scrutiny" in badge_text
    assert "Waiver: Elevated" in badge_text
    assert "2 / 40 programs" in badge_text

    assert gbi_app.reset_policy_filters(None, None, None) == (
        dash.no_update,
        dash.no_update,
        dash.no_update,
    )
    assert gbi_app.reset_policy_filters(1, None, None) == ([], [], [])


def test_comparison_modal_renders_state_preemption_and_waiver_rows_with_badges():
    pinned = ["Durham, NC", "Harris County, TX (Uplift Harris)", "Stockton, CA (SEED)"]
    body = gbi_app.build_comparison_modal_body(pinned)
    text = _extract_text(body)

    assert "State" in text
    assert "Preemption Risk" in text
    assert "Benefits Waiver Exposure" in text
    assert "Moderate Scrutiny (-20)" in text
    assert "Enjoined / Preempted (-85)" in text
    assert "Elevated (-15)" in text

    # Full cited CSV export includes all 5 new columns
    csv_text = gbi_app.build_cited_comparison_csv(pinned)
    rows = list(csv.DictReader(io.StringIO(csv_text)))
    assert len(rows) == 3
    for col in (
        "State",
        "Preemption_Risk",
        "Preemption_Penalty",
        "Waiver_Exposure",
        "Waiver_Penalty",
    ):
        assert col in rows[0]


def test_offcanvas_drawer_renders_policy_risk_badges_above_score_formulas():
    row = gbi_app.df[gbi_app.df["Jurisdiction"] == "St. Louis, MO (STL GBI)"].iloc[0]
    drawer = gbi_app.build_offcanvas_content(row)
    children = list(drawer.children)

    risk_idx = next(
        i
        for i, child in enumerate(children)
        if getattr(child, "id", None) == "offcanvas-policy-risk-profile"
    )
    formula_idx = next(
        i
        for i, child in enumerate(children)
        if "Score Calculations & Formulas" in _extract_text(child)
    )
    assert risk_idx < formula_idx

    risk_text = _extract_text(children[risk_idx])
    assert "Preemption Risk:" in risk_text
    assert "Moderate Scrutiny (-20)" in risk_text
    assert "Benefits Waiver Exposure:" in risk_text
    assert "Moderate (-12)" in risk_text
