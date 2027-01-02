"""Unit tests for National Directory visible-row CSV export, sorting, reset, and badge sync."""

from __future__ import annotations

import csv
import importlib
import io
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

streamlit_app = importlib.import_module("streamlit_app")
validation_common = importlib.import_module("scripts.validation_common")


def _parse_csv(csv_text: str) -> tuple[list[str], list[dict[str, str]]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    return list(reader.fieldnames or []), list(reader)


def test_directory_search_syncs_visible_rows_and_full_cited_csv():
    df = streamlit_app.load_dataset()
    # Pick a specific jurisdiction token from the live dataset
    target = str(df["Jurisdiction"].iloc[0])
    token = target.split(",")[0]

    visible_df = streamlit_app.prepare_directory_dataframe(df, search_term=token)
    assert not visible_df.empty
    assert len(visible_df) < len(df)

    csv_text = streamlit_app.build_directory_export_csv(df, search_term=token)
    headers, rows = _parse_csv(csv_text)

    assert headers == validation_common.CSV_COLUMNS
    assert len(headers) == len(streamlit_app.FULL_EXPORT_COLUMNS)
    assert [r["Jurisdiction"] for r in rows] == visible_df["Jurisdiction"].astype(str).tolist()
    assert target in [r["Jurisdiction"] for r in rows]


def test_directory_search_treats_regex_metacharacters_literally():
    df = streamlit_app.load_dataset()
    # Should not raise re.error on unbalanced regex characters
    visible_df = streamlit_app.prepare_directory_dataframe(df, search_term="(")
    csv_text = streamlit_app.build_directory_export_csv(df, search_term="(")
    headers, rows = _parse_csv(csv_text)

    assert headers == validation_common.CSV_COLUMNS
    assert [r["Jurisdiction"] for r in rows] == visible_df["Jurisdiction"].astype(str).tolist()


def test_directory_single_and_multi_column_sort_match_export_order():
    df = streamlit_app.load_dataset()

    # Single-column numeric sort descending
    sorted_opp = streamlit_app.prepare_directory_dataframe(
        df, sort_by="Opportunity_Score", sort_ascending=False
    )
    csv_opp = streamlit_app.build_directory_export_csv(
        df, sort_by="Opportunity_Score", sort_ascending=False
    )
    headers, rows_opp = _parse_csv(csv_opp)
    assert headers == validation_common.CSV_COLUMNS
    assert [r["Jurisdiction"] for r in rows_opp] == sorted_opp["Jurisdiction"].astype(str).tolist()

    scores = sorted_opp["Opportunity_Score"].dropna().tolist()
    assert scores == sorted(scores, reverse=True)

    # Multi-column sort: Status ascending, Opportunity_Score descending
    sorted_multi = streamlit_app.prepare_directory_dataframe(
        df,
        sort_by=["Status", "Opportunity_Score"],
        sort_ascending=[True, False],
    )
    csv_multi = streamlit_app.build_directory_export_csv(
        df,
        sort_by=["Status", "Opportunity_Score"],
        sort_ascending=[True, False],
    )
    _, rows_multi = _parse_csv(csv_multi)
    assert [r["Jurisdiction"] for r in rows_multi] == (
        sorted_multi["Jurisdiction"].astype(str).tolist()
    )

    # Verify Status is non-decreasing case-insensitively
    statuses = [str(s).lower() for s in sorted_multi["Status"].dropna().tolist()]
    assert statuses == sorted(statuses)


def test_directory_zero_matching_rows_exports_valid_header_only_csv():
    df = streamlit_app.load_dataset()
    impossible_query = "__NO_MATCHING_GBI_PROGRAM_XYZ_999__"

    visible_df = streamlit_app.prepare_directory_dataframe(df, search_term=impossible_query)
    assert visible_df.empty
    assert list(visible_df.columns) == list(df.columns)

    csv_text = streamlit_app.build_directory_export_csv(df, search_term=impossible_query)
    headers, rows = _parse_csv(csv_text)

    assert headers == validation_common.CSV_COLUMNS
    assert rows == []


def test_directory_empty_filtered_dataframe_exports_header_only_csv():
    df = streamlit_app.load_dataset()
    empty_df = df.iloc[0:0].copy()

    visible_df = streamlit_app.prepare_directory_dataframe(
        empty_df, search_term="Stockton", sort_by="Opportunity_Score", sort_ascending=False
    )
    assert visible_df.empty

    csv_text = streamlit_app.build_directory_export_csv(
        empty_df, search_term="Stockton", sort_by="Opportunity_Score", sort_ascending=False
    )
    headers, rows = _parse_csv(csv_text)
    assert headers == validation_common.CSV_COLUMNS
    assert rows == []


def test_build_directory_filter_badge_states():
    # Unfiltered
    unfiltered = streamlit_app.build_directory_filter_badge(40, 40)
    assert unfiltered["count_label"] == "40 / 40 programs"
    assert unfiltered["status_label"] == "All programs shown"
    assert unfiltered["tone"] == "green"

    # Active table search + sort
    narrowed = streamlit_app.build_directory_filter_badge(
        3,
        40,
        search_term="AidKit",
        sort_by="Opportunity_Score",
        sort_ascending=False,
        sidebar_filtered=True,
    )
    assert narrowed["count_label"] == "3 / 40 programs"
    assert 'Table filter active ("AidKit")' in narrowed["status_label"]
    assert "Sidebar filters active" in narrowed["status_label"]
    assert "Sorted by Opportunity Score (desc)" in narrowed["status_label"]
    assert narrowed["tone"] == "amber"

    # Zero matches
    empty_badge = streamlit_app.build_directory_filter_badge(
        0,
        40,
        search_term="NoSuchPilot",
    )
    assert empty_badge["count_label"] == "0 / 40 programs"
    assert 'Table filter active ("NoSuchPilot")' in empty_badge["status_label"]
    assert empty_badge["tone"] == "red"


def test_directory_table_columns_and_authoritative_export_wiring():
    assert len(streamlit_app.TABLE_COLUMNS) == 11
    assert list(streamlit_app.FULL_EXPORT_COLUMNS) == validation_common.CSV_COLUMNS

    source = (REPO_ROOT / "streamlit_app.py").read_text(encoding="utf-8")
    # Reset clears directory search and sort controls
    assert 'st.session_state["directory_search_term"] = ""' in source
    assert 'st.session_state["directory_sort_col"] = DIRECTORY_SORT_DEFAULT' in source
    assert 'st.session_state["directory_sort_dir"] = "Descending"' in source
    # Competing built-in 11-column CSV download icon is hidden on directory_table
    assert ".st-key-directory_table" in source
    assert 'aria-label="Download as CSV"' in source
    # Authoritative Download Full Cited CSV serializes directory_full_df
    assert (
        "_dataframe_to_csv_string(\n                directory_full_df, FULL_EXPORT_COLUMNS"
        in source
    )
