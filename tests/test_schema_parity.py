"""Schema parity tests between validation_common.CSV_COLUMNS and Streamlit CSV exports."""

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


def test_required_fields_derived_from_csv_columns():
    assert isinstance(validation_common.REQUIRED_FIELDS, set)
    assert "Opportunity_Score" in validation_common.CSV_COLUMNS
    assert "Opportunity_Score" not in validation_common.REQUIRED_FIELDS
    assert validation_common.REQUIRED_FIELDS == (
        set(validation_common.CSV_COLUMNS) - {"Opportunity_Score"}
    )
    assert len(validation_common.CSV_COLUMNS) - len(validation_common.REQUIRED_FIELDS) == 1


def test_full_export_columns_matches_canonical_csv_columns_in_order():
    assert isinstance(streamlit_app.FULL_EXPORT_COLUMNS, tuple)
    assert list(streamlit_app.FULL_EXPORT_COLUMNS) == validation_common.CSV_COLUMNS


def test_streamlit_csv_exports_emit_canonical_csv_columns_headers():
    df = streamlit_app.load_dataset()
    first_jurisdiction = str(df["Jurisdiction"].iloc[0])

    full_csv = streamlit_app._dataframe_to_csv_string(df, streamlit_app.FULL_EXPORT_COLUMNS)
    full_header = next(csv.reader(io.StringIO(full_csv)))
    assert full_header == validation_common.CSV_COLUMNS

    comparison_csv = streamlit_app.build_cited_comparison_csv(df, [first_jurisdiction])
    comparison_header = next(csv.reader(io.StringIO(comparison_csv)))
    assert comparison_header == validation_common.CSV_COLUMNS
