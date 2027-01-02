import datetime
import hashlib
import importlib
import os
import sys

import pandas as pd
import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

gbi_app = importlib.import_module("app")


def _sha256(path: str) -> str:
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def test_app_loads_csv_read_only_without_modifying_file():
    csv_path = gbi_app.CSV_FILENAME
    before_mtime = os.path.getmtime(csv_path)
    before_hash = _sha256(csv_path)

    loaded = gbi_app.load_dataset(csv_path)

    after_mtime = os.path.getmtime(csv_path)
    after_hash = _sha256(csv_path)

    assert before_mtime == after_mtime
    assert before_hash == after_hash
    assert len(loaded) == 40
    assert "Opportunity_Score" in loaded.columns
    assert not hasattr(gbi_app, "full_data")


def test_load_dataset_fails_fast_on_missing_file(tmp_path):
    missing_path = str(tmp_path / "does_not_exist.csv")
    with pytest.raises(FileNotFoundError, match="not found"):
        gbi_app.load_dataset(missing_path)


def test_load_dataset_fails_fast_on_missing_required_columns(tmp_path):
    bad_csv = tmp_path / "bad.csv"
    pd.DataFrame([{"Jurisdiction": "Test City"}]).to_csv(bad_csv, index=False)
    with pytest.raises(ValueError, match="missing required column"):
        gbi_app.load_dataset(str(bad_csv))


def test_numeric_disbursement_bounds_for_special_rows():
    df = gbi_app.df.set_index("Jurisdiction")
    assert df.loc["Denver, CO (Basic Income Project)", "Monthly_Amount_Min"] == 500
    assert df.loc["Denver, CO (Basic Income Project)", "Monthly_Amount_Max"] == 1000
    assert df.loc["Flint, MI (Rx Kids)", "Disbursement_Monthly"] == "$1,500 prenatal + $500/mo"
    assert df.loc["Flint, MI (Rx Kids)", "Monthly_Amount_Min"] == 500
    assert df.loc["Flint, MI (Rx Kids)", "Monthly_Amount_Max"] == 500
    assert pd.isna(df.loc["Durham, NC", "Monthly_Amount_Min"])
    assert pd.isna(df.loc["Durham, NC", "Monthly_Amount_Max"])
    assert pd.isna(df.loc["Richmond, VA", "Monthly_Amount_Min"])
    assert pd.isna(df.loc["Richmond, VA", "Monthly_Amount_Max"])


def test_freshness_summary_detects_stale_and_current():
    sample = pd.DataFrame(
        {
            "Last_Verified_Date": ["2026-12-28", "2026-10-01", "2025-01-01"],
        }
    )
    summary = gbi_app.compute_freshness_summary(
        sample,
        today=datetime.date(2026, 12, 28),
        stale_threshold_days=180,
    )
    assert summary["latest_date"] == "2026-12-28"
    assert summary["stale_count"] == 1
    assert summary["total_count"] == 3


def test_detail_panel_renders_disbursement_and_provenance():
    denver = gbi_app.df[gbi_app.df["Jurisdiction"] == "Denver, CO (Basic Income Project)"].iloc[0]
    panel = gbi_app.build_offcanvas_content(denver, today=datetime.date(2027, 1, 1))
    rendered = str(panel)
    assert "$500 - $1,000 tiered" in rendered
    assert "Verified Provenance & Evaluation" in rendered
    assert "https://www.denverbasicincomeproject.org/research" in rendered
    assert str(denver["Last_Verified_Date"]) in rendered
