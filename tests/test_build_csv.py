import csv
import importlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

build_csv_mod = importlib.import_module("scripts.build_csv")


def _load_valid_payload():
    return json.loads(build_csv_mod.DEFAULT_INPUT.read_text(encoding="utf-8"))


def test_repo_data_valid_and_csv_in_sync():
    payload = _load_valid_payload()
    programs = build_csv_mod.validate_dataset(payload)
    assert len(programs) == 40

    # Verify committed CSV matches generated output byte-for-byte
    build_csv_mod.build_csv(build_csv_mod.DEFAULT_INPUT, build_csv_mod.DEFAULT_OUTPUT, check=True)

    with build_csv_mod.DEFAULT_OUTPUT.open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))

    assert len(rows) == 40
    required_csv_cols = {
        "Last_Verified_Date",
        "Source_URL",
        "Monthly_Amount_Min",
        "Monthly_Amount_Max",
        "Disbursement_Monthly",
        "Opportunity_Score",
    }
    assert required_csv_cols.issubset(rows[0].keys())

    cook = next(r for r in rows if r["Jurisdiction"] == "Cook County, IL (Promise)")
    assert cook["Viability_Score"] == "92"
    assert cook["Opportunity_Score"] == "88.0"
    assert "Waiver Gaps (-12) + Permanent Budget (+4) = 92" in cook["Viability_Math"]

    durham = next(r for r in rows if r["Jurisdiction"] == "Durham, NC")
    assert durham["Disbursement_Monthly"] == "TBD"
    assert durham["Monthly_Amount_Min"] == ""
    assert durham["Monthly_Amount_Max"] == ""


def test_build_csv_is_deterministic(tmp_path):
    out_a = tmp_path / "a.csv"
    out_b = tmp_path / "b.csv"

    build_csv_mod.build_csv(build_csv_mod.DEFAULT_INPUT, out_a, check=False)
    build_csv_mod.build_csv(build_csv_mod.DEFAULT_INPUT, out_b, check=False)

    assert out_a.read_bytes() == out_b.read_bytes()


def test_rejects_original_cook_county_invalid_viability_math():
    payload = _load_valid_payload()
    cook = next(p for p in payload["programs"] if p["Jurisdiction"] == "Cook County, IL (Promise)")
    cook["Viability_Math"] = "Base (100) - Preemption (0) - Permanent Budget (+4) = 92"

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    assert any("Viability_Math" in err for err in exc_info.value.errors)


def test_rejects_invalid_need_math():
    payload = _load_valid_payload()
    payload["programs"][0]["Need_Math"] = "Poverty (10) + Housing (10) + Cliff (10) = 99"

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    assert any("Need_Math" in err for err in exc_info.value.errors)


@pytest.mark.parametrize(
    "missing_field",
    ["Last_Verified_Date", "Source_URL", "Monthly_Amount_Min", "Monthly_Amount_Max"],
)
def test_rejects_missing_required_field(missing_field):
    payload = _load_valid_payload()
    del payload["programs"][0][missing_field]

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    assert any(missing_field in err for err in exc_info.value.errors)


@pytest.mark.parametrize(
    "bad_eval_link",
    [
        "https://www.cityofevanston.org/",
        "https://nola.gov/",
        "https://www.midlandsfathers.com",
    ],
)
def test_rejects_root_domain_eval_link(bad_eval_link):
    payload = _load_valid_payload()
    payload["programs"][0]["Eval_Link"] = bad_eval_link

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    assert any("Eval_Link" in err and "root-domain" in err for err in exc_info.value.errors)


def test_monthly_amount_bounds_validation():
    # Non-TBD with min > max must fail
    payload = _load_valid_payload()
    non_tbd = next(p for p in payload["programs"] if p["Disbursement_Monthly"] != "TBD")
    non_tbd["Monthly_Amount_Min"] = 1000
    non_tbd["Monthly_Amount_Max"] = 500
    with pytest.raises(build_csv_mod.ValidationError):
        build_csv_mod.validate_dataset(payload)

    # TBD with non-null bounds must fail
    payload_tbd = _load_valid_payload()
    tbd_rec = next(p for p in payload_tbd["programs"] if p["Disbursement_Monthly"] == "TBD")
    tbd_rec["Monthly_Amount_Min"] = 500
    with pytest.raises(build_csv_mod.ValidationError):
        build_csv_mod.validate_dataset(payload_tbd)


def test_check_mode_fails_on_csv_drift(tmp_path):
    drifted_csv = tmp_path / "drifted.csv"
    drifted_csv.write_text("Jurisdiction\nStale Row\n", encoding="utf-8")

    exit_code = build_csv_mod.main(
        [
            "--input",
            str(build_csv_mod.DEFAULT_INPUT),
            "--output",
            str(drifted_csv),
            "--check",
        ]
    )
    assert exit_code == 1


def test_app_reads_csv_read_only_without_startup_writes(tmp_path):
    app_source = (REPO_ROOT / "app.py").read_text(encoding="utf-8")
    assert "to_csv(" not in app_source
    assert "full_data" not in app_source

    csv_path = REPO_ROOT / "gbi_master_database.csv"
    orig_mode = csv_path.stat().st_mode
    orig_mtime_ns = csv_path.stat().st_mtime_ns

    # Set CSV read-only and import app.py from an isolated working directory
    os.chmod(csv_path, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
    try:
        result = subprocess.run(
            [
                sys.executable,
                "-c",
                f"import sys; sys.path.insert(0, {str(REPO_ROOT)!r}); import app; assert len(app.df) == 40",
            ],
            cwd=str(tmp_path),
            capture_output=True,
            text=True,
            check=False,
        )
        assert result.returncode == 0, f"Importing app.py failed:\n{result.stderr}"
        assert not (tmp_path / "gbi_master_database.csv").exists()
        assert csv_path.stat().st_mtime_ns == orig_mtime_ns
    finally:
        os.chmod(csv_path, orig_mode)


def test_reexports_shared_validation_constants_and_helpers():
    validation_common = importlib.import_module("scripts.validation_common")
    assert build_csv_mod.ALLOWED_STATUSES is validation_common.ALLOWED_STATUSES
    assert build_csv_mod.ALLOWED_FUNDING_CATEGORIES is validation_common.ALLOWED_FUNDING_CATEGORIES
    assert build_csv_mod.REQUIRED_FIELDS is validation_common.REQUIRED_FIELDS
    assert build_csv_mod.CSV_COLUMNS is validation_common.CSV_COLUMNS
    assert build_csv_mod.DATE_RE is validation_common.ISO_DATE_RE
    assert build_csv_mod.compute_opportunity_score is validation_common.compute_opportunity_score


def test_rejects_invalid_enums_single_label_urls_float_scores_and_bad_math():
    payload = _load_valid_payload()
    rec = payload["programs"][0]
    rec["Status"] = "Unknown Status"
    rec["Funding_Category"] = "Unknown Funding"
    rec["Source_URL"] = "https://localhost/program"
    rec["Eval_Link"] = "https://intranet/report"
    rec["Need_Index"] = 92.5
    rec["Viability_Score"] = 88.5

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    errs = exc_info.value.errors
    assert any("Status" in e for e in errs)
    assert any("Funding_Category" in e for e in errs)
    assert any("Source_URL" in e for e in errs)
    assert any("Eval_Link" in e for e in errs)
    assert any("Need_Index" in e for e in errs)
    assert any("Viability_Score" in e for e in errs)


@pytest.mark.parametrize(
    "bad_viability_math",
    [
        "Base (100) + Penalty (-8) = 92",
        "Start (90) + Bonus (+2) = 92",
    ],
)
def test_rejects_malformed_operator_and_missing_base_100(bad_viability_math):
    payload = _load_valid_payload()
    cook = next(p for p in payload["programs"] if p["Jurisdiction"] == "Cook County, IL (Promise)")
    cook["Viability_Math"] = bad_viability_math

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    assert any("Viability_Math" in e for e in exc_info.value.errors)


def test_rejects_invalid_link_status_metadata():
    payload = _load_valid_payload()
    with_eval = next(p for p in payload["programs"] if p["Eval_Link"] is not None)
    without_eval = next(p for p in payload["programs"] if p["Eval_Link"] is None)

    with_eval["Source_Link_Status"] = "invalid_status"
    with_eval["Eval_Link_Status"] = None
    without_eval["Eval_Link_Status"] = "verified"

    with pytest.raises(build_csv_mod.ValidationError) as exc_info:
        build_csv_mod.validate_dataset(payload)
    errs = exc_info.value.errors
    assert any("Source_Link_Status" in e for e in errs)
    assert any("Eval_Link_Status" in e and "not in" in e for e in errs)
    assert any("Eval_Link_Status must be null" in e for e in errs)
