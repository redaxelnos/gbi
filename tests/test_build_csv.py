import copy
import csv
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

from scripts import build_csv as build_csv_mod


def _load_valid_payload():
    return json.loads(build_csv_mod.DEFAULT_INPUT.read_text(encoding="utf-8"))


def test_repo_data_valid_and_csv_in_sync():
    payload = _load_valid_payload()
    programs = build_csv_mod.validate_dataset(payload)
    assert len(programs) == 40

    # Verify committed CSV matches generated output byte-for-byte
    build_csv_mod.build_csv(
        build_csv_mod.DEFAULT_INPUT, build_csv_mod.DEFAULT_OUTPUT, check=True
    )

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
    cook = next(
        p for p in payload["programs"] if p["Jurisdiction"] == "Cook County, IL (Promise)"
    )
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
