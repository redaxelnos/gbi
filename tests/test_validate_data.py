import csv
import datetime
import importlib
import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

validate_data = importlib.import_module("scripts.validate_data")


def _write_csv(tmp_path, rows, fieldnames):
    path = tmp_path / "test_gbi.csv"
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return str(path)


def _load_repo_csv():
    with open(validate_data.DEFAULT_CSV_PATH, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return list(reader.fieldnames), list(reader)


def test_repo_csv_passes_validation():
    errors, rows = validate_data.validate_csv(validate_data.DEFAULT_CSV_PATH)
    assert errors == [], f"Unexpected validation errors: {errors}"
    assert len(rows) == 40
    assert validate_data.main(["--csv", validate_data.DEFAULT_CSV_PATH]) == 0


def test_cook_county_viability_math_matches_score():
    _, rows = _load_repo_csv()
    cook = next(r for r in rows if r["Jurisdiction"] == "Cook County, IL (Promise)")
    err = validate_data.validate_math_expression(
        cook["Viability_Math"],
        float(cook["Viability_Score"]),
        "Viability_Math",
        "Viability_Score",
        6,
        cook["Jurisdiction"],
    )
    assert err is None


def test_no_eval_link_points_to_root_homepage():
    _, rows = _load_repo_csv()
    for idx, row in enumerate(rows, start=2):
        link = (row.get("Eval_Link") or "").strip()
        if link:
            err = validate_data.validate_url(
                link, "Eval_Link", idx, row["Jurisdiction"], require_non_root_path=True
            )
            assert err is None, err


def test_invalid_math_fails_with_row_level_error(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[4]["Viability_Math"] = "Base (100) - Preemption (0) - Permanent Budget (+4) = 92"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 6" in e and "Cook County" in e and "Viability_Math" in e for e in errors)
    assert validate_data.main(["--csv", csv_path]) == 1


def test_invalid_iso_date_fails_with_row_level_error(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Last_Verified_Date"] = "12/28/2026"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 2" in e and "Last_Verified_Date" in e and "ISO 8601" in e for e in errors)
    assert validate_data.main(["--csv", csv_path]) == 1


def test_root_homepage_eval_link_fails_with_row_level_error(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[6]["Eval_Link"] = "https://www.cityofevanston.org/"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 8" in e and "Eval_Link" in e and "root homepage" in e for e in errors)
    assert validate_data.main(["--csv", csv_path]) == 1


def test_invalid_disbursement_bounds_fail(tmp_path):
    fieldnames, rows = _load_repo_csv()
    # Min > Max
    rows[14]["Monthly_Amount_Min"] = "1200"
    rows[14]["Monthly_Amount_Max"] = "500"
    # Populated bounds on TBD row
    durham = next(r for r in rows if r["Jurisdiction"] == "Durham, NC")
    durham["Monthly_Amount_Min"] = "500"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("cannot exceed" in e for e in errors)
    assert any("TBD disbursement" in e for e in errors)


def test_missing_required_column_fails(tmp_path):
    fieldnames, rows = _load_repo_csv()
    reduced_fields = [c for c in fieldnames if c != "Last_Verified_Date"]
    reduced_rows = [{k: v for k, v in r.items() if k != "Last_Verified_Date"} for r in rows]
    csv_path = _write_csv(tmp_path, reduced_rows, reduced_fields)

    errors, _ = validate_data.validate_csv(csv_path)
    assert len(errors) == 1
    assert "Missing required columns" in errors[0]
    assert "Last_Verified_Date" in errors[0]


def test_freshness_check_flags_stale_records(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Last_Verified_Date"] = "2025-01-01"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(
        csv_path,
        check_freshness=True,
        max_stale_days=180,
        reference_date=datetime.date(2026, 12, 28),
    )
    assert any("Line 2" in e and "is stale" in e for e in errors)
