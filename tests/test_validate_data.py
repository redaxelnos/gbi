import concurrent.futures
import csv
import datetime
import importlib
import os
import sys
import threading
import time
from unittest.mock import patch

import pytest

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


def test_check_links_runs_concurrently_and_achieves_speedup():
    rows = [
        {
            "Jurisdiction": f"City {i}",
            "Source_URL": f"https://example.org/city-{i}",
            "Eval_Link": "",
        }
        for i in range(8)
    ]
    per_url_delay = 0.06
    active = 0
    peak_active = 0
    lock = threading.Lock()

    def slow_check(url, retries=3, timeout=10):
        nonlocal active, peak_active
        with lock:
            active += 1
            peak_active = max(peak_active, active)
        try:
            time.sleep(per_url_delay)
            return "ok", "HTTP 200"
        finally:
            with lock:
                active -= 1

    with patch.object(validate_data, "check_url_reachability", side_effect=slow_check):
        seq_start = time.monotonic()
        seq_errors, seq_warnings = validate_data.check_links(rows, max_workers=1)
        seq_elapsed = time.monotonic() - seq_start

        peak_active = 0
        conc_start = time.monotonic()
        conc_errors, conc_warnings = validate_data.check_links(rows, max_workers=8)
        conc_elapsed = time.monotonic() - conc_start

    assert seq_errors == [] and seq_warnings == []
    assert conc_errors == [] and conc_warnings == []
    assert peak_active > 1
    assert conc_elapsed < seq_elapsed * 0.5


def test_check_links_deduplicates_urls_across_rows_and_fields():
    shared_ok = "https://example.org/shared-ok"
    shared_err = "https://example.org/shared-err"
    shared_warn = "https://example.org/shared-warn"
    rows = [
        {
            "Jurisdiction": "Alpha",
            "Source_URL": shared_ok,
            "Eval_Link": shared_err,
        },
        {
            "Jurisdiction": "Beta",
            "Source_URL": f"  {shared_err}  ",
            "Eval_Link": shared_warn,
        },
        {
            "Jurisdiction": "Gamma",
            "Source_URL": shared_warn,
            "Eval_Link": shared_ok,
        },
    ]
    calls = []
    lock = threading.Lock()

    def fake_check(url, retries=3, timeout=10):
        with lock:
            calls.append((url, retries, timeout))
        if url == shared_err:
            return "error", "HTTP 404"
        if url == shared_warn:
            return "warn", "HTTP 403 (bot protection / WAF)"
        return "ok", "HTTP 200"

    with patch.object(validate_data, "check_url_reachability", side_effect=fake_check):
        errors, warnings = validate_data.check_links(rows, retries=2, timeout=5, max_workers=4)

    assert len(calls) == 3
    assert {c[0] for c in calls} == {shared_ok, shared_err, shared_warn}
    assert all(c[1] == 2 and c[2] == 5 for c in calls)
    assert errors == [
        f"Line 2 (Alpha): 'Eval_Link' unreachable (HTTP 404): {shared_err}",
        f"Line 3 (Beta): 'Source_URL' unreachable (HTTP 404): {shared_err}",
    ]
    assert warnings == [
        f"Line 3 (Beta): 'Eval_Link' warning (HTTP 403 (bot protection / WAF)): {shared_warn}",
        f"Line 4 (Gamma): 'Source_URL' warning (HTTP 403 (bot protection / WAF)): {shared_warn}",
    ]


def test_check_links_preserves_csv_row_and_field_order():
    rows = [
        {
            "Jurisdiction": "Row Two",
            "Source_URL": "https://example.org/1-slow-err",
            "Eval_Link": "https://example.org/2-slow-warn",
        },
        {
            "Jurisdiction": "Row Three",
            "Source_URL": "https://example.org/3-fast-err",
            "Eval_Link": "https://example.org/4-fast-warn",
        },
    ]
    delays = {
        "https://example.org/1-slow-err": (0.08, ("error", "HTTP 500")),
        "https://example.org/2-slow-warn": (0.06, ("warn", "HTTP 403 (bot protection / WAF)")),
        "https://example.org/3-fast-err": (0.01, ("error", "HTTP 404")),
        "https://example.org/4-fast-warn": (0.00, ("warn", "HTTP 403 (bot protection / WAF)")),
    }

    def staggered_check(url, retries=3, timeout=10):
        delay, result = delays[url]
        time.sleep(delay)
        return result

    with patch.object(validate_data, "check_url_reachability", side_effect=staggered_check):
        errors, warnings = validate_data.check_links(rows, max_workers=4)

    assert errors == [
        "Line 2 (Row Two): 'Source_URL' unreachable (HTTP 500): https://example.org/1-slow-err",
        "Line 3 (Row Three): 'Source_URL' unreachable (HTTP 404): https://example.org/3-fast-err",
    ]
    assert warnings == [
        (
            "Line 2 (Row Two): 'Eval_Link' warning (HTTP 403 (bot protection / WAF)): "
            "https://example.org/2-slow-warn"
        ),
        (
            "Line 3 (Row Three): 'Eval_Link' warning (HTTP 403 (bot protection / WAF)): "
            "https://example.org/4-fast-warn"
        ),
    ]


def test_check_links_skips_thread_pool_for_empty_urls():
    with patch.object(concurrent.futures, "ThreadPoolExecutor") as mock_executor:
        assert validate_data.check_links([]) == ([], [])
        assert validate_data.check_links(
            [{"Jurisdiction": "Blank", "Source_URL": "   ", "Eval_Link": ""}]
        ) == ([], [])
        mock_executor.assert_not_called()


def test_check_links_and_cli_reject_invalid_max_workers():
    with pytest.raises(ValueError, match="max_workers must be at least 1"):
        validate_data.check_links([], max_workers=0)

    with pytest.raises(SystemExit) as exc_info:
        validate_data.main(["--csv", validate_data.DEFAULT_CSV_PATH, "--max-workers", "0"])
    assert exc_info.value.code == 2


def test_main_passes_max_workers_to_check_links():
    with patch.object(validate_data, "check_links", return_value=([], [])) as mock_check_links:
        exit_code = validate_data.main(
            [
                "--csv",
                validate_data.DEFAULT_CSV_PATH,
                "--check-links",
                "--retries",
                "2",
                "--timeout",
                "7",
                "--max-workers",
                "4",
            ]
        )

    assert exit_code == 0
    mock_check_links.assert_called_once()
    _, kwargs = mock_check_links.call_args
    assert kwargs == {"retries": 2, "timeout": 7, "max_workers": 4}


def test_schema_constants_match_validation_common():
    validation_common = importlib.import_module("scripts.validation_common")
    assert len(validate_data.REQUIRED_COLUMNS) == 34
    assert list(validate_data.REQUIRED_COLUMNS) == validation_common.CSV_COLUMNS
    assert len(validate_data.REQUIRED_NON_EMPTY_FIELDS) == 17
    assert validate_data.REQUIRED_NON_EMPTY_FIELDS == validation_common.REQUIRED_NON_EMPTY_FIELDS


@pytest.mark.parametrize(
    "missing_col",
    ["Deployment_Playbook", "Effectiveness_Score", "Eval_Summary", "Opportunity_Score"],
)
def test_missing_previously_unchecked_required_columns_fail(tmp_path, missing_col):
    fieldnames, rows = _load_repo_csv()
    reduced_fields = [c for c in fieldnames if c != missing_col]
    reduced_rows = [{k: v for k, v in r.items() if k != missing_col} for r in rows]
    csv_path = _write_csv(tmp_path, reduced_rows, reduced_fields)

    errors, _ = validate_data.validate_csv(csv_path)
    assert len(errors) == 1
    assert "Missing required columns" in errors[0]
    assert missing_col in errors[0]


@pytest.mark.parametrize(
    "empty_field",
    [
        "Funding_Detail",
        "Intake_Partner",
        "Disbursement_Partner",
        "Vendor_Rationale",
        "Timeline",
        "Rationale",
    ],
)
def test_empty_required_non_empty_field_fails(tmp_path, empty_field):
    fieldnames, rows = _load_repo_csv()
    rows[0][empty_field] = "   "
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any(f"'{empty_field}'" in e and "cannot be empty" in e for e in errors)


def test_invalid_enum_values_fail(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Status"] = "Experimental Pilot"
    rows[1]["Funding_Category"] = "Federal Block Grant"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 2" in e and "'Status'" in e for e in errors)
    assert any("Line 3" in e and "'Funding_Category'" in e for e in errors)


def test_single_label_url_hosts_fail(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Source_URL"] = "https://localhost/program"
    rows[0]["Eval_Link"] = "https://intranet/evaluation"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 2" in e and "'Source_URL'" in e for e in errors)
    assert any("Line 2" in e and "'Eval_Link'" in e for e in errors)
    assert (
        validate_data.validate_url("https://localhost/program", "Source_URL", 2, "Test") is not None
    )


def test_float_scores_fail_and_integer_strings_pass(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Need_Index"] = "92.5"
    rows[1]["Viability_Score"] = "88.5"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Line 2" in e and "'Need_Index'" in e and "integer" in e for e in errors)
    assert any("Line 3" in e and "'Viability_Score'" in e and "integer" in e for e in errors)

    parsed, err = validate_data.parse_int("92", "Need_Index", 2, "Test")
    assert parsed == 92 and err is None


@pytest.mark.parametrize(
    ("bad_math", "expected_score"),
    [
        ("Base (100) + Penalty (-8) = 92", 92),
        ("Base (100) - Bonus (+8) = 108", 108),
        ("Start (90) + Bonus (+2) = 92", 92),
    ],
)
def test_malformed_math_operators_and_missing_base_100_fail(tmp_path, bad_math, expected_score):
    fieldnames, rows = _load_repo_csv()
    cook = next(r for r in rows if r["Jurisdiction"] == "Cook County, IL (Promise)")
    cook["Viability_Score"] = str(expected_score)
    cook["Viability_Math"] = bad_math
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("Cook County" in e and "'Viability_Math'" in e for e in errors)
    assert (
        validate_data.validate_math_expression(
            bad_math,
            expected_score,
            "Viability_Math",
            "Viability_Score",
            6,
            cook["Jurisdiction"],
        )
        is not None
    )


def test_invalid_link_status_values_fail(tmp_path):
    fieldnames, rows = _load_repo_csv()
    rows[0]["Source_Link_Status"] = "broken"
    # Row with populated Eval_Link gets invalid Eval_Link_Status
    eval_row = next(r for r in rows if (r.get("Eval_Link") or "").strip())
    eval_row["Eval_Link_Status"] = "dead"
    # Row with empty Eval_Link gets non-empty Eval_Link_Status
    no_eval_row = next(r for r in rows if not (r.get("Eval_Link") or "").strip())
    no_eval_row["Eval_Link_Status"] = "verified"
    csv_path = _write_csv(tmp_path, rows, fieldnames)

    errors, _ = validate_data.validate_csv(csv_path)
    assert any("'Source_Link_Status'" in e for e in errors)
    assert any("'Eval_Link_Status'" in e and "not in" in e for e in errors)
    assert any("'Eval_Link_Status' must be empty" in e for e in errors)


def test_validate_data_workflow_gates_data_prs_and_keeps_schedule():
    wf_path = os.path.join(REPO_ROOT, ".github", "workflows", "validate-data.yml")
    with open(wf_path, encoding="utf-8") as fh:
        wf_text = fh.read()
    assert "github.event_name == 'pull_request'" in wf_text
    assert "github.event_name == 'schedule'" in wf_text
    assert "data/gbi_programs" in wf_text
    assert "gbi_master_database" in wf_text
    assert "data/economic_context" in wf_text
    assert "scripts/validate_data.py --check-links --check-freshness" in wf_text
