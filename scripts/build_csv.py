#!/usr/bin/env python3
"""Validate versioned GBI program data and deterministically build gbi_master_database.csv."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from pathlib import Path
from typing import Any

try:
    from scripts.validation_common import (
        ALLOWED_FUNDING_CATEGORIES,
        ALLOWED_LINK_STATUSES,
        ALLOWED_PREEMPTION_RISKS,
        ALLOWED_STATUSES,
        ALLOWED_WAIVER_EXPOSURES,
        CSV_COLUMNS,
        ISO_DATE_RE,
        REQUIRED_FIELDS,
        REQUIRED_NON_EMPTY_FIELDS,
        US_STATE_RE,
        check_disbursement_bounds,
        check_math_expression,
        check_url,
        classify_preemption_risk,
        classify_waiver_exposure,
        compute_opportunity_score,
        extract_state_from_jurisdiction,
        is_finite_number,
        parse_iso_date,
        parse_viability_penalties,
    )
except ImportError:
    from validation_common import (
        ALLOWED_FUNDING_CATEGORIES,
        ALLOWED_LINK_STATUSES,
        ALLOWED_PREEMPTION_RISKS,
        ALLOWED_STATUSES,
        ALLOWED_WAIVER_EXPOSURES,
        CSV_COLUMNS,
        ISO_DATE_RE,
        REQUIRED_FIELDS,
        REQUIRED_NON_EMPTY_FIELDS,
        US_STATE_RE,
        check_disbursement_bounds,
        check_math_expression,
        check_url,
        classify_preemption_risk,
        classify_waiver_exposure,
        compute_opportunity_score,
        extract_state_from_jurisdiction,
        is_finite_number,
        parse_iso_date,
        parse_viability_penalties,
    )

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "gbi_programs.json"
DEFAULT_OUTPUT = REPO_ROOT / "gbi_master_database.csv"

EXPECTED_SCHEMA_VERSION = 1
DATE_RE = ISO_DATE_RE


class ValidationError(Exception):
    """Raised when one or more schema or domain validation checks fail."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _append_url_errors(
    url: str, *, allow_root: bool, field_name: str, label: str, errors: list[str]
) -> None:
    reason = check_url(url, allow_root=allow_root)
    if reason == "invalid_url":
        errors.append(f"{label}: {field_name} must be a valid http/https URL, got {url!r}")
    elif reason == "root_url":
        errors.append(
            f"{label}: {field_name} must not be a root-domain URL (needs a specific path), got {url!r}"
        )


def validate_dataset(payload: Any) -> list[dict[str, Any]]:
    """Strictly validate the loaded JSON payload and return the list of program records."""
    errors: list[str] = []

    if not isinstance(payload, dict):
        raise ValidationError(
            ["Root JSON value must be an object with 'schema_version' and 'programs'."]
        )

    allowed_root_keys = {"schema_version", "programs"}
    extra_root = set(payload.keys()) - allowed_root_keys
    if extra_root:
        errors.append(f"Unexpected root keys: {sorted(extra_root)}")

    schema_version = payload.get("schema_version")
    if not _is_int(schema_version) or schema_version != EXPECTED_SCHEMA_VERSION:
        errors.append(
            f"'schema_version' must be integer {EXPECTED_SCHEMA_VERSION}, got {schema_version!r}"
        )

    programs = payload.get("programs")
    if not isinstance(programs, list) or not programs:
        errors.append("'programs' must be a non-empty list of program objects.")
        raise ValidationError(errors)

    seen_jurisdictions: set[str] = set()

    for idx, record in enumerate(programs):
        if not isinstance(record, dict):
            errors.append(f"Record[{idx}]: must be a JSON object")
            continue

        label = f"Record[{idx}] ({record.get('Jurisdiction', '<unknown>')})"

        record_keys = set(record.keys())
        missing = sorted(REQUIRED_FIELDS - record_keys)
        extra = sorted(record_keys - REQUIRED_FIELDS)
        if missing:
            errors.append(f"{label}: missing required fields: {missing}")
        if extra:
            errors.append(f"{label}: unexpected fields: {extra}")
        if missing:
            continue

        # Non-empty string fields
        errors.extend(
            f"{label}: {str_field} must be a non-empty string"
            for str_field in REQUIRED_NON_EMPTY_FIELDS
            if not _is_non_empty_str(record[str_field])
        )

        jurisdiction = record["Jurisdiction"]
        if isinstance(jurisdiction, str):
            if jurisdiction in seen_jurisdictions:
                errors.append(f"{label}: duplicate Jurisdiction {jurisdiction!r}")
            seen_jurisdictions.add(jurisdiction)

        # Enums
        if record["Status"] not in ALLOWED_STATUSES:
            errors.append(f"{label}: Status {record['Status']!r} not in {sorted(ALLOWED_STATUSES)}")
        if record["Funding_Category"] not in ALLOWED_FUNDING_CATEGORIES:
            errors.append(
                f"{label}: Funding_Category {record['Funding_Category']!r} not in {sorted(ALLOWED_FUNDING_CATEGORIES)}"
            )

        # Coordinates
        lat = record["Lat"]
        lon = record["Lon"]
        if not is_finite_number(lat) or not (-90 <= lat <= 90):
            errors.append(f"{label}: Lat must be a number in [-90, 90], got {lat!r}")
        if not is_finite_number(lon) or not (-180 <= lon <= 180):
            errors.append(f"{label}: Lon must be a number in [-180, 180], got {lon!r}")

        # Integer scores & cohort size
        need_index = record["Need_Index"]
        if not _is_int(need_index) or not (0 <= need_index <= 100):
            errors.append(f"{label}: Need_Index must be an integer in [0, 100], got {need_index!r}")

        viability_score = record["Viability_Score"]
        if not _is_int(viability_score) or not (0 <= viability_score <= 100):
            errors.append(
                f"{label}: Viability_Score must be an integer in [0, 100], got {viability_score!r}"
            )

        cohort_size = record["Cohort_Size"]
        if not _is_int(cohort_size) or cohort_size < 0:
            errors.append(
                f"{label}: Cohort_Size must be a non-negative integer, got {cohort_size!r}"
            )

        # Nullable string fields
        for nullable_str in ("Deployment_Playbook", "Eval_Summary"):
            val = record[nullable_str]
            if val is not None and not _is_non_empty_str(val):
                errors.append(f"{label}: {nullable_str} must be null or a non-empty string")

        # Nullable numeric Effectiveness_Score
        eff = record["Effectiveness_Score"]
        if eff is not None and (not is_finite_number(eff) or not (0 <= eff <= 100)):
            errors.append(
                f"{label}: Effectiveness_Score must be null or a number in [0, 100], got {eff!r}"
            )

        # Monthly_Amount_Min & Monthly_Amount_Max
        disbursement = record["Disbursement_Monthly"]
        amt_min = record["Monthly_Amount_Min"]
        amt_max = record["Monthly_Amount_Max"]
        for reason in check_disbursement_bounds(disbursement, amt_min, amt_max):
            if reason == "tbd_bounds_present":
                errors.append(
                    f"{label}: Monthly_Amount_Min and Monthly_Amount_Max must be null when Disbursement_Monthly is 'TBD'"
                )
            elif reason == "invalid_min":
                errors.append(
                    f"{label}: Monthly_Amount_Min must be a positive number, got {amt_min!r}"
                )
            elif reason == "invalid_max":
                errors.append(
                    f"{label}: Monthly_Amount_Max must be a positive number, got {amt_max!r}"
                )
            elif reason == "min_exceeds_max":
                errors.append(
                    f"{label}: Monthly_Amount_Min ({amt_min}) cannot exceed Monthly_Amount_Max ({amt_max})"
                )

        # Last_Verified_Date
        verified_date = record["Last_Verified_Date"]
        if isinstance(verified_date, str):
            _, date_reason = parse_iso_date(verified_date)
            if date_reason == "invalid_format":
                errors.append(
                    f"{label}: Last_Verified_Date must match YYYY-MM-DD, got {verified_date!r}"
                )
            elif date_reason == "invalid_calendar_date":
                errors.append(
                    f"{label}: Last_Verified_Date is not a valid calendar date: {verified_date!r}"
                )

        # Source_URL and Source_Link_Status
        source_url = record["Source_URL"]
        if isinstance(source_url, str) and source_url.strip():
            _append_url_errors(
                source_url, allow_root=True, field_name="Source_URL", label=label, errors=errors
            )

        source_link_status = record["Source_Link_Status"]
        if source_link_status not in ALLOWED_LINK_STATUSES:
            errors.append(
                f"{label}: Source_Link_Status {source_link_status!r} not in {sorted(ALLOWED_LINK_STATUSES)}"
            )

        # Eval_Link (nullable, non-root URL when present) and Eval_Link_Status
        eval_link = record["Eval_Link"]
        eval_link_status = record["Eval_Link_Status"]
        if eval_link is not None:
            if not _is_non_empty_str(eval_link):
                errors.append(f"{label}: Eval_Link must be null or a non-empty URL string")
            else:
                _append_url_errors(
                    eval_link, allow_root=False, field_name="Eval_Link", label=label, errors=errors
                )
            if eval_link_status not in ALLOWED_LINK_STATUSES:
                errors.append(
                    f"{label}: Eval_Link_Status {eval_link_status!r} not in {sorted(ALLOWED_LINK_STATUSES)}"
                )
        elif eval_link_status is not None:
            errors.append(
                f"{label}: Eval_Link_Status must be null when Eval_Link is null, got {eval_link_status!r}"
            )

        # Arithmetic verification
        if _is_int(need_index) and isinstance(record["Need_Math"], str):
            errors.extend(
                f"{label}: Need_Math {reason}"
                for reason in check_math_expression(
                    record["Need_Math"], need_index, require_base_100=False
                )
            )
        if _is_int(viability_score) and isinstance(record["Viability_Math"], str):
            errors.extend(
                f"{label}: Viability_Math {reason}"
                for reason in check_math_expression(
                    record["Viability_Math"], viability_score, require_base_100=True
                )
            )

        # Structured State, Preemption, and Waiver policy attributes
        state_val = record["State"]
        if isinstance(state_val, str):
            if not US_STATE_RE.match(state_val):
                errors.append(
                    f"{label}: State must be a 2-letter uppercase US state code, got {state_val!r}"
                )
            elif isinstance(jurisdiction, str):
                expected_state = extract_state_from_jurisdiction(jurisdiction)
                if expected_state and state_val != expected_state:
                    errors.append(
                        f"{label}: State {state_val!r} does not match Jurisdiction state {expected_state!r}"
                    )

        preemption_risk = record["Preemption_Risk"]
        if preemption_risk not in ALLOWED_PREEMPTION_RISKS:
            errors.append(
                f"{label}: Preemption_Risk {preemption_risk!r} not in {sorted(ALLOWED_PREEMPTION_RISKS)}"
            )

        preemption_penalty = record["Preemption_Penalty"]
        if not _is_int(preemption_penalty) or preemption_penalty > 0:
            errors.append(
                f"{label}: Preemption_Penalty must be a non-positive integer, got {preemption_penalty!r}"
            )

        waiver_exposure = record["Waiver_Exposure"]
        if waiver_exposure not in ALLOWED_WAIVER_EXPOSURES:
            errors.append(
                f"{label}: Waiver_Exposure {waiver_exposure!r} not in {sorted(ALLOWED_WAIVER_EXPOSURES)}"
            )

        waiver_penalty = record["Waiver_Penalty"]
        if not _is_int(waiver_penalty) or waiver_penalty > 0:
            errors.append(
                f"{label}: Waiver_Penalty must be a non-positive integer, got {waiver_penalty!r}"
            )

        if isinstance(record["Viability_Math"], str) and "=" in record["Viability_Math"]:
            expected_preempt, expected_waiver = parse_viability_penalties(record["Viability_Math"])
            if _is_int(preemption_penalty) and preemption_penalty != expected_preempt:
                errors.append(
                    f"{label}: Preemption_Penalty ({preemption_penalty}) does not match "
                    f"Viability_Math ({expected_preempt})"
                )
            if _is_int(waiver_penalty) and waiver_penalty != expected_waiver:
                errors.append(
                    f"{label}: Waiver_Penalty ({waiver_penalty}) does not match "
                    f"Viability_Math ({expected_waiver})"
                )
        if _is_int(preemption_penalty) and preemption_risk in ALLOWED_PREEMPTION_RISKS:
            expected_preempt_tier = classify_preemption_risk(preemption_penalty)
            if preemption_risk != expected_preempt_tier:
                errors.append(
                    f"{label}: Preemption_Risk ({preemption_risk!r}) does not match "
                    f"Preemption_Penalty ({preemption_penalty} -> {expected_preempt_tier!r})"
                )
        if _is_int(waiver_penalty) and waiver_exposure in ALLOWED_WAIVER_EXPOSURES:
            expected_waiver_tier = classify_waiver_exposure(waiver_penalty)
            if waiver_exposure != expected_waiver_tier:
                errors.append(
                    f"{label}: Waiver_Exposure ({waiver_exposure!r}) does not match "
                    f"Waiver_Penalty ({waiver_penalty} -> {expected_waiver_tier!r})"
                )

    if errors:
        raise ValidationError(errors)

    return programs


def render_csv(programs: list[dict[str, Any]]) -> str:
    """Deterministically render validated program records to CSV text."""
    buffer = io.StringIO()
    writer = csv.DictWriter(
        buffer,
        fieldnames=CSV_COLUMNS,
        lineterminator="\n",
        extrasaction="raise",
    )
    writer.writeheader()

    for record in programs:
        row: dict[str, Any] = {}
        for col in CSV_COLUMNS:
            if col == "Opportunity_Score":
                row[col] = compute_opportunity_score(
                    record["Viability_Score"], record["Need_Index"]
                )
            else:
                value = record[col]
                row[col] = "" if value is None else value
        writer.writerow(row)

    return buffer.getvalue()


def build_csv(input_path: Path, output_path: Path, *, check: bool = False) -> None:
    try:
        raw_text = input_path.read_text(encoding="utf-8")
    except OSError as exc:
        raise ValidationError([f"Failed to read input file {input_path}: {exc}"]) from exc

    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValidationError([f"Invalid JSON in {input_path}: {exc}"]) from exc

    programs = validate_dataset(payload)
    csv_text = render_csv(programs)

    if check:
        if not output_path.exists():
            raise ValidationError(
                [
                    f"Output CSV {output_path} does not exist. Run scripts/build_csv.py to generate it."
                ]
            )
        existing_text = output_path.read_text(encoding="utf-8")
        if existing_text != csv_text:
            raise ValidationError(
                [
                    f"Committed CSV {output_path} is out of date with {input_path}. "
                    "Run 'python3 scripts/build_csv.py' and commit the regenerated CSV."
                ]
            )
        return

    output_path.write_text(csv_text, encoding="utf-8", newline="")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate GBI structured program data and generate gbi_master_database.csv."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to structured JSON data file (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to output CSV file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate input and verify output CSV matches generated content without modifying files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        build_csv(args.input, args.output, check=args.check)
    except ValidationError as exc:
        print("Validation failed:", file=sys.stderr)
        for err in exc.errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    if args.check:
        print(f"OK: {args.input} is valid and {args.output} is up to date.")
    else:
        print(f"OK: Generated {args.output} from {args.input}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
