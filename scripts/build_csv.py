#!/usr/bin/env python3
"""Validate versioned GBI program data and deterministically build gbi_master_database.csv."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import io
import json
import re
import sys
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = REPO_ROOT / "data" / "gbi_programs.json"
DEFAULT_OUTPUT = REPO_ROOT / "gbi_master_database.csv"

EXPECTED_SCHEMA_VERSION = 1

ALLOWED_STATUSES = {
    "Active Pilot",
    "Completed",
    "Banned / Blocked",
    "Target Opportunity",
}

ALLOWED_FUNDING_CATEGORIES = {
    "Public / Private Mix",
    "Public ARPA",
    "Public Municipal",
    "Private Philanthropy",
    "Pending / Seeking Funds",
}

REQUIRED_FIELDS = {
    "Jurisdiction",
    "Lat",
    "Lon",
    "Status",
    "Need_Index",
    "Viability_Score",
    "Funding_Category",
    "Funding_Detail",
    "Demographic",
    "Intake_Partner",
    "Disbursement_Partner",
    "Vendor_Rationale",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Monthly_Amount_Min",
    "Monthly_Amount_Max",
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Rationale",
    "Deployment_Playbook",
    "Effectiveness_Score",
    "Eval_Summary",
    "Eval_Link",
    "Last_Verified_Date",
    "Source_URL",
}

CSV_COLUMNS = [
    "Jurisdiction",
    "Lat",
    "Lon",
    "Status",
    "Need_Index",
    "Viability_Score",
    "Funding_Category",
    "Funding_Detail",
    "Demographic",
    "Intake_Partner",
    "Disbursement_Partner",
    "Vendor_Rationale",
    "Cohort_Size",
    "Disbursement_Monthly",
    "Monthly_Amount_Min",
    "Monthly_Amount_Max",
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Rationale",
    "Deployment_Playbook",
    "Effectiveness_Score",
    "Eval_Summary",
    "Eval_Link",
    "Last_Verified_Date",
    "Source_URL",
    "Opportunity_Score",
]

DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
MATH_TERM_RE = re.compile(r"^\s*([+-])?\s*[^()=]+?\(\s*([+-]?\d+)\s*\)\s*$")


class ValidationError(Exception):
    """Raised when one or more schema or domain validation checks fail."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__("\n".join(errors))


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_non_empty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value.strip())


def _validate_url(
    url: str, *, allow_root: bool, field_name: str, label: str, errors: list[str]
) -> None:
    parsed = urlparse(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or "." not in parsed.netloc:
        errors.append(f"{label}: {field_name} must be a valid http/https URL, got {url!r}")
        return
    if not allow_root and not parsed.path.strip("/"):
        errors.append(
            f"{label}: {field_name} must not be a root-domain URL (needs a specific path), got {url!r}"
        )


def _validate_math_expression(
    expr: str,
    expected_total: int,
    field_name: str,
    label: str,
    errors: list[str],
    *,
    require_base_100: bool = False,
) -> None:
    if "=" not in expr:
        errors.append(f"{label}: {field_name} missing '=' separator: {expr!r}")
        return

    parts = expr.split("=")
    if len(parts) != 2:
        errors.append(f"{label}: {field_name} must contain exactly one '=': {expr!r}")
        return

    lhs, rhs_raw = parts[0].strip(), parts[1].strip()
    if not re.fullmatch(r"[+-]?\d+", rhs_raw):
        errors.append(f"{label}: {field_name} right-hand side must be an integer, got {rhs_raw!r}")
        return

    rhs_val = int(rhs_raw)
    if rhs_val != expected_total:
        errors.append(
            f"{label}: {field_name} right-hand side ({rhs_val}) does not match expected score ({expected_total})"
        )

    # Split LHS into signed terms at ' + ' or ' - ' boundaries outside parentheses.
    tokens: list[tuple[str | None, str]] = []
    current_op: str | None = None
    buf: list[str] = []
    depth = 0
    i = 0
    while i < len(lhs):
        ch = lhs[i]
        if ch == "(":
            depth += 1
            buf.append(ch)
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            buf.append(ch)
            i += 1
        elif depth == 0 and i + 2 < len(lhs) and lhs[i : i + 3] in {" + ", " - "}:
            tokens.append((current_op, "".join(buf).strip()))
            current_op = lhs[i + 1]
            buf = []
            i += 3
        else:
            buf.append(ch)
            i += 1
    if buf:
        tokens.append((current_op, "".join(buf).strip()))

    if not tokens:
        errors.append(f"{label}: {field_name} has no arithmetic terms: {expr!r}")
        return

    running_total = 0
    for idx, (op, term_text) in enumerate(tokens):
        match = MATH_TERM_RE.match(term_text)
        if not match:
            errors.append(
                f"{label}: {field_name} term {term_text!r} does not match '<Label> (<int>)' format"
            )
            return
        val = int(match.group(2))

        if idx == 0:
            if require_base_100:
                if not term_text.startswith("Base") or val != 100:
                    errors.append(
                        f"{label}: {field_name} must start with 'Base (100)', got {term_text!r}"
                    )
                    return
            running_total = val
        elif op == "+":
            if val < 0:
                errors.append(
                    f"{label}: {field_name} has '+' operator with negative value ({val}) in {term_text!r}"
                )
                return
            running_total += val
        elif op == "-":
            if val > 0:
                errors.append(
                    f"{label}: {field_name} has '-' operator with positive value (+{val}) in {term_text!r}"
                )
                return
            # Convention in dataset: '- Label (-N)' subtracts N (so adding signed val == subtracting abs(val)).
            running_total += val
        else:
            errors.append(
                f"{label}: {field_name} has unexpected operator {op!r} before {term_text!r}"
            )
            return

    if running_total != expected_total:
        errors.append(
            f"{label}: {field_name} evaluates to {running_total}, expected {expected_total} ({expr!r})"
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
            for str_field in (
                "Jurisdiction",
                "Funding_Detail",
                "Demographic",
                "Intake_Partner",
                "Disbursement_Partner",
                "Vendor_Rationale",
                "Disbursement_Monthly",
                "Timeline",
                "Need_Math",
                "Viability_Math",
                "Rationale",
                "Last_Verified_Date",
                "Source_URL",
            )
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
        if not _is_number(lat) or not (-90 <= lat <= 90):
            errors.append(f"{label}: Lat must be a number in [-90, 90], got {lat!r}")
        if not _is_number(lon) or not (-180 <= lon <= 180):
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
        if eff is not None and (not _is_number(eff) or not (0 <= eff <= 100)):
            errors.append(
                f"{label}: Effectiveness_Score must be null or a number in [0, 100], got {eff!r}"
            )

        # Monthly_Amount_Min & Monthly_Amount_Max
        disbursement = record["Disbursement_Monthly"]
        amt_min = record["Monthly_Amount_Min"]
        amt_max = record["Monthly_Amount_Max"]
        if isinstance(disbursement, str) and disbursement.strip().upper() == "TBD":
            if amt_min is not None or amt_max is not None:
                errors.append(
                    f"{label}: Monthly_Amount_Min and Monthly_Amount_Max must be null when Disbursement_Monthly is 'TBD'"
                )
        else:
            if not _is_number(amt_min) or amt_min <= 0:
                errors.append(
                    f"{label}: Monthly_Amount_Min must be a positive number, got {amt_min!r}"
                )
            if not _is_number(amt_max) or amt_max <= 0:
                errors.append(
                    f"{label}: Monthly_Amount_Max must be a positive number, got {amt_max!r}"
                )
            if _is_number(amt_min) and _is_number(amt_max) and amt_min > amt_max:
                errors.append(
                    f"{label}: Monthly_Amount_Min ({amt_min}) cannot exceed Monthly_Amount_Max ({amt_max})"
                )

        # Last_Verified_Date
        verified_date = record["Last_Verified_Date"]
        if isinstance(verified_date, str):
            if not DATE_RE.match(verified_date):
                errors.append(
                    f"{label}: Last_Verified_Date must match YYYY-MM-DD, got {verified_date!r}"
                )
            else:
                try:
                    dt.date.fromisoformat(verified_date)
                except ValueError:
                    errors.append(
                        f"{label}: Last_Verified_Date is not a valid calendar date: {verified_date!r}"
                    )

        # Source_URL
        source_url = record["Source_URL"]
        if isinstance(source_url, str) and source_url.strip():
            _validate_url(
                source_url, allow_root=True, field_name="Source_URL", label=label, errors=errors
            )

        # Eval_Link (nullable, non-root URL when present)
        eval_link = record["Eval_Link"]
        if eval_link is not None:
            if not _is_non_empty_str(eval_link):
                errors.append(f"{label}: Eval_Link must be null or a non-empty URL string")
            else:
                _validate_url(
                    eval_link, allow_root=False, field_name="Eval_Link", label=label, errors=errors
                )

        # Arithmetic verification
        if _is_int(need_index) and isinstance(record["Need_Math"], str):
            _validate_math_expression(
                record["Need_Math"], need_index, "Need_Math", label, errors, require_base_100=False
            )
        if _is_int(viability_score) and isinstance(record["Viability_Math"], str):
            _validate_math_expression(
                record["Viability_Math"],
                viability_score,
                "Viability_Math",
                label,
                errors,
                require_base_100=True,
            )

    if errors:
        raise ValidationError(errors)

    return programs


def compute_opportunity_score(viability_score: int, need_index: int) -> float:
    return round((viability_score * 0.6) + (need_index * 0.4), 1)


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
