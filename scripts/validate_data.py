#!/usr/bin/env python3
"""Validate gbi_master_database.csv schema, arithmetic, disbursements, URLs, and freshness."""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime
import math
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections.abc import Sequence

try:
    from scripts.validation_common import (
        ALLOWED_FUNDING_CATEGORIES,
        ALLOWED_LINK_STATUSES,
        ALLOWED_PREEMPTION_RISKS,
        ALLOWED_STATUSES,
        ALLOWED_WAIVER_EXPOSURES,
        CSV_COLUMNS,
        REQUIRED_NON_EMPTY_FIELDS,
        US_STATE_RE,
        check_disbursement_bounds,
        check_math_expression,
        check_url,
        classify_preemption_risk,
        classify_waiver_exposure,
        compute_opportunity_score,
        extract_state_from_jurisdiction,
        parse_iso_date,
        parse_viability_penalties,
    )
    from scripts.validation_common import (
        ISO_DATE_RE as ISO_DATE_RE,
    )
except ImportError:
    from validation_common import (
        ALLOWED_FUNDING_CATEGORIES,
        ALLOWED_LINK_STATUSES,
        ALLOWED_PREEMPTION_RISKS,
        ALLOWED_STATUSES,
        ALLOWED_WAIVER_EXPOSURES,
        CSV_COLUMNS,
        REQUIRED_NON_EMPTY_FIELDS,
        US_STATE_RE,
        check_disbursement_bounds,
        check_math_expression,
        check_url,
        classify_preemption_risk,
        classify_waiver_exposure,
        compute_opportunity_score,
        extract_state_from_jurisdiction,
        parse_iso_date,
        parse_viability_penalties,
    )
    from validation_common import (
        ISO_DATE_RE as ISO_DATE_RE,
    )

DEFAULT_CSV_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "gbi_master_database.csv",
)

REQUIRED_COLUMNS: tuple[str, ...] = tuple(CSV_COLUMNS)

INT_RE = re.compile(r"^[+-]?[0-9]+$")
TRANSIENT_HTTP_CODES = {408, 429, 500, 502, 503, 504}
DEFAULT_USER_AGENT = (
    "Mozilla/5.0 (compatible; GBI-Directory-Validator/1.0; +https://github.com/redaxelnos/gbi)"
)
DEFAULT_MAX_WORKERS = 8


def parse_float(
    value: str, field: str, line_no: int, jurisdiction: str
) -> tuple[float | None, str | None]:
    raw = (value or "").strip()
    if not raw:
        return None, f"Line {line_no} ({jurisdiction}): '{field}' is required and cannot be empty."
    try:
        num = float(raw)
    except ValueError:
        return None, f"Line {line_no} ({jurisdiction}): '{field}' must be numeric, got {raw!r}."
    if not math.isfinite(num):
        return (
            None,
            f"Line {line_no} ({jurisdiction}): '{field}' must be a finite number, got {raw!r}.",
        )
    return num, None


def parse_int(
    value: str, field: str, line_no: int, jurisdiction: str
) -> tuple[int | None, str | None]:
    raw = (value or "").strip()
    if not raw:
        return None, f"Line {line_no} ({jurisdiction}): '{field}' is required and cannot be empty."
    if not INT_RE.match(raw):
        return (
            None,
            f"Line {line_no} ({jurisdiction}): '{field}' must be an integer, got {raw!r}.",
        )
    return int(raw), None


def validate_math_expression(
    expr: str,
    expected_score: int | float,
    math_field: str,
    score_field: str,
    line_no: int,
    jurisdiction: str,
    *,
    require_base_100: bool | None = None,
) -> str | None:
    if (
        isinstance(expected_score, bool)
        or not math.isfinite(expected_score)
        or (isinstance(expected_score, float) and not expected_score.is_integer())
    ):
        return (
            f"Line {line_no} ({jurisdiction}): '{score_field}' must be an integer "
            f"(got {expected_score!r})."
        )

    text = (expr or "").strip()
    enforce_base_100 = (
        math_field == "Viability_Math" if require_base_100 is None else require_base_100
    )
    reasons = check_math_expression(
        text,
        int(expected_score),
        require_base_100=enforce_base_100,
    )
    if reasons:
        return f"Line {line_no} ({jurisdiction}): '{math_field}' {reasons[0]}"
    return None


def validate_url(
    url: str,
    field: str,
    line_no: int,
    jurisdiction: str,
    require_non_root_path: bool = False,
) -> str | None:
    text = (url or "").strip()
    reason = check_url(text, allow_root=not require_non_root_path)
    if reason == "invalid_url":
        return (
            f"Line {line_no} ({jurisdiction}): '{field}' must be a valid http(s) URL "
            f"(got {text!r})."
        )
    if reason == "root_url":
        return (
            f"Line {line_no} ({jurisdiction}): '{field}' must point to a specific page, "
            f"not a bare root homepage ({text!r})."
        )
    return None


def validate_iso_date(
    value: str, field: str, line_no: int, jurisdiction: str
) -> tuple[datetime.date | None, str | None]:
    text = (value or "").strip()
    parsed_date, reason = parse_iso_date(text)
    if reason == "invalid_format":
        return (
            None,
            f"Line {line_no} ({jurisdiction}): '{field}' must be ISO 8601 YYYY-MM-DD (got {text!r}).",
        )
    if reason == "invalid_calendar_date":
        return (
            None,
            f"Line {line_no} ({jurisdiction}): '{field}' is not a valid calendar date (got {text!r}).",
        )
    return parsed_date, None


def validate_csv(
    csv_path: str,
    check_freshness: bool = False,
    max_stale_days: int = 180,
    reference_date: datetime.date | None = None,
) -> tuple[list[str], list[dict[str, str]]]:
    """Validate schema, data types, arithmetic, disbursements, URLs, and optional freshness."""
    errors: list[str] = []
    if not os.path.exists(csv_path):
        return [f"CSV file not found: {csv_path}"], []

    with open(csv_path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = reader.fieldnames or []
        missing_cols = [col for col in REQUIRED_COLUMNS if col not in fieldnames]
        if missing_cols:
            return [f"Missing required columns in {csv_path}: {', '.join(missing_cols)}"], []
        rows = list(reader)

    if not rows:
        return [f"CSV file {csv_path} contains no data rows."], []

    today = reference_date or datetime.date.today()
    seen_jurisdictions = set()

    for idx, row in enumerate(rows, start=2):
        jurisdiction = (row.get("Jurisdiction") or "").strip() or f"<row {idx}>"

        if jurisdiction in seen_jurisdictions:
            errors.append(f"Line {idx} ({jurisdiction}): duplicate Jurisdiction entry.")
        seen_jurisdictions.add(jurisdiction)

        errors.extend(
            f"Line {idx} ({jurisdiction}): '{field}' cannot be empty."
            for field in REQUIRED_NON_EMPTY_FIELDS
            if not (row.get(field) or "").strip()
        )

        status = (row.get("Status") or "").strip()
        if status not in ALLOWED_STATUSES:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Status' {status!r} not in {sorted(ALLOWED_STATUSES)}."
            )

        funding_category = (row.get("Funding_Category") or "").strip()
        if funding_category not in ALLOWED_FUNDING_CATEGORIES:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Funding_Category' {funding_category!r} "
                f"not in {sorted(ALLOWED_FUNDING_CATEGORIES)}."
            )

        lat, err = parse_float(row.get("Lat", ""), "Lat", idx, jurisdiction)
        if err:
            errors.append(err)
        elif not (-90.0 <= lat <= 90.0):
            errors.append(f"Line {idx} ({jurisdiction}): 'Lat' out of range [-90, 90]: {lat}.")

        lon, err = parse_float(row.get("Lon", ""), "Lon", idx, jurisdiction)
        if err:
            errors.append(err)
        elif not (-180.0 <= lon <= 180.0):
            errors.append(f"Line {idx} ({jurisdiction}): 'Lon' out of range [-180, 180]: {lon}.")

        need_idx, err = parse_int(row.get("Need_Index", ""), "Need_Index", idx, jurisdiction)
        if err:
            errors.append(err)
        elif not (0 <= need_idx <= 100):
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Need_Index' out of range [0, 100]: {need_idx}."
            )

        viability, err = parse_int(
            row.get("Viability_Score", ""), "Viability_Score", idx, jurisdiction
        )
        if err:
            errors.append(err)
        elif not (0 <= viability <= 100):
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Viability_Score' out of range [0, 100]: {viability}."
            )

        cohort, err = parse_int(row.get("Cohort_Size", ""), "Cohort_Size", idx, jurisdiction)
        if err:
            errors.append(err)
        elif cohort < 0:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Cohort_Size' must be a non-negative integer, got {cohort}."
            )

        eff_raw = (row.get("Effectiveness_Score") or "").strip()
        if eff_raw:
            eff_val, err = parse_float(eff_raw, "Effectiveness_Score", idx, jurisdiction)
            if err:
                errors.append(err)
            elif not (0.0 <= eff_val <= 100.0):
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Effectiveness_Score' out of range [0, 100]: {eff_val}."
                )

        if need_idx is not None and (row.get("Need_Math") or "").strip():
            math_err = validate_math_expression(
                row["Need_Math"],
                need_idx,
                "Need_Math",
                "Need_Index",
                idx,
                jurisdiction,
                require_base_100=False,
            )
            if math_err:
                errors.append(math_err)

        if viability is not None and (row.get("Viability_Math") or "").strip():
            math_err = validate_math_expression(
                row["Viability_Math"],
                viability,
                "Viability_Math",
                "Viability_Score",
                idx,
                jurisdiction,
                require_base_100=True,
            )
            if math_err:
                errors.append(math_err)

        # Structured State, Preemption, and Waiver policy attributes
        state_val = (row.get("State") or "").strip()
        if state_val:
            if not US_STATE_RE.match(state_val):
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'State' must be a 2-letter uppercase US state code, "
                    f"got {state_val!r}."
                )
            else:
                expected_state = extract_state_from_jurisdiction(jurisdiction)
                if expected_state and state_val != expected_state:
                    errors.append(
                        f"Line {idx} ({jurisdiction}): 'State' ({state_val!r}) does not match "
                        f"Jurisdiction state ({expected_state!r})."
                    )

        preemption_risk = (row.get("Preemption_Risk") or "").strip()
        if preemption_risk and preemption_risk not in ALLOWED_PREEMPTION_RISKS:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Preemption_Risk' {preemption_risk!r} "
                f"not in {sorted(ALLOWED_PREEMPTION_RISKS)}."
            )

        preemption_penalty, err = parse_int(
            row.get("Preemption_Penalty", ""), "Preemption_Penalty", idx, jurisdiction
        )
        if err:
            errors.append(err)
        elif preemption_penalty > 0:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Preemption_Penalty' must be <= 0, got {preemption_penalty}."
            )

        waiver_exposure = (row.get("Waiver_Exposure") or "").strip()
        if waiver_exposure and waiver_exposure not in ALLOWED_WAIVER_EXPOSURES:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Waiver_Exposure' {waiver_exposure!r} "
                f"not in {sorted(ALLOWED_WAIVER_EXPOSURES)}."
            )

        waiver_penalty, err = parse_int(
            row.get("Waiver_Penalty", ""), "Waiver_Penalty", idx, jurisdiction
        )
        if err:
            errors.append(err)
        elif waiver_penalty > 0:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Waiver_Penalty' must be <= 0, got {waiver_penalty}."
            )

        viability_math_text = (row.get("Viability_Math") or "").strip()
        if viability_math_text and "=" in viability_math_text:
            expected_preempt, expected_waiver = parse_viability_penalties(viability_math_text)
            if preemption_penalty is not None and preemption_penalty != expected_preempt:
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Preemption_Penalty' ({preemption_penalty}) "
                    f"does not match Viability_Math ({expected_preempt})."
                )
            if waiver_penalty is not None and waiver_penalty != expected_waiver:
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Waiver_Penalty' ({waiver_penalty}) "
                    f"does not match Viability_Math ({expected_waiver})."
                )

        if preemption_penalty is not None and preemption_risk in ALLOWED_PREEMPTION_RISKS:
            expected_preempt_tier = classify_preemption_risk(preemption_penalty)
            if preemption_risk != expected_preempt_tier:
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Preemption_Risk' ({preemption_risk!r}) "
                    f"does not match Preemption_Penalty ({preemption_penalty} -> {expected_preempt_tier!r})."
                )

        if waiver_penalty is not None and waiver_exposure in ALLOWED_WAIVER_EXPOSURES:
            expected_waiver_tier = classify_waiver_exposure(waiver_penalty)
            if waiver_exposure != expected_waiver_tier:
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Waiver_Exposure' ({waiver_exposure!r}) "
                    f"does not match Waiver_Penalty ({waiver_penalty} -> {expected_waiver_tier!r})."
                )

        opp_raw = (row.get("Opportunity_Score") or "").strip()
        if opp_raw and need_idx is not None and viability is not None:
            opp_val, err = parse_float(opp_raw, "Opportunity_Score", idx, jurisdiction)
            if err:
                errors.append(err)
            else:
                expected_opp = compute_opportunity_score(viability, need_idx)
                if abs(opp_val - expected_opp) > 1e-6:
                    errors.append(
                        f"Line {idx} ({jurisdiction}): 'Opportunity_Score' ({opp_val}) does not match "
                        f"expected {expected_opp}."
                    )

        # Monthly disbursement numeric bounds
        disb_text = (row.get("Disbursement_Monthly") or "").strip()
        min_raw = (row.get("Monthly_Amount_Min") or "").strip()
        max_raw = (row.get("Monthly_Amount_Max") or "").strip()
        if disb_text.upper() == "TBD":
            if check_disbursement_bounds(disb_text, min_raw or None, max_raw or None):
                errors.append(
                    f"Line {idx} ({jurisdiction}): TBD disbursement must leave "
                    "'Monthly_Amount_Min' and 'Monthly_Amount_Max' empty."
                )
        else:
            min_val, min_err = parse_float(min_raw, "Monthly_Amount_Min", idx, jurisdiction)
            max_val, max_err = parse_float(max_raw, "Monthly_Amount_Max", idx, jurisdiction)
            if min_err:
                errors.append(min_err)
            if max_err:
                errors.append(max_err)
            if min_val is not None and max_val is not None:
                bound_reasons = check_disbursement_bounds(disb_text, min_val, max_val)
                if "invalid_min" in bound_reasons or "invalid_max" in bound_reasons:
                    errors.append(
                        f"Line {idx} ({jurisdiction}): monthly disbursement bounds must be positive "
                        f"(got min={min_val}, max={max_val})."
                    )
                elif "min_exceeds_max" in bound_reasons:
                    errors.append(
                        f"Line {idx} ({jurisdiction}): 'Monthly_Amount_Min' ({min_val}) cannot exceed "
                        f"'Monthly_Amount_Max' ({max_val})."
                    )

        # ISO 8601 Last_Verified_Date
        verified_raw = (row.get("Last_Verified_Date") or "").strip()
        if verified_raw:
            verified_date, date_err = validate_iso_date(
                verified_raw, "Last_Verified_Date", idx, jurisdiction
            )
            if date_err:
                errors.append(date_err)
            elif check_freshness and verified_date is not None:
                age_days = (today - verified_date).days
                if age_days > max_stale_days:
                    errors.append(
                        f"Line {idx} ({jurisdiction}): 'Last_Verified_Date' ({verified_date.isoformat()}) "
                        f"is stale ({age_days} days old > {max_stale_days} days threshold)."
                    )

        # Source_URL, Eval_Link, and per-link verification status metadata
        source_url = (row.get("Source_URL") or "").strip()
        if source_url:
            url_err = validate_url(
                source_url, "Source_URL", idx, jurisdiction, require_non_root_path=False
            )
            if url_err:
                errors.append(url_err)

        source_link_status = (row.get("Source_Link_Status") or "").strip()
        if source_link_status and source_link_status not in ALLOWED_LINK_STATUSES:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Source_Link_Status' {source_link_status!r} "
                f"not in {sorted(ALLOWED_LINK_STATUSES)}."
            )

        eval_link = (row.get("Eval_Link") or "").strip()
        eval_link_status = (row.get("Eval_Link_Status") or "").strip()
        if eval_link:
            url_err = validate_url(
                eval_link, "Eval_Link", idx, jurisdiction, require_non_root_path=True
            )
            if url_err:
                errors.append(url_err)
            if eval_link_status not in ALLOWED_LINK_STATUSES:
                errors.append(
                    f"Line {idx} ({jurisdiction}): 'Eval_Link_Status' {eval_link_status!r} "
                    f"not in {sorted(ALLOWED_LINK_STATUSES)}."
                )
        elif eval_link_status:
            errors.append(
                f"Line {idx} ({jurisdiction}): 'Eval_Link_Status' must be empty when 'Eval_Link' is empty "
                f"(got {eval_link_status!r})."
            )

    return errors, rows


def check_url_reachability(
    url: str,
    retries: int = 3,
    timeout: int = 10,
    backoff_base: float = 1.0,
) -> tuple[str, str]:
    """Check a single URL with retries and backoff for transient errors.

    Returns (status, detail) where status is one of: 'ok', 'warn', 'error'.
    """
    last_error = ""
    for attempt in range(retries + 1):
        for method in ("HEAD", "GET"):
            req = urllib.request.Request(
                url,
                method=method,
                headers={"User-Agent": DEFAULT_USER_AGENT},
            )
            try:
                with urllib.request.urlopen(req, timeout=timeout) as resp:
                    code = getattr(resp, "status", 200)
                    if 200 <= code < 400:
                        return "ok", f"HTTP {code}"
                    last_error = f"HTTP {code}"
                    break
            except urllib.error.HTTPError as exc:
                code = exc.code
                if method == "HEAD" and code in (400, 403, 405, 501):
                    # Some servers reject HEAD; retry immediately with GET.
                    continue
                if code == 403:
                    return "warn", "HTTP 403 (bot protection / WAF)"
                if code in TRANSIENT_HTTP_CODES:
                    last_error = f"HTTP {code}"
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    if attempt < retries:
                        delay = backoff_base * (2**attempt)
                        if retry_after and retry_after.isdigit():
                            delay = min(float(retry_after), 30.0)
                        time.sleep(delay)
                    break
                return "error", f"HTTP {code}"
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_error = str(exc)
                if method == "HEAD":
                    continue
                if attempt < retries:
                    time.sleep(backoff_base * (2**attempt))
                break
    return "error", last_error or "Unknown request failure"


def check_links(
    rows: Sequence[dict[str, str]],
    retries: int = 3,
    timeout: int = 10,
    max_workers: int = DEFAULT_MAX_WORKERS,
) -> tuple[list[str], list[str]]:
    """Verify reachability of all Source_URL and populated Eval_Link URLs."""
    if max_workers < 1:
        raise ValueError("max_workers must be at least 1.")

    unique_urls: list[str] = []
    seen_urls: dict[str, None] = {}
    for row in rows:
        for field in ("Source_URL", "Eval_Link"):
            url = (row.get(field) or "").strip()
            if url and url not in seen_urls:
                seen_urls[url] = None
                unique_urls.append(url)

    if not unique_urls:
        return [], []

    cache: dict[str, tuple[str, str]] = {}
    worker_count = min(max_workers, len(unique_urls))
    with concurrent.futures.ThreadPoolExecutor(max_workers=worker_count) as executor:
        future_to_url = {
            executor.submit(check_url_reachability, url, retries=retries, timeout=timeout): url
            for url in unique_urls
        }
        for future, url in future_to_url.items():
            cache[url] = future.result()

    errors: list[str] = []
    warnings: list[str] = []
    for idx, row in enumerate(rows, start=2):
        jurisdiction = (row.get("Jurisdiction") or "").strip() or f"<row {idx}>"
        for field in ("Source_URL", "Eval_Link"):
            url = (row.get(field) or "").strip()
            if not url:
                continue
            status, detail = cache[url]
            if status == "error":
                errors.append(
                    f"Line {idx} ({jurisdiction}): '{field}' unreachable ({detail}): {url}"
                )
            elif status == "warn":
                warnings.append(f"Line {idx} ({jurisdiction}): '{field}' warning ({detail}): {url}")
    return errors, warnings


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Validate gbi_master_database.csv schema, math, disbursements, URLs, and freshness."
    )
    parser.add_argument(
        "--csv",
        default=DEFAULT_CSV_PATH,
        help="Path to gbi_master_database.csv (default: repository CSV).",
    )
    parser.add_argument(
        "--check-links",
        action="store_true",
        help="Verify HTTP reachability of Source_URL and Eval_Link entries with retries.",
    )
    parser.add_argument(
        "--check-freshness",
        action="store_true",
        help="Fail if any Last_Verified_Date is older than --max-stale-days.",
    )
    parser.add_argument(
        "--max-stale-days",
        type=int,
        default=180,
        help="Maximum allowed age in days for Last_Verified_Date when --check-freshness is enabled.",
    )
    parser.add_argument(
        "--retries",
        type=int,
        default=3,
        help="Number of retries for transient HTTP errors during --check-links.",
    )
    parser.add_argument(
        "--timeout",
        type=int,
        default=10,
        help="Per-request HTTP timeout in seconds during --check-links.",
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help="Maximum number of concurrent worker threads during --check-links (default: 8).",
    )
    args = parser.parse_args(argv)

    if args.max_workers < 1:
        parser.error("--max-workers must be at least 1")

    errors, rows = validate_csv(
        args.csv,
        check_freshness=args.check_freshness,
        max_stale_days=args.max_stale_days,
    )

    warnings: list[str] = []
    if not errors and args.check_links:
        link_errors, warnings = check_links(
            rows,
            retries=args.retries,
            timeout=args.timeout,
            max_workers=args.max_workers,
        )
        errors.extend(link_errors)

    for warning in warnings:
        print(f"WARNING: {warning}", file=sys.stderr)

    if errors:
        print(f"Validation FAILED with {len(errors)} error(s):", file=sys.stderr)
        for error in errors:
            print(f"  - {error}", file=sys.stderr)
        return 1

    print(f"Validation PASSED: {len(rows)} rows verified in {args.csv}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
