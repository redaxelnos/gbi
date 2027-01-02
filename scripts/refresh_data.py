#!/usr/bin/env python3
"""Validate data/gbi_programs.json and gbi_master_database.csv and manage data_manifest.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from scripts.build_csv import (
        CSV_COLUMNS,
        DEFAULT_INPUT,
        DEFAULT_OUTPUT,
        ValidationError,
        build_csv,
    )
    from scripts.validation_common import check_url, is_finite_number, parse_iso_date
except ImportError:
    from build_csv import (
        CSV_COLUMNS,
        DEFAULT_INPUT,
        DEFAULT_OUTPUT,
        ValidationError,
        build_csv,
    )
    from validation_common import check_url, is_finite_number, parse_iso_date

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_ECONOMIC_CONTEXT = REPO_ROOT / "data" / "economic_context.json"
DEFAULT_MANIFEST = REPO_ROOT / "data_manifest.json"
REQUIRED_COLUMNS = list(CSV_COLUMNS)
EXPECTED_DATASETS_VALIDATED = 2


def build_dataset_metadata(
    input_path: Path = DEFAULT_INPUT,
    csv_path: Path = DEFAULT_OUTPUT,
) -> dict[str, Any]:
    """Validate JSON source and CSV read-only, returning deterministic dataset metadata."""
    if not input_path.exists():
        raise FileNotFoundError(f"Required source dataset missing: {input_path}")
    if not csv_path.exists():
        raise FileNotFoundError(f"Required CSV dataset missing: {csv_path}")

    # Validate data/gbi_programs.json and verify gbi_master_database.csv matches without mutating it.
    build_csv(input_path, csv_path, check=True)

    with csv_path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        fieldnames = list(reader.fieldnames or [])
        rows = list(reader)

    if not rows:
        raise ValueError(f"Dataset {csv_path.name} is empty (0 rows)")

    missing = [col for col in CSV_COLUMNS if col not in fieldnames]
    if missing:
        raise ValueError(f"Dataset {csv_path.name} missing required columns: {missing}")

    if fieldnames != CSV_COLUMNS:
        raise ValueError(
            f"Dataset {csv_path.name} columns {fieldnames} do not match canonical CSV_COLUMNS"
        )

    counts = Counter(str(row["Status"]) for row in rows)
    status_counts = dict(counts.most_common())

    return {
        "source": "gbi_master_database",
        "file": csv_path.name,
        "record_count": len(rows),
        "columns": fieldnames,
        "status_breakdown": status_counts,
        "file_size_bytes": csv_path.stat().st_size,
        "status": "ok",
    }


def build_economic_context_metadata(
    economic_context_path: Path = DEFAULT_ECONOMIC_CONTEXT,
) -> dict[str, Any]:
    """Validate data/economic_context.json read-only and return deterministic manifest metadata."""
    if not economic_context_path.exists():
        raise FileNotFoundError(
            f"Required economic context dataset missing: {economic_context_path}"
        )

    try:
        payload = json.loads(economic_context_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid JSON in {economic_context_path}: {exc}") from exc

    if not isinstance(payload, dict):
        raise ValueError(f"Economic context {economic_context_path} root must be a JSON object.")

    metadata = payload.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError(f"Economic context {economic_context_path} missing 'metadata' object.")

    required_meta_keys = (
        "source",
        "frequency",
        "coverage",
        "unemployment_source_url",
        "cpi_source_url",
    )
    for key in required_meta_keys:
        val = metadata.get(key)
        if not isinstance(val, str) or not val.strip():
            raise ValueError(f"Economic context metadata.{key!r} must be a non-empty string.")

    source_urls: list[str] = []
    for url_key in ("unemployment_source_url", "cpi_source_url"):
        url = metadata[url_key].strip()
        if check_url(url, allow_root=False) is not None:
            raise ValueError(
                f"Economic context metadata.{url_key!r} must be a valid non-root http(s) URL, got {url!r}"
            )
        source_urls.append(url)

    series = payload.get("series")
    if not isinstance(series, list) or not series:
        raise ValueError(
            f"Economic context {economic_context_path} 'series' must be a non-empty list."
        )

    for idx, entry in enumerate(series):
        if not isinstance(entry, dict):
            raise ValueError(f"Economic context series[{idx}] must be an object.")
        quarter = entry.get("quarter")
        if not isinstance(quarter, str) or not quarter.strip():
            raise ValueError(f"Economic context series[{idx}].quarter must be a non-empty string.")
        date_raw = entry.get("date")
        if not isinstance(date_raw, str) or parse_iso_date(date_raw)[1] is not None:
            raise ValueError(
                f"Economic context series[{idx}].date must be a valid YYYY-MM-DD date, got {date_raw!r}"
            )
        for num_key in ("unemployment_rate", "cpi_yoy_inflation"):
            if not is_finite_number(entry.get(num_key)):
                raise ValueError(
                    f"Economic context series[{idx}].{num_key} must be a finite number, got {entry.get(num_key)!r}"
                )

    rel_file = (
        economic_context_path.relative_to(REPO_ROOT).as_posix()
        if economic_context_path.is_relative_to(REPO_ROOT)
        else economic_context_path.name
    )

    return {
        "source": "economic_context",
        "file": rel_file,
        "record_count": len(series),
        "coverage": metadata["coverage"].strip(),
        "frequency": metadata["frequency"].strip(),
        "source_urls": source_urls,
        "file_size_bytes": economic_context_path.stat().st_size,
        "status": "ok",
    }


def build_manifest(
    dataset_meta: dict[str, Any],
    economic_meta: dict[str, Any] | None = None,
    *,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble the full data_manifest.json payload."""
    now_iso = timestamp or datetime.now(UTC).isoformat()
    datasets: list[dict[str, Any]] = [
        {
            "source": dataset_meta["source"],
            "file": dataset_meta["file"],
            "record_count": dataset_meta["record_count"],
            "columns": dataset_meta["columns"],
            "status_breakdown": dataset_meta["status_breakdown"],
            "file_size_bytes": dataset_meta["file_size_bytes"],
            "refreshed_at": now_iso,
            "status": dataset_meta["status"],
        }
    ]
    if economic_meta is not None:
        datasets.append(
            {
                "source": economic_meta["source"],
                "file": economic_meta["file"],
                "record_count": economic_meta["record_count"],
                "coverage": economic_meta["coverage"],
                "frequency": economic_meta["frequency"],
                "source_urls": economic_meta["source_urls"],
                "file_size_bytes": economic_meta["file_size_bytes"],
                "refreshed_at": now_iso,
                "status": economic_meta["status"],
            }
        )
    return {
        "repository": "redaxelnos/gbi",
        "generated_at": now_iso,
        "datasets_validated": len(datasets),
        "datasets": datasets,
    }


def check_manifest_parity(
    manifest_path: Path,
    expected_meta: dict[str, Any],
    expected_economic_meta: dict[str, Any] | None = None,
) -> list[str]:
    """Compare an existing data_manifest.json against live dataset metadata without mutating files."""
    if not manifest_path.exists():
        return [
            f"Manifest file {manifest_path} does not exist. "
            "Run 'python3 scripts/refresh_data.py' to generate it."
        ]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return [f"Failed to read or parse {manifest_path}: {exc}"]

    errors: list[str] = []
    if not isinstance(manifest, dict):
        return [f"Manifest {manifest_path} root must be a JSON object."]

    expected_count = 2 if expected_economic_meta is not None else 1

    if manifest.get("repository") != "redaxelnos/gbi":
        errors.append(
            f"Manifest 'repository' mismatch: expected 'redaxelnos/gbi', got {manifest.get('repository')!r}"
        )
    if manifest.get("datasets_validated") != expected_count:
        errors.append(
            f"Manifest 'datasets_validated' mismatch: expected {expected_count}, got {manifest.get('datasets_validated')!r}"
        )

    datasets = manifest.get("datasets")
    if (
        not isinstance(datasets, list)
        or len(datasets) != expected_count
        or any(not isinstance(item, dict) for item in datasets)
    ):
        errors.append(
            f"Manifest 'datasets' must be a {expected_count}-element list containing dataset metadata."
        )
        return errors

    actual_gbi = datasets[0]
    errors.extend(
        f"Manifest datasets[0].{field!r} out of sync: "
        f"expected {expected_meta[field]!r}, got {actual_gbi.get(field)!r}"
        for field in (
            "source",
            "file",
            "record_count",
            "columns",
            "status_breakdown",
            "file_size_bytes",
            "status",
        )
        if actual_gbi.get(field) != expected_meta[field]
    )

    if expected_economic_meta is not None:
        actual_econ = datasets[1]
        errors.extend(
            f"Manifest datasets[1].{field!r} out of sync: "
            f"expected {expected_economic_meta[field]!r}, got {actual_econ.get(field)!r}"
            for field in (
                "source",
                "file",
                "record_count",
                "coverage",
                "frequency",
                "source_urls",
                "file_size_bytes",
                "status",
            )
            if actual_econ.get(field) != expected_economic_meta[field]
        )

    return errors


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Validate GBI JSON/CSV datasets and update or check data_manifest.json."
    )
    parser.add_argument(
        "--input",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"Path to structured JSON source (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "--csv",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Path to generated CSV file (default: {DEFAULT_OUTPUT})",
    )
    parser.add_argument(
        "--economic-context",
        type=Path,
        default=DEFAULT_ECONOMIC_CONTEXT,
        help=f"Path to economic_context.json (default: {DEFAULT_ECONOMIC_CONTEXT})",
    )
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"Path to data_manifest.json (default: {DEFAULT_MANIFEST})",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate datasets and verify data_manifest.json parity without modifying any files.",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    try:
        dataset_meta = build_dataset_metadata(input_path=args.input, csv_path=args.csv)
        economic_meta = build_economic_context_metadata(economic_context_path=args.economic_context)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 1

    if args.check:
        errors = check_manifest_parity(args.manifest, dataset_meta, economic_meta)
        if errors:
            print("Manifest parity check failed:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            f"OK: {args.manifest.name} is in sync with {args.csv.name} "
            f"({dataset_meta['record_count']} records, {len(dataset_meta['columns'])} columns, "
            f"{dataset_meta['file_size_bytes']} bytes) and {economic_meta['file']} "
            f"({economic_meta['record_count']} quarters, {economic_meta['coverage']}, "
            f"{economic_meta['file_size_bytes']} bytes)."
        )
        return 0

    manifest = build_manifest(dataset_meta, economic_meta)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Validated {args.csv.name} ({dataset_meta['record_count']} records, "
        f"{len(dataset_meta['columns'])} columns) and {economic_meta['file']} "
        f"({economic_meta['record_count']} quarters) and wrote {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
