#!/usr/bin/env python3
"""Validate data/gbi_programs.json and gbi_master_database.csv and manage data_manifest.json."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from datetime import datetime, timezone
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
except ImportError:
    from build_csv import (
        CSV_COLUMNS,
        DEFAULT_INPUT,
        DEFAULT_OUTPUT,
        ValidationError,
        build_csv,
    )

REPO_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = REPO_ROOT / "data_manifest.json"
REQUIRED_COLUMNS = list(CSV_COLUMNS)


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


def build_manifest(
    dataset_meta: dict[str, Any],
    *,
    timestamp: str | None = None,
) -> dict[str, Any]:
    """Assemble the full data_manifest.json payload."""
    now_iso = timestamp or datetime.now(timezone.utc).isoformat()
    dataset_entry = {
        "source": dataset_meta["source"],
        "file": dataset_meta["file"],
        "record_count": dataset_meta["record_count"],
        "columns": dataset_meta["columns"],
        "status_breakdown": dataset_meta["status_breakdown"],
        "file_size_bytes": dataset_meta["file_size_bytes"],
        "refreshed_at": now_iso,
        "status": dataset_meta["status"],
    }
    return {
        "repository": "redaxelnos/gbi",
        "generated_at": now_iso,
        "datasets_validated": 1,
        "datasets": [dataset_entry],
    }


def check_manifest_parity(
    manifest_path: Path,
    expected_meta: dict[str, Any],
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

    if manifest.get("repository") != "redaxelnos/gbi":
        errors.append(
            f"Manifest 'repository' mismatch: expected 'redaxelnos/gbi', got {manifest.get('repository')!r}"
        )
    if manifest.get("datasets_validated") != 1:
        errors.append(
            f"Manifest 'datasets_validated' mismatch: expected 1, got {manifest.get('datasets_validated')!r}"
        )

    datasets = manifest.get("datasets")
    if not isinstance(datasets, list) or len(datasets) != 1 or not isinstance(datasets[0], dict):
        errors.append(
            "Manifest 'datasets' must be a single-element list containing dataset metadata."
        )
        return errors

    actual = datasets[0]
    errors.extend(
        f"Manifest datasets[0].{field!r} out of sync: "
        f"expected {expected_meta[field]!r}, got {actual.get(field)!r}"
        for field in (
            "source",
            "file",
            "record_count",
            "columns",
            "status_breakdown",
            "file_size_bytes",
            "status",
        )
        if actual.get(field) != expected_meta[field]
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
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        print(f"Dataset validation failed: {exc}", file=sys.stderr)
        return 1

    if args.check:
        errors = check_manifest_parity(args.manifest, dataset_meta)
        if errors:
            print("Manifest parity check failed:", file=sys.stderr)
            for err in errors:
                print(f"  - {err}", file=sys.stderr)
            return 1
        print(
            f"OK: {args.manifest.name} is in sync with {args.csv.name} "
            f"({dataset_meta['record_count']} records, {len(dataset_meta['columns'])} columns, "
            f"{dataset_meta['file_size_bytes']} bytes)."
        )
        return 0

    manifest = build_manifest(dataset_meta)
    args.manifest.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        f"Validated {args.csv.name} ({dataset_meta['record_count']} records, "
        f"{len(dataset_meta['columns'])} columns) and wrote {args.manifest}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
