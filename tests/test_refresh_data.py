"""Tests for scripts/refresh_data.py manifest generation, parity checks, and CSV non-mutation."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

from scripts import build_csv, refresh_data

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_repo_manifest_passes_check_with_all_27_columns():
    assert refresh_data.REQUIRED_COLUMNS == build_csv.CSV_COLUMNS
    assert len(refresh_data.REQUIRED_COLUMNS) == 27

    rc = refresh_data.main(["--check"])
    assert rc == 0

    manifest = json.loads((REPO_ROOT / "data_manifest.json").read_text(encoding="utf-8"))
    dataset = manifest["datasets"][0]
    assert dataset["columns"] == build_csv.CSV_COLUMNS
    assert len(dataset["columns"]) == 27
    assert dataset["file_size_bytes"] == (REPO_ROOT / "gbi_master_database.csv").stat().st_size
    assert dataset["record_count"] == 40


def test_refresh_data_writes_manifest_and_detects_drift_without_mutating_csv(tmp_path: Path):
    src_json = tmp_path / "gbi_programs.json"
    src_csv = tmp_path / "gbi_master_database.csv"
    manifest_path = tmp_path / "data_manifest.json"

    shutil.copy2(REPO_ROOT / "data" / "gbi_programs.json", src_json)
    shutil.copy2(REPO_ROOT / "gbi_master_database.csv", src_csv)
    original_csv_bytes = src_csv.read_bytes()

    # Missing manifest fails --check
    assert (
        refresh_data.main(
            [
                "--input",
                str(src_json),
                "--csv",
                str(src_csv),
                "--manifest",
                str(manifest_path),
                "--check",
            ]
        )
        == 1
    )

    # Generating manifest succeeds without mutating CSV
    assert (
        refresh_data.main(
            [
                "--input",
                str(src_json),
                "--csv",
                str(src_csv),
                "--manifest",
                str(manifest_path),
            ]
        )
        == 0
    )
    assert src_csv.read_bytes() == original_csv_bytes
    assert manifest_path.exists()

    # Parity check passes immediately after generation
    assert (
        refresh_data.main(
            [
                "--input",
                str(src_json),
                "--csv",
                str(src_csv),
                "--manifest",
                str(manifest_path),
                "--check",
            ]
        )
        == 0
    )

    # Corrupting file_size_bytes in manifest causes --check to fail without modifying manifest
    manifest_data = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest_data["datasets"][0]["file_size_bytes"] = 12345
    stale_text = json.dumps(manifest_data, indent=2) + "\n"
    manifest_path.write_text(stale_text, encoding="utf-8")

    assert (
        refresh_data.main(
            [
                "--input",
                str(src_json),
                "--csv",
                str(src_csv),
                "--manifest",
                str(manifest_path),
                "--check",
            ]
        )
        == 1
    )
    assert manifest_path.read_text(encoding="utf-8") == stale_text
    assert src_csv.read_bytes() == original_csv_bytes
