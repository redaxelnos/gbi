"""Optional utility to merge data/national_pilots_expanded.json into data/gbi_programs.json.

By default this script runs in --dry-run mode so existing Dash 40-row pytest suites remain
untouched until you are ready to promote expanded waves into the core Dash database.

Usage:
    python scripts/merge_expanded_pilots.py
    python scripts/merge_expanded_pilots.py --apply
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_JSON_PATH = os.path.join(BASE_DIR, "data", "gbi_programs.json")
EXPANDED_JSON_PATH = os.path.join(BASE_DIR, "data", "national_pilots_expanded.json")


def merge_catalog(
    base_payload: dict[str, Any],
    expanded_payload: dict[str, Any],
) -> tuple[dict[str, Any], int, int]:
    """Apply verified overrides and append non-duplicate expanded programs."""
    programs = [dict(p) for p in base_payload.get("programs", [])]
    overrides = expanded_payload.get("record_overrides", {})
    additions = expanded_payload.get("additional_programs", [])

    overrides_applied = 0
    existing_keys: set[str] = set()
    for prog in programs:
        jurisdiction = str(prog.get("Jurisdiction", "")).strip()
        existing_keys.add(jurisdiction.lower())
        if jurisdiction in overrides and isinstance(overrides[jurisdiction], dict):
            prog.update(overrides[jurisdiction])
            overrides_applied += 1

    added_count = 0
    for item in additions:
        jurisdiction = str(item.get("Jurisdiction", "")).strip()
        if not jurisdiction or jurisdiction.lower() in existing_keys:
            continue
        programs.append(dict(item))
        existing_keys.add(jurisdiction.lower())
        added_count += 1

    merged = dict(base_payload)
    merged["programs"] = programs
    return merged, overrides_applied, added_count


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Merge expanded GBI pilots into data/gbi_programs.json.",
    )
    parser.add_argument(
        "--apply",
        action="store_true",
        help="Write merged records into data/gbi_programs.json (default is dry-run).",
    )
    args = parser.parse_args()

    with open(BASE_JSON_PATH, encoding="utf-8") as fh:
        base_payload = json.load(fh)
    with open(EXPANDED_JSON_PATH, encoding="utf-8") as fh:
        expanded_payload = json.load(fh)

    merged, overrides_applied, added_count = merge_catalog(base_payload, expanded_payload)
    total_rows = len(merged["programs"])
    print(
        f"[INFO] Base rows: {len(base_payload.get('programs', []))} | "
        f"Overrides: {overrides_applied} | Added: {added_count} | Total: {total_rows}"
    )

    if not args.apply:
        print("[DRY-RUN] No files written. Re-run with --apply to write data/gbi_programs.json.")
        return 0

    with open(BASE_JSON_PATH, "w", encoding="utf-8") as fh:
        json.dump(merged, fh, indent=2)
        fh.write("\n")
    print(f"[OK] Wrote {total_rows} programs to {BASE_JSON_PATH}.")
    print("[NEXT] Run `python scripts/build_csv.py` and `python scripts/refresh_data.py`.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
