"""Validate gbi_master_database.csv and write data_manifest.json."""

from datetime import datetime, timezone
import json
from pathlib import Path

import pandas as pd


REPO_ROOT = Path(__file__).resolve().parent.parent
CSV_PATH = REPO_ROOT / "gbi_master_database.csv"

REQUIRED_COLUMNS = [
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
    "Timeline",
    "Need_Math",
    "Viability_Math",
    "Rationale",
    "Deployment_Playbook",
    "Effectiveness_Score",
    "Eval_Summary",
    "Eval_Link",
    "Opportunity_Score",
]


def main() -> int:
    if not CSV_PATH.exists():
        raise FileNotFoundError(f"Required dataset missing: {CSV_PATH.name}")

    df = pd.read_csv(CSV_PATH)
    if df.empty:
        raise ValueError(f"Dataset {CSV_PATH.name} is empty (0 rows)")

    missing = [col for col in REQUIRED_COLUMNS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset {CSV_PATH.name} missing required columns: {missing}")

    expected_opp = ((df["Viability_Score"] * 0.6) + (df["Need_Index"] * 0.4)).round(1)
    if not expected_opp.equals(df["Opportunity_Score"].round(1)):
        df["Opportunity_Score"] = expected_opp
        df.to_csv(CSV_PATH, index=False)

    status_counts = {str(k): int(v) for k, v in df["Status"].value_counts().items()}

    manifest = {
        "repository": "redaxelnos/gbi",
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "datasets_validated": 1,
        "datasets": [
            {
                "source": "gbi_master_database",
                "file": CSV_PATH.name,
                "record_count": int(len(df)),
                "columns": list(df.columns),
                "status_breakdown": status_counts,
                "file_size_bytes": CSV_PATH.stat().st_size,
                "refreshed_at": datetime.now(timezone.utc).isoformat(),
                "status": "ok",
            }
        ],
    }

    manifest_path = REPO_ROOT / "data_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Validated {CSV_PATH.name} ({len(df)} records) and wrote {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
