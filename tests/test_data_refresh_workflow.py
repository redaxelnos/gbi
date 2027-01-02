"""Tests for the scheduled data-refresh GitHub Actions workflow."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
WORKFLOW_PATH = REPO_ROOT / ".github" / "workflows" / "data-refresh.yml"


def test_data_refresh_workflow_has_pr_failure_annotation_and_artifact_fallback() -> None:
    wf_text = WORKFLOW_PATH.read_text(encoding="utf-8")
    pr_pin = "peter-evans/create-pull-request@e5b5aa8e18f676760a46ca8f5678522165749f77"
    upload_pin = "actions/upload-artifact@cf430e030ddbb5b0abf93d22962f4752f3646cd9"

    assert not re.search(r"^\s*contents:\s*write\b", wf_text, re.MULTILINE)
    assert not re.search(r"^\s*pull-requests:\s*write\b", wf_text, re.MULTILINE)
    assert "id: create-pr" in wf_text
    assert pr_pin in wf_text
    assert "::error" in wf_text
    assert "Allow GitHub Actions to create and approve pull requests" in wf_text
    assert "steps.create-pr.outcome == 'failure'" in wf_text
    assert upload_pin in wf_text
    assert "retention-days: 7" in wf_text
    assert "gbi_master_database.csv" in wf_text
    assert "data_manifest.json" in wf_text
    assert wf_text.index(pr_pin) < wf_text.index(upload_pin)
