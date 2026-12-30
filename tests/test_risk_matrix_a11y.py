import os
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_gbi_app():
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.chdir(tmp_dir)
        try:
            import app as gbi_app_module
        finally:
            os.chdir(orig_cwd)
    return gbi_app_module


gbi_app = _import_gbi_app()


EXPECTED_STATUS_COLORS = {
    "Active Pilot": "#005a9c",
    "Target Opportunity": "#c43e00",
    "Completed": "#007256",
    "Banned / Blocked": "#6b3fa0",
}


def test_risk_matrix_uses_redundant_symbols_high_contrast_colors_and_outlines():
    all_statuses = sorted(gbi_app.df["Status"].dropna().unique().tolist())
    all_demos = sorted(gbi_app.df["Demographic"].dropna().unique().tolist())
    all_funding = sorted(gbi_app.df["Funding_Category"].dropna().unique().tolist())

    _, _, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", all_statuses, all_demos, all_funding, 0, "tab-1"
    )

    assert len(fig_matrix.data) == len(all_statuses)

    seen_symbols = set()
    for trace in fig_matrix.data:
        status_name = trace.name
        assert status_name in EXPECTED_STATUS_COLORS
        assert trace.marker.color == EXPECTED_STATUS_COLORS[status_name]
        assert trace.marker.symbol is not None
        seen_symbols.add(trace.marker.symbol)
        assert trace.marker.line.color == "#222222"
        assert trace.marker.line.width >= 1.0

    # Every status must have a unique non-color marker symbol (WCAG 2.2 SC 1.4.1)
    assert len(seen_symbols) == len(all_statuses)
