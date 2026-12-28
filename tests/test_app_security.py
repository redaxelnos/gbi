import os
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from unittest.mock import patch

import dash
import pytest
import requests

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


def _get_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _wait_for_server(base_url: str, timeout: float = 15.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            response = requests.get(f"{base_url}/", timeout=1.0)
            if response.status_code == 200:
                return
        except requests.RequestException:
            pass
        time.sleep(0.2)
    raise TimeoutError(f"Server at {base_url} did not become ready within {timeout}s")


@pytest.mark.parametrize(
    ("env_value", "expected"),
    [
        (None, False),
        ("", False),
        ("   ", False),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("yes", False),
        ("on", False),
        ("true", True),
        ("TRUE", True),
        (" True ", True),
        ("1", True),
        (" 1 ", True),
    ],
)
def test_is_debug_enabled_parses_dash_debug_strictly(monkeypatch, env_value, expected):
    if env_value is None:
        monkeypatch.delenv("DASH_DEBUG", raising=False)
    else:
        monkeypatch.setenv("DASH_DEBUG", env_value)

    assert gbi_app.is_debug_enabled() is expected


def test_display_click_data_handles_unknown_jurisdiction_from_map():
    fake_ctx = type("Ctx", (), {"triggered": [{"prop_id": "gbi-map.clickData"}]})()
    click_data = {"points": [{"hovertext": "NONEXISTENT_MARKER"}]}

    with patch.object(dash, "callback_context", fake_ctx):
        is_open, content = gbi_app.display_click_data(click_data, None, False)

    assert is_open is False
    assert content is dash.no_update


def test_display_click_data_handles_unknown_jurisdiction_from_risk_matrix():
    fake_ctx = type("Ctx", (), {"triggered": [{"prop_id": "risk-matrix.clickData"}]})()
    click_data = {"points": [{"customdata": ["NONEXISTENT_MARKER"]}]}

    with patch.object(dash, "callback_context", fake_ctx):
        is_open, content = gbi_app.display_click_data(None, click_data, True)

    assert is_open is True
    assert content is dash.no_update


@pytest.mark.parametrize(
    ("trigger_id", "map_click", "matrix_click"),
    [
        ("gbi-map", {"points": []}, None),
        ("gbi-map", {"points": [{}]}, None),
        ("risk-matrix", None, {"points": []}),
        ("risk-matrix", None, {"points": [{"customdata": []}]}),
    ],
)
def test_display_click_data_handles_malformed_click_data(trigger_id, map_click, matrix_click):
    fake_ctx = type("Ctx", (), {"triggered": [{"prop_id": f"{trigger_id}.clickData"}]})()

    with patch.object(dash, "callback_context", fake_ctx):
        is_open, content = gbi_app.display_click_data(map_click, matrix_click, False)

    assert is_open is False
    assert content is dash.no_update


def test_display_click_data_returns_details_for_valid_jurisdiction():
    valid_jurisdiction = gbi_app.df["Jurisdiction"].iloc[0]
    fake_ctx = type("Ctx", (), {"triggered": [{"prop_id": "gbi-map.clickData"}]})()
    click_data = {"points": [{"hovertext": valid_jurisdiction}]}

    with patch.object(dash, "callback_context", fake_ctx):
        is_open, content = gbi_app.display_click_data(click_data, None, False)

    assert is_open is True
    assert content is not dash.no_update


@pytest.mark.parametrize("dash_debug_value", [None, "false"])
def test_entrypoint_disables_werkzeug_debugger_by_default(tmp_path, dash_debug_value):
    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["HOST"] = "127.0.0.1"
    env["PORT"] = str(port)
    if dash_debug_value is None:
        env.pop("DASH_DEBUG", None)
    else:
        env["DASH_DEBUG"] = dash_debug_value

    proc = subprocess.Popen(
        [sys.executable, str(REPO_ROOT / "app.py")],
        cwd=str(tmp_path),
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        _wait_for_server(base_url)

        console_resp = requests.get(f"{base_url}/console", timeout=5.0)
        assert "Werkzeug Debugger" not in console_resp.text
        assert "Interactive Console" not in console_resp.text
        assert "EVALEX" not in console_resp.text
        assert "CONSOLE_MODE" not in console_resp.text

        debugger_asset_resp = requests.get(
            f"{base_url}/?__debugger__=yes&cmd=resource&f=debugger.js",
            timeout=5.0,
        )
        assert "javascript" not in debugger_asset_resp.headers.get("Content-Type", "").lower()
        assert "Werkzeug Debugger" not in debugger_asset_resp.text
        assert "EVALEX" not in debugger_asset_resp.text

        callback_payload = {
            "output": "..offcanvas-details.is_open...offcanvas-content.children..",
            "outputs": [
                {"id": "offcanvas-details", "property": "is_open"},
                {"id": "offcanvas-content", "property": "children"},
            ],
            "inputs": [
                {
                    "id": "gbi-map",
                    "property": "clickData",
                    "value": {"points": [{"hovertext": "NONEXISTENT_MARKER"}]},
                },
                {
                    "id": "risk-matrix",
                    "property": "clickData",
                    "value": None,
                },
                {
                    "id": "datatable-interactivity",
                    "property": "active_cell",
                    "value": None,
                },
            ],
            "changedPropIds": ["gbi-map.clickData"],
            "state": [
                {"id": "offcanvas-details", "property": "is_open", "value": False},
                {
                    "id": "datatable-interactivity",
                    "property": "derived_viewport_data",
                    "value": None,
                },
                {
                    "id": "datatable-interactivity",
                    "property": "data",
                    "value": None,
                },
            ],
        }
        callback_resp = requests.post(
            f"{base_url}/_dash-update-component",
            json=callback_payload,
            timeout=5.0,
        )
        assert callback_resp.status_code == 200
        assert "Werkzeug Debugger" not in callback_resp.text
        assert "EVALEX" not in callback_resp.text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)
