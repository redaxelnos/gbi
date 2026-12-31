import os
import re
import socket
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import requests

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _import_gbi_modules():
    orig_cwd = os.getcwd()
    with tempfile.TemporaryDirectory() as tmp_dir:
        os.chdir(tmp_dir)
        try:
            import app as gbi_app_module
            import theme_tokens as theme_tokens_module
        finally:
            os.chdir(orig_cwd)
    return gbi_app_module, theme_tokens_module


gbi_app, theme_tokens = _import_gbi_modules()


def _hex_to_rgb(hex_color: str) -> tuple[int, int, int]:
    h = hex_color.lstrip("#")
    if len(h) == 3:
        h = "".join(ch * 2 for ch in h)
    return tuple(int(h[i : i + 2], 16) for i in (0, 2, 4))


def _blend_over(fg_hex: str, bg_hex: str, opacity: float) -> tuple[int, int, int]:
    fg = _hex_to_rgb(fg_hex)
    bg = _hex_to_rgb(bg_hex)
    return tuple(round(fg[i] * opacity + bg[i] * (1.0 - opacity)) for i in range(3))


def _relative_luminance(rgb: tuple[int, int, int]) -> float:
    def channel(c: int) -> float:
        s = c / 255.0
        return s / 12.92 if s <= 0.04045 else ((s + 0.055) / 1.055) ** 2.4

    r, g, b = rgb
    return 0.2126 * channel(r) + 0.7152 * channel(g) + 0.0722 * channel(b)


def _contrast_ratio(fg_hex: str, bg_hex: str, opacity: float = 1.0) -> float:
    fg_rgb = _blend_over(fg_hex, bg_hex, opacity) if opacity < 1.0 else _hex_to_rgb(fg_hex)
    l1 = _relative_luminance(fg_rgb)
    l2 = _relative_luminance(_hex_to_rgb(bg_hex))
    lighter, darker = max(l1, l2), min(l1, l2)
    return (lighter + 0.05) / (darker + 0.05)


def _blend_alpha(fg_hex: str, bg_hex: str, alpha: float) -> str:
    fr, fg, fb = _hex_to_rgb(fg_hex)
    br, bg, bb = _hex_to_rgb(bg_hex)
    r = round(fr * alpha + br * (1.0 - alpha))
    g = round(fg * alpha + bg * (1.0 - alpha))
    b = round(fb * alpha + bb * (1.0 - alpha))
    return f"#{r:02x}{g:02x}{b:02x}"


def _parse_css_rule(css: str, selector: str) -> dict[str, str]:
    pattern = rf"{re.escape(selector)}\s*\{{([^}}]*)\}}"
    match = re.search(pattern, css, flags=re.DOTALL)
    assert match, f"Missing CSS rule for selector {selector}"
    props: dict[str, str] = {}
    for line in match.group(1).splitlines():
        cleaned = line.strip()
        if not cleaned or cleaned.startswith("/*") or ":" not in cleaned:
            continue
        prop, val = cleaned.split(":", 1)
        props[prop.strip()] = val.strip().rstrip(";").strip()
    return props


def _extract_css_block(css: str, selector: str) -> str:
    pattern = rf"{re.escape(selector)}\s*\{{([^}}]+)\}}"
    matches = re.findall(pattern, css)
    assert matches, f"Selector {selector!r} not found in compiled stylesheet"
    return "\n".join(matches)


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


EXPECTED_PALETTE = [
    "#005a9c",
    "#c43e00",
    "#007256",
    "#6b3fa0",
    "#8a5a00",
    "#a61c5c",
    "#2c3e50",
    "#4f6d1a",
]


def test_accessible_chart_palette_values_and_contrast():
    assert theme_tokens.ACCESSIBLE_CHART_PALETTE == EXPECTED_PALETTE
    assert gbi_app.ACCESSIBLE_CHART_PALETTE == EXPECTED_PALETTE
    for color in theme_tokens.ACCESSIBLE_CHART_PALETTE:
        ratio = _contrast_ratio(color, theme_tokens.SURFACE_COLORS["white"])
        assert ratio >= 5.20, f"Palette color {color} has contrast {ratio:.2f}:1 (< 5.20:1)"


def test_theme_tokens_ui_and_map_contrast():
    white = theme_tokens.SURFACE_COLORS["white"]
    light = theme_tokens.SURFACE_COLORS["light"]
    flatly_light = theme_tokens.SURFACE_COLORS["flatly_light"]
    basemap = theme_tokens.MAP_BASEMAP_BG

    # Semantic UI text/button/badge contrast (WCAG 2.2 SC 1.4.3 >= 4.5:1)
    for name in (
        "primary",
        "secondary",
        "secondary_hover",
        "success",
        "link",
        "link_hover",
        "info",
        "warning",
        "danger",
        "dark",
    ):
        color = theme_tokens.UI_COLORS[name]
        ratio = _contrast_ratio(white, color)
        assert ratio >= 4.5, f"#ffffff on {name} ({color}) is {ratio:.2f}:1 (< 4.5:1)"

    for name in ("primary", "secondary", "success", "info", "danger", "dark"):
        color = theme_tokens.UI_COLORS[name]
        for surface_name, surface_hex in (
            ("white", white),
            ("light", light),
            ("flatly_light", flatly_light),
        ):
            ratio = _contrast_ratio(color, surface_hex)
            assert ratio >= 4.5, (
                f"{name} ({color}) on {surface_name} ({surface_hex}) is {ratio:.2f}:1 (< 4.5:1)"
            )

    # Border contrast (WCAG 2.2 SC 1.4.11 >= 3.0:1)
    border = theme_tokens.UI_COLORS["border"]
    for surface_name, surface_hex in (
        ("white", white),
        ("light", light),
        ("flatly_light", flatly_light),
    ):
        ratio = _contrast_ratio(border, surface_hex)
        assert ratio >= 3.0, f"border ({border}) on {surface_name} is {ratio:.2f}:1 (< 3.0:1)"

    # Map halo contrast against carto-positron (#f2f3f0) at opacity=1.0
    halo_ratio = _contrast_ratio(
        theme_tokens.MAP_HALO_COLOR, basemap, opacity=theme_tokens.MAP_HALO_OPACITY
    )
    assert halo_ratio >= 3.0, f"Map halo contrast is {halo_ratio:.2f}:1 (< 3.0:1)"

    # All dark-stop map scale colors at opacity=0.85 against carto-positron (#f2f3f0)
    for scale_name, stops in theme_tokens.MAP_COLOR_SCALES.items():
        assert len(stops) >= 3, f"Map scale {scale_name} must define at least 3 stops"
        for stop in stops:
            ratio = _contrast_ratio(stop, basemap, opacity=theme_tokens.MAP_MARKER_OPACITY)
            assert ratio >= 3.0, (
                f"{scale_name} stop {stop} at opacity={theme_tokens.MAP_MARKER_OPACITY} "
                f"on {basemap} is {ratio:.2f}:1 (< 3.0:1)"
            )


def test_compiled_bootstrap_aa_stylesheet_and_forced_colors_safety():
    scss_path = REPO_ROOT / "scripts" / "theme" / "gbi_theme.scss"
    compiled_css_path = REPO_ROOT / "assets" / "gbi_bootstrap_aa.css"
    polish_css_path = REPO_ROOT / "assets" / "accessible_theme.css"

    assert scss_path.is_file(), "scripts/theme/gbi_theme.scss must exist"
    assert compiled_css_path.is_file(), "assets/gbi_bootstrap_aa.css must exist"
    assert polish_css_path.is_file(), "assets/accessible_theme.css must exist"

    scss = scss_path.read_text(encoding="utf-8")
    compiled_css = compiled_css_path.read_text(encoding="utf-8")
    polish_css = polish_css_path.read_text(encoding="utf-8")

    # Custom SCSS and custom polish CSS must not contain !important locks
    assert "!important" not in scss.lower()
    assert "!important" not in polish_css.lower()
    assert "$min-contrast-ratio: 4.5;" in scss
    assert "--bs-nav-tabs-link-active-color" in polish_css

    # Focus indicator preservation (WCAG 2.2 SC 1.4.11 / Technique G195)
    assert "--bs-focus-ring-color:" in compiled_css

    # Verify compiled Bootstrap 5.3 semantic component rules use AA tokens without !important
    expected_button_bgs = {
        ".btn-primary": theme_tokens.UI_COLORS["primary"],
        ".btn-secondary": theme_tokens.UI_COLORS["secondary"],
        ".btn-success": theme_tokens.UI_COLORS["success"],
        ".btn-info": theme_tokens.UI_COLORS["info"],
        ".btn-warning": theme_tokens.UI_COLORS["warning"],
        ".btn-danger": theme_tokens.UI_COLORS["danger"],
    }
    for selector, expected_bg in expected_button_bgs.items():
        block = _extract_css_block(compiled_css, selector)
        assert "!important" not in block.lower(), f"{selector} must not use !important"
        assert f"--bs-btn-bg: {expected_bg};" in block
        assert "--bs-btn-color: #fff;" in block

    secondary_block = _extract_css_block(compiled_css, ".btn-secondary")
    assert f"--bs-btn-hover-bg: {theme_tokens.UI_COLORS['secondary_hover']};" in secondary_block

    for selector, expected_color in (
        (".btn-outline-secondary", theme_tokens.UI_COLORS["secondary"]),
        (".btn-outline-danger", theme_tokens.UI_COLORS["danger"]),
    ):
        block = _extract_css_block(compiled_css, selector)
        assert "!important" not in block.lower(), f"{selector} must not use !important"
        assert f"--bs-btn-color: {expected_color};" in block
        assert f"--bs-btn-border-color: {expected_color};" in block

    for selector in (".alert-warning", ".alert-info"):
        block = _extract_css_block(compiled_css, selector)
        assert "!important" not in block.lower(), f"{selector} must not use !important"

    # Verify alert text-emphasis on bg-subtle meets WCAG 2.2 SC 1.4.3 (>= 4.5:1)
    for variant in ("warning", "info", "danger", "success"):
        fg_match = re.search(
            rf"--bs-{variant}-text-emphasis:\s*(#[0-9a-fA-F]{{3,6}});", compiled_css
        )
        bg_match = re.search(rf"--bs-{variant}-bg-subtle:\s*(#[0-9a-fA-F]{{3,6}});", compiled_css)
        assert fg_match and bg_match, f"Missing {variant} alert tokens in compiled CSS"
        ratio = _contrast_ratio(fg_match.group(1), bg_match.group(1))
        assert ratio >= 4.5, f".alert-{variant} contrast is {ratio:.2f}:1 (< 4.5:1)"


def test_compiled_focus_tokens_and_outlines_meet_wcag_aa():
    compiled_css = (REPO_ROOT / "assets" / "gbi_bootstrap_aa.css").read_text(encoding="utf-8")
    all_surfaces = theme_tokens.SURFACE_COLORS
    light_surfaces = ("white", "light", "flatly_light")

    # 1. Global focus ring token must be opaque and meet WCAG 2.2 SC 1.4.11 (>= 3.0:1)
    opacity_match = re.search(r"--bs-focus-ring-opacity:\s*([^;]+);", compiled_css)
    assert opacity_match, "Missing --bs-focus-ring-opacity in compiled CSS"
    assert float(opacity_match.group(1).strip()) == 1.0

    ring_color_match = re.search(r"--bs-focus-ring-color:\s*(#[0-9a-fA-F]{3,6});", compiled_css)
    assert ring_color_match, "--bs-focus-ring-color must compile to an opaque hex color"
    ring_color = ring_color_match.group(1).lower()
    assert ring_color == theme_tokens.UI_COLORS["primary"]

    for surface_name, surface_hex in all_surfaces.items():
        ratio = _contrast_ratio(ring_color, surface_hex)
        assert ratio >= 3.0, (
            f"--bs-focus-ring-color ({ring_color}) on {surface_name} ({surface_hex}) "
            f"is {ratio:.2f}:1 (< 3.0:1)"
        )
    for surface_name in light_surfaces:
        surface_hex = all_surfaces[surface_name]
        ratio = _contrast_ratio(ring_color, surface_hex)
        assert ratio >= 9.5, (
            f"--bs-focus-ring-color ({ring_color}) on {surface_name} ({surface_hex}) "
            f"is {ratio:.2f}:1 (< 9.5:1)"
        )

    # 2. Form focus borders must meet WCAG 2.2 SC 1.4.11 (>= 3.0:1) on all surfaces
    for selector in (".form-control:focus", ".form-select:focus", ".form-check-input:focus"):
        props = _parse_css_rule(compiled_css, selector)
        border_color = props.get("border-color", "")
        assert re.fullmatch(r"#[0-9a-fA-F]{3,6}", border_color), (
            f"{selector} border-color must be an opaque hex color, got {border_color!r}"
        )
        for surface_name, surface_hex in all_surfaces.items():
            ratio = _contrast_ratio(border_color, surface_hex)
            assert ratio >= 3.0, (
                f"{selector} border-color ({border_color}) on {surface_name} ({surface_hex}) "
                f"is {ratio:.2f}:1 (< 3.0:1)"
            )
        box_shadow = props.get("box-shadow", "")
        assert "rgba(" not in box_shadow.lower(), (
            f"{selector} must not use translucent rgba box-shadow: {box_shadow!r}"
        )

    # 3. Accordion, close button, and nav-link focus shadow tokens must be opaque high-contrast
    for token_name in ("--bs-accordion-btn-focus-box-shadow", "--bs-btn-close-focus-shadow"):
        token_match = re.search(rf"{re.escape(token_name)}:\s*([^;]+);", compiled_css)
        assert token_match, f"Missing {token_name} in compiled CSS"
        color_match = re.search(r"#[0-9a-fA-F]{3,6}", token_match.group(1))
        assert color_match, f"{token_name} must use an opaque hex color: {token_match.group(1)!r}"
        for surface_name, surface_hex in all_surfaces.items():
            ratio = _contrast_ratio(color_match.group(0), surface_hex)
            assert ratio >= 3.0, (
                f"{token_name} ({color_match.group(0)}) on {surface_name} is {ratio:.2f}:1 (< 3.0:1)"
            )

    # 4. Button focus override must disable translucent 0.5-alpha --bs-btn-focus-box-shadow
    btn_override_blocks = re.findall(r"(?m)^\.btn\s*\{([^}]+)\}", compiled_css)
    assert any("--bs-btn-focus-box-shadow: none;" in block for block in btn_override_blocks), (
        "Compiled CSS must override .btn { --bs-btn-focus-box-shadow: none; }"
    )

    # 5. Shared :focus-visible outline rule must cover all interactive Bootstrap controls
    required_focus_selectors = (
        ".btn:focus-visible",
        ".btn-check:focus-visible + .btn",
        ".btn-check + .btn:focus-visible",
        ".form-control:focus-visible",
        ".form-select:focus-visible",
        ".form-check-input:focus-visible",
        ".nav-link:focus-visible",
        ".accordion-button:focus-visible",
        ".btn-close:focus-visible",
    )
    focus_visible_rules = re.findall(r"([^{}]+:focus-visible[^{}]*)\{([^}]+)\}", compiled_css)
    matching_outline_rules = [
        (sel_group, body)
        for sel_group, body in focus_visible_rules
        if "outline:" in body and "outline-offset:" in body
    ]
    assert matching_outline_rules, "Missing shared :focus-visible outline rule in compiled CSS"

    sel_group, body = matching_outline_rules[-1]
    assert "!important" not in body.lower(), "Shared :focus-visible rule must not use !important"
    for required_sel in required_focus_selectors:
        assert required_sel in sel_group, (
            f"Shared :focus-visible outline rule missing selector {required_sel!r}"
        )

    outline_match = re.search(r"outline:\s*2px\s+solid\s+(#[0-9a-fA-F]{3,6});", body)
    assert outline_match, f"Shared :focus-visible rule must set 2px solid hex outline: {body!r}"
    assert re.search(r"outline-offset:\s*2px;", body), (
        f"Shared :focus-visible rule must set outline-offset: 2px: {body!r}"
    )

    outline_color = outline_match.group(1).lower()
    for surface_name, surface_hex in all_surfaces.items():
        ratio = _contrast_ratio(outline_color, surface_hex)
        assert ratio >= 3.0, (
            f":focus-visible outline ({outline_color}) on {surface_name} ({surface_hex}) "
            f"is {ratio:.2f}:1 (< 3.0:1)"
        )


def test_dark_surface_focus_and_checked_contrast_and_btn_close_white():
    compiled_css = (REPO_ROOT / "assets" / "gbi_bootstrap_aa.css").read_text(encoding="utf-8")
    dark_surface_hex = theme_tokens.UI_COLORS["dark"]
    dark_surface_classes = (".bg-dark", ".bg-primary", ".text-bg-dark", ".text-bg-primary")
    interactive_focus_selectors = (
        ".btn:focus-visible",
        ".btn-check:focus-visible + .btn",
        ".btn-check + .btn:focus-visible",
        ".form-control:focus-visible",
        ".form-select:focus-visible",
        ".form-check-input:focus-visible",
        ".nav-link:focus-visible",
        ".accordion-button:focus-visible",
        ".btn-close:focus-visible",
    )

    # 1. Dark-surface :focus-visible outline-color must meet >= 3.0:1 against #2c3e50
    dark_outline_rules = [
        (sel_group, body)
        for sel_group, body in re.findall(r"([^{}]+:focus-visible[^{}]*)\{([^}]+)\}", compiled_css)
        if "outline-color:" in body
    ]
    assert dark_outline_rules, "Missing dark-surface :focus-visible outline-color rule"
    sel_group, body = dark_outline_rules[-1]
    assert "!important" not in body.lower(), (
        "Dark-surface :focus-visible rule must not use !important"
    )
    for surface_cls in dark_surface_classes:
        for control_sel in interactive_focus_selectors:
            expected_sel = f"{surface_cls} {control_sel}"
            assert expected_sel in sel_group, (
                f"Dark-surface :focus-visible rule missing selector {expected_sel!r}"
            )

    outline_color_match = re.search(r"outline-color:\s*(#[0-9a-fA-F]{3,6});", body)
    assert outline_color_match, f"Dark-surface :focus-visible must set hex outline-color: {body!r}"
    dark_outline_hex = outline_color_match.group(1).lower()
    dark_outline_ratio = _contrast_ratio(dark_outline_hex, dark_surface_hex)
    assert dark_outline_ratio >= 3.0, (
        f"Dark-surface :focus-visible outline-color ({dark_outline_hex}) on {dark_surface_hex} "
        f"is {dark_outline_ratio:.2f}:1 (< 3.0:1)"
    )

    # 2. Dark-surface .form-check-input:checked and :focus border-color must meet >= 3.0:1
    dark_check_rules = [
        (sel_group, body)
        for sel_group, body in re.findall(
            r"([^{}]+\.form-check-input:(?:checked|focus)[^{}]*)\{([^}]+)\}", compiled_css
        )
        if ".bg-dark" in sel_group and "border-color:" in body
    ]
    assert dark_check_rules, (
        "Missing dark-surface .form-check-input:checked/:focus border-color rule"
    )
    check_sel_group, check_body = dark_check_rules[-1]
    for surface_cls in dark_surface_classes:
        for state_sel in (".form-check-input:checked", ".form-check-input:focus"):
            expected_sel = f"{surface_cls} {state_sel}"
            assert expected_sel in check_sel_group, (
                f"Dark-surface form-check rule missing selector {expected_sel!r}"
            )

    border_color_match = re.search(r"border-color:\s*(#[0-9a-fA-F]{3,6});", check_body)
    assert border_color_match, (
        f"Dark-surface form-check rule must set hex border-color: {check_body!r}"
    )
    border_hex = border_color_match.group(1).lower()
    border_ratio = _contrast_ratio(border_hex, dark_surface_hex)
    assert border_ratio >= 3.0, (
        f"Dark-surface .form-check-input border-color ({border_hex}) on {dark_surface_hex} "
        f"is {border_ratio:.2f}:1 (< 3.0:1)"
    )

    # 3. .btn-close-white override must disable invert() filter and use a white SVG fill
    btn_close_white_blocks = re.findall(r"(?m)^\.btn-close-white\s*\{([^}]+)\}", compiled_css)
    assert btn_close_white_blocks, "Missing .btn-close-white rule in compiled CSS"
    final_btn_close_white = btn_close_white_blocks[-1]
    assert re.search(r"--bs-btn-close-filter:\s*none;", final_btn_close_white), (
        f".btn-close-white must set --bs-btn-close-filter: none to avoid inverting focus outlines: "
        f"{final_btn_close_white!r}"
    )
    assert "invert(" not in final_btn_close_white.lower(), (
        f".btn-close-white override must not use invert(): {final_btn_close_white!r}"
    )
    assert re.search(
        r"--bs-btn-close-bg:\s*url\([^)]*fill='%23(?:fff|ffffff)'[^)]*\);",
        final_btn_close_white,
        flags=re.IGNORECASE,
    ), f".btn-close-white must use a white SVG fill in --bs-btn-close-bg: {final_btn_close_white!r}"


def test_comparison_chip_close_button_meets_target_size_and_omits_duplicate_glyph():
    compiled_css = (REPO_ROOT / "assets" / "gbi_bootstrap_aa.css").read_text(encoding="utf-8")
    chip_close_props = _parse_css_rule(compiled_css, ".gbi-chip-close")
    assert chip_close_props.get("box-sizing") == "border-box"
    assert chip_close_props.get("min-width") == "24px"
    assert chip_close_props.get("min-height") == "24px"
    assert chip_close_props.get("background-size") == "0.65rem auto"

    sample_pilot = str(gbi_app.df["Jurisdiction"].iloc[0])
    chips = gbi_app.build_comparison_tray_chips([sample_pilot])
    assert isinstance(chips, list) and len(chips) == 1
    badge = chips[0]
    assert badge.color == "primary"

    close_btn = badge.children[1]
    assert close_btn.id == {"type": "unpin-chip-btn", "index": sample_pilot}
    assert close_btn.title == f"Remove {sample_pilot}"
    assert getattr(close_btn, "aria-label", None) == f"Remove {sample_pilot} from comparison"

    classes = set((close_btn.className or "").split())
    assert {"btn-close", "btn-close-white", "gbi-chip-close"}.issubset(classes)

    children = getattr(close_btn, "children", None)
    assert children in (None, "", []), (
        f"unpin-chip-btn must not render literal close glyph over SVG icon, got {children!r}"
    )

    style = getattr(close_btn, "style", None) or {}
    assert "fontSize" not in style, (
        f"unpin-chip-btn must not override fontSize inline (shrinks hit target), got {style!r}"
    )


def test_freshness_badge_stale_state_uses_white_text():
    stale_summary = {
        "stale_count": 3,
        "stale_threshold_days": 180,
        "latest_date": "2025-01-01",
        "total_count": 40,
    }
    container = gbi_app.build_freshness_badges(stale_summary)
    freshness_badge = container.children[0]
    assert freshness_badge.id == "freshness-badge"
    assert freshness_badge.color == "warning"
    assert freshness_badge.text_color == "white"


def test_gbi_map_uses_accessible_scales_and_dark_halo_underlay():
    expected_scales = {
        "Cohort_Size": theme_tokens.ACCESSIBLE_VIRIDIS_SCALE,
        "Need_Index": theme_tokens.ACCESSIBLE_REDS_SCALE,
        "Viability_Score": theme_tokens.ACCESSIBLE_VIRIDIS_SCALE,
        "Opportunity_Score": theme_tokens.ACCESSIBLE_PLASMA_SCALE,
    }
    for metric, expected_scale in expected_scales.items():
        fig_map, _, _, _, _, _ = gbi_app._update_dashboards_callback(
            metric, gbi_app.ALL_STATUSES, gbi_app.ALL_DEMOS, gbi_app.ALL_FUNDING, 0, "tab-1"
        )
        assert len(fig_map.data) == 2, f"{metric} map must include halo underlay + primary trace"
        halo_trace, primary_trace = fig_map.data[0], fig_map.data[1]

        assert halo_trace.hoverinfo == "skip"
        assert halo_trace.showlegend is False
        assert halo_trace.marker.color == theme_tokens.MAP_HALO_COLOR
        assert halo_trace.marker.opacity == theme_tokens.MAP_HALO_OPACITY
        assert halo_trace.marker.sizemode == "diameter"

        raw_sizes = np.asarray(primary_trace.marker.size, dtype=float)
        expected_halo_sizes = (
            np.sqrt(np.maximum(raw_sizes, 0.0) / float(primary_trace.marker.sizeref))
            + theme_tokens.MAP_HALO_SIZE_DELTA
        )
        assert np.allclose(halo_trace.marker.size, expected_halo_sizes)

        scale_colors = [color for _pos, color in fig_map.layout.coloraxis.colorscale]
        assert scale_colors == expected_scale


def test_charts_use_accessible_palette_and_donut_white_borders():
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    # Tab 1: funding-donut and risk-matrix
    _fig_map, fig_donut, fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
        "Opportunity_Score", statuses, demos, funding, 0, "tab-1"
    )

    assert len(fig_donut.data) == 1
    donut_trace = fig_donut.data[0]
    assert list(fig_donut.layout.piecolorway[: len(EXPECTED_PALETTE)]) == EXPECTED_PALETTE
    assert donut_trace.marker.line.color == "#ffffff"
    assert donut_trace.marker.line.width == 2

    assert len(fig_matrix.data) == len(statuses)
    matrix_colors = [trace.marker.color for trace in fig_matrix.data]
    assert all(c in EXPECTED_PALETTE for c in matrix_colors)

    # Tab 2: vendor-bar-chart and disbursement-bar-chart
    filter_state = gbi_app.sync_shared_filter_state(statuses, demos, funding, None)
    fig_vendor, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Intake_Partner", filter_state
    )
    fig_disbursement, _, _, _, _ = gbi_app._render_vendor_chart_callback(
        "tab-market", "Disbursement_Partner", filter_state
    )
    assert len(fig_vendor.data) > 0
    vendor_colors = [trace.marker.color for trace in fig_vendor.data]
    assert all(c in EXPECTED_PALETTE for c in vendor_colors)

    assert len(fig_disbursement.data) > 0
    disbursement_colors = [trace.marker.color for trace in fig_disbursement.data]
    assert all(c in EXPECTED_PALETTE for c in disbursement_colors)


def test_dash_serves_compiled_aa_theme_without_flatly(tmp_path):
    external = getattr(gbi_app.app.config, "external_stylesheets", []) or []
    assert not any(
        "bootswatch" in str(url).lower() or "flatly" in str(url).lower() for url in external
    )

    port = _get_free_port()
    base_url = f"http://127.0.0.1:{port}"

    env = os.environ.copy()
    env["HOST"] = "127.0.0.1"
    env["PORT"] = str(port)
    env.pop("DASH_DEBUG", None)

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

        index_html = requests.get(f"{base_url}/", timeout=5.0).text
        assert "bootswatch" not in index_html.lower(), "Flatly CDN stylesheet must not be loaded"
        assert "gbi_bootstrap_aa.css" in index_html, (
            "gbi_bootstrap_aa.css link not found in index HTML"
        )

        css_resp = requests.get(f"{base_url}/assets/gbi_bootstrap_aa.css", timeout=5.0)
        assert css_resp.status_code == 200
        assert "--bs-primary: #2c3e50;" in css_resp.text
        assert "--bs-warning: #8a5300;" in css_resp.text
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5.0)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait(timeout=5.0)


def test_flatly_component_css_overrides_meet_wcag_aa():
    css_path = REPO_ROOT / "assets" / "accessible_theme.css"
    css = css_path.read_text(encoding="utf-8")

    # Preserve Forced Colors Mode compatibility
    assert "!important" not in css.lower()

    solid_buttons = (
        ".btn-secondary",
        ".btn-danger",
        ".btn-warning",
        ".btn-info",
        ".btn-success",
    )
    for selector in solid_buttons:
        props = _parse_css_rule(css, selector)
        for fg_key, bg_key in (
            ("--bs-btn-color", "--bs-btn-bg"),
            ("--bs-btn-hover-color", "--bs-btn-hover-bg"),
            ("--bs-btn-active-color", "--bs-btn-active-bg"),
        ):
            assert fg_key in props and bg_key in props, f"{selector} missing {fg_key}/{bg_key}"
            ratio = _contrast_ratio(props[fg_key], props[bg_key])
            assert ratio >= 4.5, (
                f"{selector} {fg_key} ({props[fg_key]}) on {bg_key} ({props[bg_key]}) "
                f"is {ratio:.2f}:1 (< 4.5:1)"
            )
        assert "--bs-btn-focus-shadow-rgb" not in props, (
            f"{selector} must not rely on translucent 0.5-alpha focus shadow RGB token"
        )
        assert props.get("--bs-btn-focus-box-shadow") == "none", (
            f"{selector} must disable translucent focus box-shadow in favor of shared outline"
        )

    outline_buttons = (".btn-outline-secondary", ".btn-outline-danger")
    for selector in outline_buttons:
        props = _parse_css_rule(css, selector)
        fg = props["--bs-btn-color"]
        border = props["--bs-btn-border-color"]
        for surface in ("#ffffff", "#ecf0f1"):
            fg_ratio = _contrast_ratio(fg, surface)
            border_ratio = _contrast_ratio(border, surface)
            assert fg_ratio >= 4.5, (
                f"{selector} text ({fg}) on {surface} is {fg_ratio:.2f}:1 (< 4.5:1)"
            )
            assert border_ratio >= 4.5, (
                f"{selector} border ({border}) on {surface} is {border_ratio:.2f}:1 (< 4.5:1)"
            )
        for fg_key, bg_key in (
            ("--bs-btn-hover-color", "--bs-btn-hover-bg"),
            ("--bs-btn-active-color", "--bs-btn-active-bg"),
        ):
            ratio = _contrast_ratio(props[fg_key], props[bg_key])
            assert ratio >= 4.5, (
                f"{selector} {fg_key} ({props[fg_key]}) on {bg_key} ({props[bg_key]}) "
                f"is {ratio:.2f}:1 (< 4.5:1)"
            )
        assert "--bs-btn-focus-shadow-rgb" not in props, (
            f"{selector} must not rely on translucent 0.5-alpha focus shadow RGB token"
        )
        assert props.get("--bs-btn-focus-box-shadow") == "none", (
            f"{selector} must disable translucent focus box-shadow in favor of shared outline"
        )

    expected_alerts = {
        ".alert-warning": ("#ffffff", "#8a5300"),
        ".alert-info": ("#ffffff", "#155a8a"),
    }
    for selector, (expected_fg, expected_bg) in expected_alerts.items():
        props = _parse_css_rule(css, selector)
        assert props.get("--bs-alert-color") == expected_fg
        assert props.get("--bs-alert-bg") == expected_bg
        ratio = _contrast_ratio(props["--bs-alert-color"], props["--bs-alert-bg"])
        assert ratio >= 4.5, f"{selector} contrast is {ratio:.2f}:1 (< 4.5:1)"


def test_freshness_badge_uses_white_text_for_fresh_and_stale_states():
    fresh_summary = {
        "latest_date": "2026-03-01",
        "oldest_date": "2026-02-01",
        "stale_count": 0,
        "total_count": 50,
        "stale_threshold_days": 180,
    }
    stale_summary = {
        "latest_date": "2025-01-15",
        "oldest_date": "2024-01-01",
        "stale_count": 12,
        "total_count": 50,
        "stale_threshold_days": 180,
    }

    fresh_div = gbi_app.build_freshness_badges(fresh_summary)
    fresh_badge = fresh_div.children[0]
    assert fresh_badge.id == "freshness-badge"
    assert fresh_badge.color == "success"
    assert fresh_badge.text_color == "white"
    assert _contrast_ratio("#ffffff", "#0f6b58") >= 4.5

    stale_div = gbi_app.build_freshness_badges(stale_summary)
    stale_badge = stale_div.children[0]
    assert stale_badge.id == "freshness-badge"
    assert stale_badge.color == "warning"
    assert stale_badge.text_color == "white"
    assert _contrast_ratio("#ffffff", "#8a5300") >= 4.5


def test_gbi_map_uses_accessible_scales_and_dark_halo_trace():
    basemap_bg = "#f2f3f0"
    statuses = gbi_app.df["Status"].unique().tolist()
    demos = gbi_app.df["Demographic"].unique().tolist()
    funding = gbi_app.df["Funding_Category"].unique().tolist()

    expected_scales = {
        "Cohort_Size": gbi_app.ACCESSIBLE_VIRIDIS_SCALE,
        "Need_Index": gbi_app.ACCESSIBLE_REDS_SCALE,
        "Viability_Score": gbi_app.ACCESSIBLE_VIRIDIS_SCALE,
        "Opportunity_Score": gbi_app.ACCESSIBLE_PLASMA_SCALE,
    }

    for metric, expected_stops in expected_scales.items():
        fig_map, _fig_donut, _fig_matrix, _, _, _ = gbi_app._update_dashboards_callback(
            metric, statuses, demos, funding, 0, "tab-1"
        )
        assert len(fig_map.data) == 2, f"{metric}: expected halo + primary data trace"

        halo_trace, data_trace = fig_map.data[0], fig_map.data[1]
        assert halo_trace.type == "scattermap"
        assert halo_trace.marker.color == "#1f2937"
        assert halo_trace.marker.opacity == 1.0
        assert halo_trace.marker.sizemode == "diameter"
        assert halo_trace.hoverinfo == "skip"
        assert halo_trace.showlegend is False
        assert _contrast_ratio(halo_trace.marker.color, basemap_bg) >= 3.0

        assert data_trace.type == "scattermap"
        assert data_trace.marker.opacity == 0.85

        # Verify halo markers are 3 px larger than rendered data marker diameters
        sizeref = data_trace.marker.sizeref
        raw_sizes = list(data_trace.marker.size)
        halo_sizes = list(halo_trace.marker.size)
        assert len(halo_sizes) == len(raw_sizes)
        for raw_s, halo_s in zip(raw_sizes, halo_sizes, strict=True):
            expected_diam = (float(raw_s) / sizeref) ** 0.5
            assert abs(float(halo_s) - (expected_diam + 3.0)) < 1e-6

        # Verify continuous colorscale matches expected dark-stop scale and passes 3.0:1 at opacity 0.85
        scale_colors = [color for _pos, color in fig_map.layout.coloraxis.colorscale]
        assert scale_colors == expected_stops
        for stop_hex in scale_colors:
            blended = _blend_alpha(stop_hex, basemap_bg, 0.85)
            ratio = _contrast_ratio(blended, basemap_bg)
            assert ratio >= 3.0, (
                f"{metric} stop {stop_hex} at opacity 0.85 on {basemap_bg} "
                f"has contrast {ratio:.2f}:1 (< 3.0:1)"
            )


def test_range_slider_css_meets_wcag_aa_contrast_focus_and_target_size():
    css = (REPO_ROOT / "assets" / "accessible_theme.css").read_text(encoding="utf-8")
    assert "!important" not in css.lower()

    surfaces = (
        theme_tokens.SURFACE_COLORS["white"],
        theme_tokens.SURFACE_COLORS["flatly_light"],
    )

    # Mark text contrast >= 4.5:1 (WCAG 2.2 SC 1.4.3)
    for selector in (".rc-slider-mark-text,\n.rc-slider-mark-text-active", ".dash-slider-mark"):
        props = _parse_css_rule(css, selector)
        color = props["color"].lower()
        assert color == theme_tokens.UI_COLORS["secondary"]
        for surface in surfaces:
            ratio = _contrast_ratio(color, surface)
            assert ratio >= 4.5, f"{selector} color {color} on {surface} is {ratio:.2f}:1 (< 4.5:1)"

    # Rail contrast >= 3.0:1 (WCAG 2.2 SC 1.4.11)
    for selector in (".rc-slider-rail", ".dash-slider-track"):
        props = _parse_css_rule(css, selector)
        bg = props["background-color"].lower()
        assert bg == theme_tokens.UI_COLORS["border"]
        for surface in surfaces:
            ratio = _contrast_ratio(bg, surface)
            assert ratio >= 3.0, f"{selector} bg {bg} on {surface} is {ratio:.2f}:1 (< 3.0:1)"

    # Handle target size >= 24x24 CSS px (WCAG 2.2 SC 2.5.8)
    for selector in (".rc-slider-handle", ".dash-slider-root .dash-slider-thumb"):
        props = _parse_css_rule(css, selector)
        width_px = int(props["width"].removesuffix("px"))
        height_px = int(props["height"].removesuffix("px"))
        assert width_px >= 24, f"{selector} width {width_px}px < 24px"
        assert height_px >= 24, f"{selector} height {height_px}px < 24px"

    # Focus indicator uses Forced Colors Mode safe native outline >= 3.0:1 (WCAG 2.2 SC 1.4.11 & 2.4.7)
    focus_selectors = (
        ".rc-slider-handle:focus,\n.rc-slider-handle:focus-visible",
        ".dash-slider-root .dash-slider-thumb:focus,\n.dash-slider-root .dash-slider-thumb:focus-visible",
    )
    for selector in focus_selectors:
        props = _parse_css_rule(css, selector)
        outline = props["outline"].lower()
        assert outline == f"2px solid {theme_tokens.UI_COLORS['primary']}"
        assert props["outline-offset"] == "2px"
        assert props["box-shadow"] == "none"
        for surface in surfaces:
            ratio = _contrast_ratio(theme_tokens.UI_COLORS["primary"], surface)
            assert ratio >= 3.0, f"{selector} outline on {surface} is {ratio:.2f}:1 (< 3.0:1)"
