"""Shared WCAG 2.2 Level AA design tokens for GBI UI components and Plotly charts.

All semantic UI foreground/background pairs meet WCAG 2.2 SC 1.4.3 (>= 4.5:1),
and all UI borders, map color-scale stops, and map halos meet WCAG 2.2 SC 1.4.11
(>= 3.0:1 against their adjacent surfaces).
"""

UI_COLORS: dict[str, str] = {
    "primary": "#2c3e50",
    "secondary": "#495057",
    "secondary_hover": "#343a40",
    "success": "#0f6b58",
    "link": "#0f6b58",
    "link_hover": "#0b5143",
    "info": "#155a8a",
    "warning": "#8a5300",
    "danger": "#b02a20",
    "dark": "#2c3e50",
    "border": "#767676",
}

SURFACE_COLORS: dict[str, str] = {
    "white": "#ffffff",
    "light": "#f8f9fa",
    "flatly_light": "#ecf0f1",
    "map_basemap": "#f2f3f0",
}

ACCESSIBLE_CHART_PALETTE: list[str] = [
    "#005a9c",
    "#c43e00",
    "#007256",
    "#6b3fa0",
    "#8a5a00",
    "#a61c5c",
    "#2c3e50",
    "#4f6d1a",
]

# Map tokens for carto-positron (#f2f3f0) basemap (WCAG 2.2 SC 1.4.11 >= 3.0:1)
MAP_BASEMAP_BG: str = SURFACE_COLORS["map_basemap"]
MAP_HALO_COLOR: str = "#1f2937"
MAP_HALO_OPACITY: float = 1.0
MAP_HALO_SIZE_DELTA: float = 3.0
MAP_MARKER_OPACITY: float = 0.85

ACCESSIBLE_VIRIDIS_SCALE: list[str] = [
    "#440154",
    "#3b528b",
    "#1f7a7a",
    "#1b6e4b",
]

ACCESSIBLE_PLASMA_SCALE: list[str] = [
    "#0d0887",
    "#6a00a8",
    "#a61c6d",
    "#b33c00",
]

ACCESSIBLE_REDS_SCALE: list[str] = [
    "#c9382b",
    "#a50f15",
    "#67000d",
]

MAP_COLOR_SCALES: dict[str, list[str]] = {
    "viridis": ACCESSIBLE_VIRIDIS_SCALE,
    "plasma": ACCESSIBLE_PLASMA_SCALE,
    "reds": ACCESSIBLE_REDS_SCALE,
}
