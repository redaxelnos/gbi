"""Reusable visualization accessibility helpers for Dash applications.

Implements WCAG 2.2 SC 1.1.1 (G95, G74, G92, Situation F), SC 1.4.13 (SCR39),
and SC 4.1.2 (ARIA14, G108) patterns consistently for Dash visualizations.
"""

from __future__ import annotations

from typing import Any, Callable, Mapping, Sequence

import dash_bootstrap_components as dbc
import pandas as pd
from dash import html


def decorative_icon(class_name: str) -> html.I:
    """Render a decorative Bootstrap icon hidden from assistive technology (WCAG 1.1.1 Situation F)."""
    return html.I(className=class_name, **{"aria-hidden": "true"})


def accessible_graph_region(
    graph_component: Any,
    region_label: str,
    summary_id: str,
    table_id: str,
    extra_children: list[Any] | None = None,
    summary_title: str = "Visualization Summary",
) -> html.Div:
    """Wrap a dcc.Graph with role='region', aria-label, live summary, and companion table container."""
    children: list[Any] = [
        graph_component,
        html.Div(
            [
                html.Div(summary_title, className="fw-semibold small text-primary mb-1"),
                html.Div(id=summary_id, className="small text-dark"),
            ],
            className="bg-light border-start border-4 border-primary rounded p-2 mt-2 mb-2",
            **{"aria-live": "polite"},
        ),
        html.Div(
            id=table_id,
            className="table-responsive mt-2",
            style={"maxHeight": "280px", "overflowY": "auto"},
            tabIndex=0,
            role="region",
            **{"aria-label": f"{region_label} data table"},
        ),
    ]
    if extra_children:
        children.extend(extra_children)

    return html.Div(
        children,
        role="region",
        **{"aria-label": region_label},
    )


def render_summary_text(text: str) -> html.P:
    """Render a dynamic plain-text summary paragraph beneath a visualization."""
    return html.P(text, className="mb-0")


def render_accessible_table(
    df: pd.DataFrame,
    caption: str,
    columns: Sequence[tuple[str, str]],
    max_rows: int = 50,
    formatters: Mapping[str, Callable[[Any], str]] | None = None,
    empty_message: str = "No records match the current filters.",
) -> dbc.Table:
    """Render a semantic Bootstrap HTML table with caption and <th scope='col'> headers (WCAG 1.1.1 G92)."""
    fmt_map = formatters or {}
    total_rows = 0 if df is None else len(df)

    if total_rows == 0:
        return dbc.Table(
            [
                html.Caption(caption, style={"captionSide": "top"}, className="fw-semibold small text-dark py-1"),
                html.Thead(
                    html.Tr([html.Th(label, scope="col") for _, label in columns])
                ),
                html.Tbody([html.Tr([html.Td(empty_message, colSpan=max(1, len(columns)))])]),
            ],
            bordered=True,
            striped=True,
            hover=True,
            size="sm",
            className="mb-0 small",
        )

    capped_df = df.head(max_rows)
    shown_rows = len(capped_df)
    caption_text = (
        f"{caption} (Showing {shown_rows} of {total_rows} records)"
        if total_rows > shown_rows
        else f"{caption} ({total_rows} records)"
    )

    header = html.Thead(
        html.Tr([html.Th(label, scope="col") for _, label in columns]),
        className="table-light",
    )

    body_rows = []
    for _, row in capped_df.iterrows():
        cells = []
        for col_key, _ in columns:
            val = row.get(col_key) if hasattr(row, "get") else row[col_key]
            if col_key in fmt_map:
                display = fmt_map[col_key](val)
            elif pd.isna(val):
                display = "N/A"
            else:
                display = str(val)
            cells.append(html.Td(display))
        body_rows.append(html.Tr(cells))

    return dbc.Table(
        [
            html.Caption(caption_text, style={"captionSide": "top"}, className="fw-semibold small text-dark py-1"),
            header,
            html.Tbody(body_rows),
        ],
        bordered=True,
        striped=True,
        hover=True,
        size="sm",
        className="mb-0 small",
    )
