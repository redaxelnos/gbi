"""Reusable visualization and layout accessibility helpers for Dash applications.

Implements WCAG 2.2 SC 1.1.1 (G95, G74, G92, Situation F), SC 1.3.1 (Info and Relationships),
SC 1.4.13 (SCR39), SC 4.1.2 (ARIA14, G108), and SC 4.1.3 (Status Messages) patterns consistently
for Dash visualizations using Techniques G115, G140, G141, C22, ARIA22, and ARIA19.
"""

from __future__ import annotations

from collections.abc import Callable, Iterable, Mapping, Sequence
from typing import Any

import dash_bootstrap_components as dbc
import pandas as pd
from dash import html


def decorative_icon(class_name: str) -> html.I:
    """Render a decorative Bootstrap icon hidden from assistive technology (WCAG 1.1.1 Situation F)."""
    return html.I(className=class_name, **{"aria-hidden": "true"})


def acronym_badge(acronym: str, tooltip_id: str, definition: str) -> html.Span:
    """Render a keyboard-focusable inline acronym with a WCAG 1.4.13 compliant dbc.Tooltip."""
    return html.Span(
        [
            html.Abbr(
                acronym,
                id=tooltip_id,
                tabIndex=0,
                className="text-decoration-underline",
                style={"textDecorationStyle": "dotted", "cursor": "help"},
                **{"data-a11y-tooltip-trigger": "true"},
            ),
            dbc.Tooltip(
                definition,
                target=tooltip_id,
                placement="top",
                trigger="hover focus",
                autohide=False,
            ),
        ]
    )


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
                html.Caption(
                    caption,
                    style={"captionSide": "top"},
                    className="fw-semibold small text-dark py-1",
                ),
                html.Thead(html.Tr([html.Th(label, scope="col") for _, label in columns])),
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
            html.Caption(
                caption_text,
                style={"captionSide": "top"},
                className="fw-semibold small text-dark py-1",
            ),
            header,
            html.Tbody(body_rows),
        ],
        bordered=True,
        striped=True,
        hover=True,
        size="sm",
        className="mb-0 small",
    )


_HEADING_COMPONENTS = {
    1: html.H1,
    2: html.H2,
    3: html.H3,
    4: html.H4,
    5: html.H5,
    6: html.H6,
}


def semantic_heading(
    children: Any,
    level: int,
    visual_level: int | None = None,
    class_name: str = "",
    **kwargs: Any,
):
    """Return a semantic Dash heading (html.H1..H6) with decoupled Bootstrap visual sizing."""
    if not isinstance(level, int) or level not in _HEADING_COMPONENTS:
        raise ValueError(f"Heading level must be an integer between 1 and 6, got {level!r}")

    classes = []
    if visual_level is not None:
        if not isinstance(visual_level, int) or visual_level not in _HEADING_COMPONENTS:
            raise ValueError(
                f"visual_level must be an integer between 1 and 6 or None, got {visual_level!r}"
            )
        classes.append(f"h{visual_level}")

    if class_name:
        classes.append(class_name.strip())

    combined_class = " ".join(c for c in classes if c)
    component_cls = _HEADING_COMPONENTS[level]
    if combined_class:
        return component_cls(children, className=combined_class, **kwargs)
    return component_cls(children, **kwargs)


def semantic_list(
    items: Iterable[Any],
    ordered: bool = False,
    class_name: str = "",
    item_class_name: str = "",
    **kwargs: Any,
):
    """Return a semantic Dash <ul> or <ol> wrapping each item in html.Li."""
    list_items = [
        html.Li(item, className=item_class_name) if item_class_name else html.Li(item)
        for item in items
    ]
    list_cls = html.Ol if ordered else html.Ul
    if class_name:
        return list_cls(list_items, className=class_name, **kwargs)
    return list_cls(list_items, **kwargs)


def live_region(
    region_id: str,
    politeness: str = "polite",
    initial_text: str = "",
    class_name: str = "visually-hidden",
    **kwargs: Any,
):
    """Return a persistent ARIA live-region container for Dash callback updates."""
    if politeness not in {"polite", "assertive"}:
        raise ValueError(f"politeness must be 'polite' or 'assertive', got {politeness!r}")

    role = "alert" if politeness == "assertive" else "status"
    props = {
        "id": region_id,
        "role": role,
        "aria-live": politeness,
        "aria-atomic": "true",
    }
    if class_name:
        props["className"] = class_name
    props.update(kwargs)
    return html.Div(initial_text, **props)
