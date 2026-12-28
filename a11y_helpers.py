"""Dash accessibility helpers for semantic headings, lists, and ARIA live regions.

Implements WCAG 2.2 SC 1.3.1 (Info and Relationships) and SC 4.1.3 (Status Messages)
using Techniques G115, G140, G141, C22, ARIA22, and ARIA19.
"""

from __future__ import annotations

from typing import Any, Iterable, Optional

from dash import html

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
    visual_level: Optional[int] = None,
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
