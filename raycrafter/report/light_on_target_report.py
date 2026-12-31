"""The report's tile and card for a beam's light on the detector or the image plane (#592,
``core.light_on_target``): for each field the share that lands, the three shares it is the product of,
and where the rest of the rays end. Object points and a light guide have ``collection_report``."""

from __future__ import annotations

import html
import math

from raycrafter.core.light_on_target import (
    LightOnTarget,
    compute_light_on_target,
    says_something,
    share_text,
    title_text,
)
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.source_power import power_text
from raycrafter.core.state import OpticalState
from raycrafter.lenscatalog.catalog import LensCatalog
from raycrafter.report.collection_report import losses_text
from raycrafter.report.figures import notes_html
from raycrafter.report.scan_fields import field_label


def lights_on_target(
    state: OpticalState, catalog: LensCatalog | None = None
) -> list[LightOnTarget]:
    """Each field's light on the target; empty where it says nothing (``says_something``)."""
    if not says_something(state):
        return []
    return [compute_light_on_target(state, number, catalog) for number in range(len(state.fields))]


def target_tile(light: LightOnTarget) -> tuple[str, str, str]:
    """The key number's title, value and note for the top of the page."""
    sent_in = "the light sent in"
    if light.power_mw is not None and light.source_power_mw is not None:
        sent_in = f"{power_text(light.source_power_mw)}: {power_text(light.power_mw)}"
    parts = "rims and apertures, glass and coatings"
    if light.follows_polarisation:
        parts += ", polarisation"
    return (
        title_text(light),
        share_text(light.share),
        f"of {sent_in}, after {parts}",
    )


def _row(state: OpticalState, light: LightOnTarget) -> list[str]:
    """One field's row of the table."""
    glass = "unknown" if math.isnan(light.glass) else percent_text(light.glass)
    lands = percent_text(light.share)
    if light.power_mw is not None:
        lands += f" ({power_text(light.power_mw)})"
    return [
        f"{field_label(state, light.field_index)}, {light.wavelength_nm:g} nm",
        lands,
        percent_text(light.arrives),
        glass if light.arrives > 0.0 else "-",
        percent_text(light.polarisation),
        losses_text(dict(light.lost)),
    ]


def target_card(state: OpticalState, lights: list[LightOnTarget]) -> dict | None:
    """The card, as keyword arguments of ``report_cards.card_html``; None with no light to give."""
    if not lights:
        return None
    heads = (
        "Field",
        "Lands",
        "Rays that reach it",
        "Glass and coatings",
        "Left by polarisation",
        "Where the other rays end",
    )
    head = "".join(f"<th>{name}</th>" for name in heads)
    rows = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in _row(state, light)) + "</tr>"
        for light in lights
    )
    table = f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{rows}</tbody></table>'
    subtitle = f"Share of the light sent in that lands on {lights[0].target}"
    source_mw = lights[0].source_power_mw
    if source_mw is not None:
        subtitle += f", with {power_text(source_mw)} in each beam"
    return dict(
        key="target",
        title=f"Light on {lights[0].target}",
        subtitle_html=html.escape(subtitle),
        body=table
        + notes_html(list(dict.fromkeys(note for each in lights for note in each.notes))),
        width_class="span-6",
    )
