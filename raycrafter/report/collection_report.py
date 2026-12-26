"""The report's tile and card for the light delivered (#301): of the light the objective collects
from the object field, or of all that a light guide sends, the share that reaches the detector
(``core.collection``).

The card gives the share at each wavelength, with and without the glass and coating losses
behind the objective, where the rest of the light is lost, and what was assumed. A design whose
fields are beams has neither tile nor card.
"""

from __future__ import annotations

import html
import math

from raycrafter.core.collection import CollectionResult, range_text
from raycrafter.core.plot_geometry import percent_text
from raycrafter.report.figures import notes_html

TITLE = "Light delivered"


def uncertainty_text(result: CollectionResult) -> str:
    """The sampling uncertainty in percentage points, e.g. "±0.02 points"; "" if there is
    none."""
    if not math.isfinite(result.standard_error):
        return ""
    return f"±{100.0 * result.standard_error:.2f} points"


def delivered_text(result: CollectionResult) -> str:
    """The share delivered, e.g. "96.3%"; with the least and most it can be where how the
    coatings do at an angle matters (#540), e.g. "96.3% (94.8 to 97.7%)"."""
    text = percent_text(result.delivered)
    return f"{text} ({range_text(result)})" if result.range_matters else text


def headline_text(result: CollectionResult) -> str:
    """One line: "92.0% of the light Aperture Ø20 mm collects reaches the detector", or with a
    light guide "81.7% of the light the guide sends reaches the detector"."""
    return f"{delivered_text(result)} of {result.light_counted} reaches {result.target}"


def counted_text(result: CollectionResult) -> str:
    """What the shares are of, short, for a tile or the head of a column."""
    return "of the light the guide sends" if result.is_of_all_light else "of the light collected"


def losses_text(losses: dict[str, float]) -> str:
    """Where the light is lost, largest first, e.g. "DFM1 entrance port: 25.3%,
    beside the detector: 4.8%"; "none" if nothing is."""
    if not losses:
        return "none"
    return ", ".join(f"{place}: {percent_text(share)}" for place, share in losses.items())


def collection_tile(result: CollectionResult) -> tuple[str, str] | None:
    """The key number's (value, note) for the top of the page; None if it means nothing."""
    if result.unavailable_reason:
        return None
    note = f"{counted_text(result)}, onto {result.target}"
    if not result.transmission_included:
        note += " (glass and coating losses unknown)"
    if result.range_matters:
        note += f"; {range_text(result)} by how the coatings do at an angle, which is assumed"
    return percent_text(result.delivered), note


def collection_card(result: CollectionResult) -> dict | None:
    """The card, as keyword arguments of ``report_cards.card_html``; None if it means nothing
    (beams for fields)."""
    if result.unavailable_reason:
        return None
    rows = []
    for each in result.wavelengths:
        glass = "unknown" if math.isnan(each.transmission) else percent_text(each.transmission)
        rows.append(
            "<tr>"
            + "".join(
                f"<td>{html.escape(cell)}</td>"
                for cell in (
                    f"{each.wavelength_nm:g} nm",
                    percent_text(each.delivered),
                    percent_text(each.geometric),
                    glass,
                    losses_text(each.losses),
                )
            )
            + "</tr>"
        )
    head = "".join(
        f"<th>{html.escape(name)}</th>"
        for name in (
            "Wavelength",
            "Delivered",
            "Rims, apertures and detector only",
            "Glass and coatings" if result.is_of_all_light else "Glass and coatings behind",
            f"Where the rest is lost ({counted_text(result)})",
        )
    )
    table = (
        f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{"".join(rows)}</tbody></table>'
    )
    uncertainty = uncertainty_text(result)
    subtitle = html.escape(headline_text(result) + (f" ({uncertainty})" if uncertainty else ""))
    return dict(
        key="collection",
        title=TITLE,
        subtitle_html=subtitle,
        body=table + notes_html(result.notes),
        width_class="span-3",
    )
