"""The report's card and tile for a design with a tissue phantom (#332, #334, #335).

With a phantom the light delivered is the scattered light the objective collects, not the
ballistic rays of ``core.collection``: the card gives the phantom's specification, the share of
the emitted light at each place, and how much of what reaches the objective is ballistic.
"""

from __future__ import annotations

import html
import math

from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.scattered_collection import ScatteredCollection, compute_scattered_collection
from raycrafter.core.state import OpticalState

TITLE = "Tissue phantom light"
NO_BALLISTIC_NOTE = "Ballistic rays only (no scattering) are drawn in the ray diagram"


def share_text(fraction: float, standard_error: float = math.nan) -> str:
    """A share in percent, with its standard error if known; "-" for none."""
    if not math.isfinite(fraction):
        return "-"
    text = percent_text(fraction)
    if math.isfinite(standard_error) and standard_error > 0.0:
        text += f" ± {100.0 * standard_error:.2g}"
    return text


def phantom_result(state: OpticalState) -> ScatteredCollection | None:
    """The phantom's light through the design, None if it has no phantom or it cannot be
    followed."""
    if state.tissue_phantom is None:
        return None
    phantom, emitter = design_phantom(state)
    result = compute_scattered_collection(state, phantom, emitter)
    return None if result.unavailable_reason or not result.depths else result


def phantom_tile(result: ScatteredCollection) -> tuple[str, str]:
    """The headline (value, note): the share of the light the objective collects that reaches
    the detector (or image plane)."""
    last = result.depths[0].places[-1]
    ballistic = result.depths[0].escape.get("ballistic_of_oba", math.nan)
    note = f"of the light collected, onto the {last.place}"
    if math.isfinite(ballistic):
        note += f"; {percent_text(ballistic)} of that collected is ballistic"
    return percent_text(last.fraction_of_oba), note


def phantom_card(result: ScatteredCollection) -> dict:
    """The card, as keyword arguments of ``html_report.card_html``."""
    phantom, depth = result.phantom, result.depths[0]
    rows = [
        ("Scattering length", f"{phantom.scattering_length_um:g} µm"),
        ("Anisotropy g", f"{phantom.anisotropy_g:g}"),
        ("Refractive index", f"{phantom.refractive_index:g}"),
        ("Box", " × ".join(f"{size:g}" for size in phantom.box_mm) + " mm"),
        ("Wavelength", f"{phantom.wavelength_nm:g} nm"),
        ("Mean scatters per escaped photon", f"{depth.escape['mean_scatter_count']:.1f}"),
        ("Ballistic, of the light collected", share_text(depth.escape["ballistic_of_oba"])),
        ("Leave the tissue top, of emitted", share_text(depth.escape["escaped_top"])),
    ]
    for place in depth.places:
        rows.append(
            (
                f"Reach {html.escape(place.place)}, of emitted / of collected",
                f"{share_text(place.fraction_of_emitted, place.standard_error_of_emitted)} / "
                f"{share_text(place.fraction_of_oba, place.standard_error_of_oba)}",
            )
        )
    body = "".join(f"<tr><th>{label}</th><td>{value}</td></tr>" for label, value in rows)
    notes = "".join(f"<li>{html.escape(note)}</li>" for note in result.notes)
    return {
        "key": "phantom",
        "title": TITLE,
        "subtitle_html": html.escape(phantom.name),
        "body": f"<table>{body}</table><ul>{notes}</ul>",
        "width_class": "span-6",
        "with_help": False,
    }
