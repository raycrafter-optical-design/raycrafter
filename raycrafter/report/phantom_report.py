"""The report's card and tile for a design with a tissue phantom (#332, #334, #335).

With a phantom the light delivered is the scattered light the objective collects, not the
ballistic rays of ``core.collection``: the card gives the phantom's specification, the share of
the emitted light at each place, and how much of what reaches the objective is ballistic.
"""

from __future__ import annotations

import html
import math

import numpy as np

from raycrafter import palette
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.plot_geometry import share_with_error_text as share_text
from raycrafter.core.scattered_collection import ScatteredCollection, compute_scattered_collection
from raycrafter.core.state import OpticalState
from raycrafter.report.figures import figure_to_inline_svg, new_axes

TITLE = "Tissue phantom light"
NO_BALLISTIC_NOTE = "Ballistic rays only (no scattering) are drawn in the ray diagram"


def phantom_result(state: OpticalState) -> ScatteredCollection | None:
    """The phantom's light through the design, None if it has no phantom. Check ``usable``
    before drawing it: the design may not be able to follow it (``unavailable_reason``)."""
    if state.tissue_phantom is None:
        return None
    phantom, emitter = design_phantom(state)
    return compute_scattered_collection(state, phantom, emitter)


def usable(result: ScatteredCollection | None) -> bool:
    """Whether there is phantom light to show."""
    return result is not None and not result.unavailable_reason and bool(result.depths)


def unavailable_card(result: ScatteredCollection) -> dict:
    """The card saying why the phantom's light cannot be followed, so the report does not show
    the ballistic light without a word about the phantom."""
    reason = result.unavailable_reason or "no depth to follow"
    return {
        "key": "phantom",
        "title": TITLE,
        "subtitle_html": html.escape(result.phantom.name),
        "body": f"<p>The phantom's light cannot be followed: {html.escape(reason)}. "
        "The other cards show the ballistic light only.</p>",
        "width_class": "span-6",
        "with_help": False,
    }


def phantom_tile(result: ScatteredCollection) -> tuple[str, str]:
    """The headline (value, note): the share of the light the objective collects that reaches
    the detector (or image plane)."""
    last = result.depths[0].places[-1]
    ballistic = result.depths[0].escape.get("ballistic_of_oba", math.nan)
    note = (
        f"of the light collected, onto the {last.place} "
        f"({percent_text(last.fraction_of_emitted)} of emitted)"
    )
    if math.isfinite(ballistic):
        note += f"; {percent_text(ballistic)} of that collected is ballistic"
    return percent_text(last.fraction_of_oba), note


def _number_text(value: float) -> str:
    return f"{value:.1f}" if math.isfinite(value) else "-"


def phantom_card(result: ScatteredCollection) -> dict:
    """The card, as keyword arguments of ``html_report.card_html``."""
    phantom, depth = result.phantom, result.depths[0]
    rows = [
        ("Scattering length", f"{phantom.scattering_length_um:g} µm"),
        ("Anisotropy g", f"{phantom.anisotropy_g:g}"),
        ("Refractive index", f"{phantom.refractive_index:g}"),
        ("Box", " × ".join(f"{size:g}" for size in phantom.box_mm) + " mm"),
        ("Wavelength", f"{phantom.wavelength_nm:g} nm"),
        ("Mean scatters per escaped photon", _number_text(depth.escape["mean_scatter_count"])),
        (
            "Ballistic, of the light collected",
            share_text(
                depth.escape["ballistic_of_oba"],
                depth.escape.get("ballistic_of_oba_standard_error", math.nan),
            ),
        ),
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
    body = "".join(
        f'<tr><th style="text-align:left">{label}</th><td>{value}</td></tr>'
        for label, value in rows
    )
    notes = "".join(f"<li>{html.escape(note)}</li>" for note in result.notes)
    return {
        "key": "phantom",
        "title": TITLE,
        "subtitle_html": html.escape(phantom.name),
        "body": f"<table>{body}</table><ul>{notes}</ul>",
        "width_class": "span-6",
        "with_help": False,
    }


KIND_COLOURS = {"ballistic": palette.IMAGE, "scattered": palette.TISSUE}
MARGINS = dict(left=0.09, right=0.98, top=0.95, bottom=0.2)


def _legend(axes) -> None:
    axes.legend(frameon=False, fontsize=8.5)


def loss_figure(result: ScatteredCollection) -> str:
    """Photon loss through the system: of the photons at the objective's back aperture, the
    share still going at each place behind it, all of them, ballistic and scattered."""
    depth = result.depths[0]
    names = [
        place.place.split(" (")[0].replace("objective back aperture", "objective back")
        for place in depth.places
    ]
    figure, axes = new_axes((7.0, 3.6), MARGINS, "", "still going (% of collected)")
    first = next((i for i, name in enumerate(names) if "objective back" in name), 0)
    x = np.arange(len(names))[first:]
    axes.plot(
        x,
        [100 * place.fraction_of_oba for place in depth.places][first:],
        "o-",
        color="#444444",
        linewidth=2.0,
        label="all collected",
    )
    for name, kind in depth.by_kind.items():
        values = 100.0 * np.array(kind.survival)[first:]
        axes.plot(x, values, "o--", color=KIND_COLOURS[name], label=name)
    axes.set_xticks(x)
    axes.set_xticklabels(names[first:], rotation=30, ha="right", fontsize=8)
    axes.set_ylim(0, 105)
    _legend(axes)
    return figure_to_inline_svg(figure)


def focus_figure(result: ScatteredCollection) -> str:
    """Blur against the plane's offset from the image plane: where each kind focuses. Solid:
    RMS radius of the photons' distance from the ideal image of their own emission point;
    dashed: the radius holding half of them (EE50). The dotted line is the kind's best focus."""
    figure, axes = new_axes(
        (7.0, 3.6), MARGINS, "plane offset from the image plane (mm)", "blur radius (µm)"
    )
    kinds = {name: kind for name, kind in result.depths[0].by_kind.items() if kind.rms_um.size}
    for name, kind in kinds.items():
        colour = KIND_COLOURS[name]
        label = f"{name}: best at {kind.best_focus_mm:+.2f} mm ({kind.best_basis})"
        axes.plot(kind.defocus_mm, kind.rms_um, color=colour, label=label)
        axes.plot(kind.defocus_mm, kind.ee50_um, color=colour, linestyle="--", linewidth=1.0)
        if math.isfinite(kind.best_focus_mm):
            axes.axvline(kind.best_focus_mm, color=colour, linestyle=":")
    axes.axvline(0.0, color=palette.AXIS_LINE, linewidth=0.8)
    axes.plot([], [], color="#444444", label="RMS radius")
    axes.plot([], [], color="#444444", linestyle="--", linewidth=1.0, label="EE50 radius")
    if kinds:
        span = min(kind.defocus_mm.max() for kind in kinds.values())
        axes.set_xlim(-span, span)
        axes.set_yscale("log")  # the kinds' blurs differ by orders of magnitude
        smallest = min(max(kind.ee50_um.min(), 0.1) for kind in kinds.values())
        largest = max(kind.rms_um.max() for kind in kinds.values())
        axes.set_ylim(0.5 * smallest, min(largest, 1000.0 * smallest))
    _legend(axes)
    return figure_to_inline_svg(figure)


def radius_figure(result: ScatteredCollection) -> str:
    """How far each kind lands from the ideal image of its own emission point, on the image
    plane: share of its photons by distance."""
    figure, axes = new_axes(
        (7.0, 3.6),
        MARGINS,
        "distance from the ideal image of its emission point (mm, log scale)",
        "share of its photons per bin (%)",
    )
    for name, kind in result.depths[0].by_kind.items():
        if kind.radius_share.size:
            edges = kind.radius_edges_mm
            # the geometric middle of each bin; the first (0 to edges[1]) is drawn as the next one down
            centres = np.sqrt(edges[1:-1] * edges[2:])
            centres = np.concatenate([[edges[1] ** 2 / centres[0]], centres])
            axes.plot(centres, 100.0 * kind.radius_share, color=KIND_COLOURS[name], label=name)
    axes.set_xscale("log")
    axes.set_ylim(bottom=0)
    _legend(axes)
    return figure_to_inline_svg(figure)


def comparison_cards(result: ScatteredCollection) -> list[dict]:
    """Photon loss through the system, the focus of each kind, and where each lands (#336)."""
    kinds = result.depths[0].by_kind
    if not kinds or not any(kind.survival for kind in kinds.values()):
        return []
    scattered, ballistic = kinds["scattered"], kinds["ballistic"]
    shift = (
        "blur about the ideal image of each photon's own emission point, fitted on the ballistic "
        "photons (the emitter's size does not count); "
    )
    if math.isfinite(ballistic.best_focus_mm) and math.isfinite(scattered.best_focus_mm):
        shift += (
            f"best focus: ballistic at {ballistic.best_focus_mm:+.1f} mm ({ballistic.best_basis}), "
            f"scattered at {scattered.best_focus_mm:+.1f} mm ({scattered.best_basis}); "
            "behind the image plane is positive"
        )
    else:
        shift += "no clear best focus within the planes tried"
    notes = " ".join(kind.focus_note + "." for kind in (ballistic, scattered) if kind.focus_note)
    shift = f"{shift}. {notes}".strip() if notes else shift
    specs = [
        (
            "phantom-loss",
            "Photon loss through the system",
            "of the photons the objective collects, from its back aperture on",
            loss_figure(result),
            "span-3",
        ),
        ("phantom-focus", "Ballistic and scattered focus", shift, focus_figure(result), "span-3"),
        (
            "phantom-radius",
            "Where they land",
            "distance from the ideal image of each photon's emission point, at the image plane",
            radius_figure(result),
            "span-3",
        ),
    ]
    return [
        {
            "key": key,
            "title": title,
            "subtitle_html": html.escape(sub),
            "body": body,
            "width_class": width,
            "with_help": False,
        }
        for key, title, sub, body, width in specs
    ]
