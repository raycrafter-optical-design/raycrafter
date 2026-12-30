"""The report's card and tile for a design with a tissue phantom (#332, #334, #335).

With a phantom the light delivered is the scattered light the objective collects, not the
ballistic rays of ``core.collection``: the card gives the phantom's specification, the share of
the emitted light at each place, and how much of what reaches the objective is ballistic.
"""

from __future__ import annotations

import html
import math
import re

import numpy as np
from matplotlib import colormaps
from matplotlib.colors import LogNorm

from raycrafter import palette
from raycrafter.core.availability import NOT_FOR_AFOCAL_PHANTOM
from raycrafter.core.collection import RANGE_SHOWN
from raycrafter.core.detector_parts import housing_text, part_of
from raycrafter.core.footprint_diagram import footprint_surfaces
from raycrafter.core.phantom_footprint import (
    density_image,
    phantom_on_surface,
    view_half_width_mm,
)
from raycrafter.core.phantom_settings import design_phantom
from raycrafter.core.plot_geometry import detector_outline, percent_text
from raycrafter.core.plot_geometry import share_with_error_text as share_text
from raycrafter.core.scattered_collection import (
    OFA,
    ScatteredCollection,
    compute_scattered_collection,
)
from raycrafter.core.scattered_paths import ScatteredPaths, compute_scattered_paths
from raycrafter.core.state import OpticalState
from raycrafter.report.figures import (
    SQUARE_FIGURE_SIZE,
    SQUARE_MARGINS,
    figure_to_inline_svg,
    new_axes,
    notes_html,
)

TITLE = "Tissue phantom light"


def phantom_result(state: OpticalState) -> ScatteredCollection | None:
    """The phantom's light through the design, None if it has no phantom. Check ``usable``
    before drawing it: the design may not be able to follow it (``unavailable_reason``)."""
    if state.tissue_phantom is None:
        return None
    phantom, emitter = design_phantom(state)
    return compute_scattered_collection(state, phantom, emitter)


def scattered_light_paths(state: OpticalState) -> ScatteredPaths | None:
    """Where the phantom's light goes through the design, for the ray diagram (the same band
    and sample rays as the window draws); None without a phantom, or if the design cannot show
    it (``ScatteredPaths.unavailable_reason``)."""
    if state.tissue_phantom is None:
        return None
    phantom, emitter = design_phantom(state)
    paths = compute_scattered_paths(state, phantom, emitter)
    return None if paths.unavailable_reason else paths


# What an afocal design imaging a phantom leaves out (#335): the cards of the analyses that judge
# an image (``availability.NOT_FOR_AFOCAL_PHANTOM``, which the window greys out too, #348; the
# spot diagram's card is "spot"), the light delivered of the ballistic rays and their detector
# card (the phantom's cards have the light), and the focus comparisons.
CARD_KEYS = {"spot_diagram": "spot", "field_curvature": "field"}  # where not the plot's name
AFOCAL_LEFT_OUT = (
    *(CARD_KEYS.get(kind, kind) for kind in NOT_FOR_AFOCAL_PHANTOM),
    "collection",
    "detector",
    "phantom-focus",
    "phantom-radius",
)
AFOCAL_NOTE = (
    "The output is collimated and the design images a tissue phantom, so this page shows "
    "where the phantom's light goes, not an image: the light lost through the system, the "
    "scattered light on the detector, the angle leaving the objective and how much is "
    "ballistic. Spot, focus, Strehl ratio, wavefront and MTF plots are left out because a "
    "parallel beam has no image to judge."
)


COLLECTED_NOTE = (
    "This design brings a tissue phantom's light onto a detector, so this page shows where that light "
    "goes. Spot, focus, wavefront and MTF plots are left out: they say nothing of how much light "
    "arrives. They are in RayCrafter's window."
)


def without_left_out_cards(cards: list[str]) -> list[str]:
    """The cards (HTML) of the page of a phantom's light onto a detector: those not in
    ``AFOCAL_LEFT_OUT``."""
    kept = []
    for card in cards:
        key = re.search(r'data-card="([^"]+)"', card)
        if key is None or key.group(1) not in AFOCAL_LEFT_OUT:
            kept.append(card)
    return kept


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
        "The other cards show the unscattered rays only.</p>",
        "width_class": "span-6",
        "with_help": False,
    }


def phantom_tile(result: ScatteredCollection) -> tuple[str, str]:
    """The headline (value, note): the share of the light the objective collects that reaches
    the detector (or image plane)."""
    last = result.depths[0].places[-1]
    ballistic = result.depths[0].escape.get("ballistic_of_oba", math.nan)
    known = math.isfinite(last.with_losses.of_emitted)
    of_emitted = last.with_losses.of_emitted if known else last.fraction_of_emitted
    losses = "less glass and coating losses" if known else "glass and coating losses unknown"
    note = (
        f"of the light collected, onto the {last.place}, {losses} "
        f"({percent_text(of_emitted)} of emitted)"
    )
    if math.isfinite(ballistic):
        note += f"; {percent_text(ballistic)} of that collected is ballistic"
    return percent_text(result.depths[0].last_share), note


def _number_text(value: float) -> str:
    return f"{value:.1f}" if math.isfinite(value) else "-"


def _length_text(length_um: float) -> str:
    return "none" if math.isinf(length_um) else f"{length_um:g} µm"


def emitter_text(emitter) -> str:
    """The emitter in words: its shape and size, thickness and the depth of its top face."""
    if emitter.shape == "disc":
        size = f"disc of radius {emitter.radius_um:g} µm"
    elif emitter.shape == "box":
        size = f"box {emitter.size_x_um:g} × {emitter.size_y_um:g} µm"
    else:
        size = "pencil beam on the axis"
    return f"{size}, {emitter.thickness_um:g} µm thick, {emitter.depth_um:g} µm deep"


def phantom_card(result: ScatteredCollection) -> dict:
    """The card, as keyword arguments of ``report_cards.card_html``."""
    phantom, depth = result.phantom, result.depths[0]
    rows = [
        ("Scattering length", f"{phantom.scattering_length_um:g} µm"),
        ("Anisotropy g", f"{phantom.anisotropy_g:g}"),
        ("Refractive index", f"{phantom.refractive_index:g}"),
        ("Box", " × ".join(f"{size:g}" for size in phantom.box_mm) + " mm"),
        ("Absorption length", _length_text(phantom.absorption_length_um)),
        ("Wavelength", f"{phantom.wavelength_nm:g} nm"),
        ("Emitter", emitter_text(result.emitter)),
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
        if place.place == OFA:  # a share of the light collected means nothing in front of the OBA
            rows.append(
                (
                    "Enter the objective (OFA), of emitted",
                    share_text(place.fraction_of_emitted, place.standard_error_of_emitted),
                )
            )
            continue
        rows.append(
            (
                f"Reach {html.escape(place.place)}, of emitted / of collected",
                f"{share_text(place.fraction_of_emitted, place.standard_error_of_emitted)} / "
                f"{share_text(place.fraction_of_oba, place.standard_error_of_oba)}",
            )
        )
    last, at_last = depth.places[-1], ballistic_share_at(result)
    flux = last.with_losses
    if math.isfinite(flux.of_oba):
        low, high = flux.range_of_oba
        spread = (
            f" ({percent_text(low)} to {percent_text(high)})" if high - low >= RANGE_SHOWN else ""
        )
        rows.append(
            (
                f"Reach {html.escape(last.place)}, less glass and coating losses behind the "
                "objective, of emitted / of collected",
                f"{share_text(flux.of_emitted, flux.standard_error_of_emitted)} / "
                f"{share_text(flux.of_oba, flux.standard_error_of_oba)}{spread}",
            )
        )
    rows.append(
        (
            f"Ballistic, of the light reaching the {html.escape(last.place)}",
            percent_text(at_last) if math.isfinite(at_last) else "-",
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


def ballistic_share_at(result: ScatteredCollection, position: int = -1) -> float:
    """The share of the light reaching the place (default the last: the detector, or the image
    plane) that never scattered; NaN with none there."""
    depth = result.depths[0]
    place = depth.places[position]
    ballistic = depth.by_kind.get("ballistic")
    if ballistic is None or not ballistic.survival or not place.fraction_of_oba > 0.0:
        return math.nan
    return ballistic.share_of_oba * ballistic.survival[position] / place.fraction_of_oba


def angle_figure(result: ScatteredCollection) -> str:
    """The angle to the axis at which each kind leaves the objective: share of its photons by
    angle."""
    figure, axes = new_axes(
        (7.0, 3.6),
        MARGINS,
        "angle to the axis leaving the objective (°)",
        "share of its photons per bin (%)",
    )
    for name, kind in result.depths[0].by_kind.items():
        if kind.angle_share.size:
            edges = kind.angle_edges_deg
            axes.plot(
                0.5 * (edges[1:] + edges[:-1]),
                100.0 * kind.angle_share,
                color=KIND_COLOURS[name],
                label=name,
            )
    axes.set_ylim(bottom=0)
    _legend(axes)
    return figure_to_inline_svg(figure)


DENSITY_DECADES = 3.0  # of density shown below the densest bin, as the window's image


def detector_notes_html(state: OpticalState | None) -> str:
    """What to know of a named detector (``detector_parts``), under its card's plot; "" for any
    other."""
    part = None if state is None else part_of(state.detector)
    return "" if part is None else notes_html([housing_text(part), *part.notes])


def detector_density(state: OpticalState, result: ScatteredCollection) -> tuple[str, str] | None:
    """The phantom's photons on the image plane as a density image on a log colour scale (as
    the window's Detector tab), the detector's outline over it: the figure, and a subtitle
    saying the share on the detector and how much of it is ballistic. None if the design cannot
    follow the photons there."""
    on_plane = phantom_on_surface(
        state, result.phantom, result.emitter, footprint_surfaces(state)[-1]
    )
    if on_plane.unavailable_reason or not on_plane.x_mm.size:
        return None
    detector = state.detector
    reach = (
        max(detector.half_width_mm, detector.half_height_mm)
        if detector is not None
        else on_plane.radius_mm
    )
    half_width = view_half_width_mm(reach, on_plane.x_mm, on_plane.y_mm)
    image = density_image(on_plane.x_mm, on_plane.y_mm, on_plane.photons, half_width)
    shares = image.shares.T  # [y bin, x bin]: rows run up the picture
    lit = shares[shares > 0]
    colours = colormaps["inferno_r"].with_extremes(bad=(0.0, 0.0, 0.0, 0.0))  # faint: paper
    figure, axes = new_axes(SQUARE_FIGURE_SIZE, SQUARE_MARGINS, "x (mm)", "y (mm)")
    axes.set_aspect("equal", adjustable="box")
    axes.grid(False)  # its lines would cross the picture
    axes.imshow(
        np.ma.masked_equal(shares, 0.0),
        origin="lower",
        extent=(-half_width, half_width, -half_width, half_width),
        cmap=colours,
        norm=LogNorm(vmin=lit.max() * 10.0**-DENSITY_DECADES, vmax=lit.max()),
        interpolation="nearest",
    )
    if detector is not None:
        x, y = detector_outline(detector)
        axes.plot(x, y, color="#ffffff", linewidth=3.4, alpha=0.7)  # pale band under the line
        axes.plot(x, y, color=palette.DETECTOR, linewidth=1.8)
    elif on_plane.radius_mm:
        angle = np.linspace(0.0, 2.0 * np.pi, 120)
        axes.plot(on_plane.radius_mm * np.cos(angle), on_plane.radius_mm * np.sin(angle),
                  color=palette.DETECTOR, linewidth=1.8)  # fmt: skip
    axes.set_xlim(-half_width, half_width)
    axes.set_ylim(-half_width, half_width)
    where = "the detector" if detector is not None else "the image plane"
    subtitle = f"{share_text(on_plane.fraction_delivered)} of emitted photons reach {where}"
    ballistic = ballistic_share_at(result)
    if math.isfinite(ballistic):
        subtitle += f", {percent_text(ballistic)} of them ballistic"
    return figure_to_inline_svg(figure), subtitle + "; log colour scale"


def _both_foci_text(kind) -> str:
    """The kind's best focus by the RMS and by the EE50 radius: for scattered light they can
    differ (a broad halo pulls the RMS), and which matters depends on the detector, so both are
    given and none is chosen."""
    by_rms = f"{kind.best_defocus_mm:+.1f} mm (RMS)" if math.isfinite(kind.best_defocus_mm) else ""
    by_ee50 = (
        f"{kind.best_ee50_defocus_mm:+.1f} mm (EE50)"
        if math.isfinite(kind.best_ee50_defocus_mm)
        else ""
    )
    return " / ".join(text for text in (by_rms, by_ee50) if text) or "no clear best"


def comparison_cards(
    result: ScatteredCollection, state: OpticalState | None = None, afocal: bool = False
) -> list[dict]:
    """Photon loss through the system, the angle leaving the objective, the focus of each kind,
    where each lands, and (given the design's ``state``) the scattered light on the detector
    (#336). They share the Monte Carlo the other phantom cards use. An ``afocal`` design has
    no image to focus: only the loss, the angle and the light on the detector (#335)."""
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
            f"scattered at {_both_foci_text(scattered)}; behind the image plane is positive"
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
        (
            "phantom-angle",
            "Angle leaving the objective",
            "angle to the axis after the objective's last surface, of the photons it collects",
            angle_figure(result),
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
    density = None if state is None else detector_density(state, result)
    if density is not None:
        where = "detector" if state is not None and state.detector is not None else "image plane"
        specs.insert(
            0,
            (
                "phantom-detector",
                f"Scattered light on the {where}",
                density[1],
                density[0] + detector_notes_html(state),
                "span-3",
            ),
        )
    if afocal:
        specs = [spec for spec in specs if spec[0] not in ("phantom-focus", "phantom-radius")]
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
