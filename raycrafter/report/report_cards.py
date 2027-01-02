"""The building blocks of the HTML report's page: a card, an analysis card, a summary tile, and
the cards and descriptions that ``html_report.build_report_html`` puts together.
"""

from __future__ import annotations

import html
from collections.abc import Callable, Sequence
from typing import Any

from matplotlib.figure import Figure

from raycrafter.core.analysis import DetectorLight, StopSetValues
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.beam_crossing import BeamCrossingResult
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.element_drawing import black_box_side_text, objective_side_text
from raycrafter.core.field_names import field_name
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult, RmsVsFieldResult
from raycrafter.core.focal_rays import compute_focal_rays
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.footprint_diagram import headline_text
from raycrafter.core.light_guide_image import CoreImage
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    back_aperture_text,
    colour_spot_text,
    distortion_current_value,
    distortion_title,
    field_of_view_text,
    field_position_text,
    focal_shift_text,
    power_text,
    psf_text,
    unaimable_sweep_text,
    vignetting_notes,
    vignetting_text,
)
from raycrafter.core.scan_map import compute_scan_map_both_ways, scan_map_reason
from raycrafter.core.scanners import has_scanners
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
    PlacedLens,
)
from raycrafter.core.two_photon import fill_text, light_text, missing_text, spot_text
from raycrafter.core.vignetting import VignettingResult
from raycrafter.report import (
    chart_specs,
    figures,
    footprint_figures,
    two_photon_images_report,
)
from raycrafter.report.crossing_report import crossing_body
from raycrafter.report.phantom_report import detector_notes_html
from raycrafter.report.polychromatic_figures import (
    draw_colour_mtf,
    draw_colour_spot,
    draw_focal_shift,
)
from raycrafter.report.scan_fields import (
    beam_groups,
    extreme_shares_html,
    field_label,
    label_with_position,
    scan_summary_text,
    swept_beam_text,
    swung_text,
    with_labels,
)
from raycrafter.report.scan_map_report import marks_text, scan_map_html
from raycrafter.report.two_photon_figures import draw_two_photon_scan, draw_two_photon_spot
from raycrafter.report.wavefront_figures import (
    draw_light_sheet,
    draw_psf,
    draw_wavefront_vs_field,
)

FOCAL_RAYS_SIZE = (9.6, 3.9)  # inches: low and wide, as its card beside the through-focus plot


def with_orientation(state: OpticalState, subtitle_html: str) -> str:
    """A card's subtitle with, after it, the sentence about a mirrored image if the folds of
    the design make it so (``fold_path.image_orientation_text``)."""
    note = image_orientation_text(state)
    return f"{subtitle_html} &middot; {html.escape(note)}" if note else subtitle_html


def card_html(
    key: str, title: str, subtitle_html: str, body: str, width_class: str, with_help: bool = True
) -> str:
    """One card: a heading, a one-line subtitle, the "?" button (optional) and the body (the
    plot, as inline SVG, or the 3D view)."""
    help_button = ""
    if with_help:
        help_button = (
            f'<button class="help" data-key="{key}" '
            f'aria-label="What does the {html.escape(title)} show?">?</button>'
        )
    return (
        f'<section class="card {width_class}" data-card="{key}" id="card-{key}">'
        f'<div class="card-head"><div><h2>{html.escape(title)}</h2>'
        f'<p class="sub">{subtitle_html}</p></div>'
        f"{help_button}</div>{body}</section>"
    )


def analysis_card_html(
    key: str,
    title: str,
    unavailable_reason: str,
    subtitle_html: str,
    draw_body: Callable[[], str],
    width_class: str,
) -> str:
    """The card of an analysis (see ``card_html``). Where it means nothing for the design
    (``unavailable_reason``, see ``core.availability``) there is no card, and no word of it:
    "" (Rob, 261206)."""
    if unavailable_reason:
        return ""
    return card_html(key, title, subtitle_html, draw_body(), width_class)


def wavefront_cards(model: OpticalModel, psf, sweep) -> list[str]:
    """The cards of the point spread function and of the Strehl ratio across the field (the
    results, ``model.compute_psf()`` and ``model.compute_wavefront_vs_field()``)."""
    against = " &middot; against a plane wave" if sweep.collimated else ""
    sheet = model.compute_light_sheet()
    if sheet.unavailable_reason:
        psf_card = analysis_card_html(
            "psf",
            "Point spread function",
            psf.unavailable_reason,
            with_orientation(model.state, html.escape(psf_text(psf)).replace("   ", " &middot; ")),
            lambda: figures.figure_to_inline_svg(draw_psf(psf)) + figures.notes_html(psf.notes),
            "span-3",
        )
    else:  # a line focus: the light sheet's thickness in the PSF's place, as in the window
        psf_card = analysis_card_html(
            "psf",
            "Light sheet",
            "",
            html.escape(with_labels(model.state, sheet.summary_text())),
            lambda: figures.figure_to_inline_svg(draw_light_sheet(sheet)),
            "span-3",
        )
    return [
        psf_card,
        analysis_card_html(
            "wavefront_vs_field",
            "Strehl ratio and wavefront error against field angle",
            sweep.unavailable_reason,
            f"{html.escape(swung_text(model.state, sweep.field_index))}{against}",
            lambda: (
                chart_specs.wavefront_vs_field_html(sweep, lambda: draw_wavefront_vs_field(sweep))
                + figures.notes_html(sweep.notes)
            ),
            "span-3",
        ),
        scan_map_card(model),
    ]


def scan_map_card(model: OpticalModel) -> str:
    """The map of the Strehl ratio and wavefront error over a scan (#645); "" unless the design
    scans in two directions."""
    if scan_map_reason(model.evaluated_state()):
        return ""
    result, other = compute_scan_map_both_ways(model.state)
    shown = [each for each in (result, other) if each and not each.unavailable_reason]
    marks = max((marks_text(each) for each in shown), key=len, default="")
    return analysis_card_html(
        "scan_map",
        "Quality over the scan",
        result.unavailable_reason,
        " &middot; ".join(html.escape(each) for each in ("The whole scan", marks) if each),
        lambda: scan_map_html(result, other),
        "span-6",
    )


def two_photon_cards(model: OpticalModel, late: bool = False) -> list[str]:
    """The cards of the two-photon spot, of its size across the scan (#595) and of simulated images over
    it (#649): none for light of too short a wavelength, or with no focus; the second only for a
    design with light at several angles, as it takes a few seconds, and the third for one that
    scans in two directions. ``late``: the third is worked out later (``late_panel``)."""
    spot = model.compute_two_photon_spot()
    if spot.unavailable_reason:
        return []
    words = [spot_text(spot), light_text(spot), fill_text(spot), spot.included]
    cards = [
        analysis_card_html(
            "two_photon",
            "Two-photon spot",
            "",
            " &middot; ".join(html.escape(each) for each in words),
            lambda: (
                figures.figure_to_inline_svg(draw_two_photon_spot(spot))
                + figures.notes_html(spot.notes)
            ),
            "span-3",
        )
    ]
    if len(model.state.fields) > 1 or has_scanners(model.state):
        scan = model.compute_two_photon_scan()
        swung = swung_text(model.state, scan.field_index)
        cards.append(
            analysis_card_html(
                "two_photon_scan",
                "Two-photon spot across the scan",
                scan.unavailable_reason,
                html.escape(". ".join(filter(None, [swung, missing_text(scan)]))),
                lambda: figures.figure_to_inline_svg(draw_two_photon_scan(scan)),
                "span-3",
            )
        )
    key = two_photon_images_report.late_key(model)
    if key:
        cards.append(
            card_html(
                two_photon_images_report.CARD_KEY,
                two_photon_images_report.TITLE,
                two_photon_images_report.SUBTITLE.format(wavelength=spot.wavelength_nm),
                two_photon_images_report.pending_html(
                    key, two_photon_images_report.waiting_html(model)
                )
                if late
                else two_photon_images_report.images_card_body(model),
                "span-6",
            )
        )
    return cards


def colour_cards(model: OpticalModel) -> list[str]:
    """The cards of the analyses at all wavelengths together; none for a design with only one
    wavelength, which has no colour to show."""
    if len({light.wavelength_nm for light in model.state.fields}) < 2:
        return []
    spot = model.compute_polychromatic_spot()
    mtf = model.compute_polychromatic_mtf()
    shift = model.compute_focal_shift()
    mtf_subtitle = f"{field_label(model.state, mtf.field_index)} at every wavelength"
    cards: list[tuple[str, str, Any, str, Callable[[Any], Figure]]] = [
        ("colour_spot", "Spot at all wavelengths", spot, colour_spot_text(spot), draw_colour_spot),
        (
            "colour_mtf",
            "Polychromatic geometric MTF" if mtf.geometric else "Polychromatic MTF",
            mtf,
            mtf_subtitle,
            draw_colour_mtf,
        ),
        (
            "focal_shift",
            "Focus shift with wavelength",
            shift,
            focal_shift_text(shift),
            draw_focal_shift,
        ),
    ]
    # An analysis with no data has no card (Rob 261206).
    return [
        _colour_card(key, title, subtitle, draw(result), result.notes)
        for key, title, result, subtitle, draw in cards
        if not result.unavailable_reason
    ]


def _colour_card(key: str, title: str, subtitle: str, figure: Figure, notes: list[str]) -> str:
    """One of the three cards of ``colour_cards``, a third of the page wide."""
    body = figures.figure_to_inline_svg(figure) + figures.notes_html(notes)
    return card_html(key, title, html.escape(subtitle), body, "span-2")


LIGHT_GUIDE_NOTE = (
    "A light guide is an extended source, not one field: the analyses that follow one field "
    "(MTF, PSF, ray fan, aberrations, ...) do not apply to it and are left out. The spot "
    "diagram is the image of its whole core."
)


def spot_card(
    state: OpticalState, fast_trace, spot_subtitle: str, image: CoreImage | None = None
) -> str:
    """The spot diagram's card: every field's spot, or a light guide's image of its core
    (``image``, at the image plane)."""
    if image is None:
        figure = figures.draw_spot_diagram(state, fast_trace)
    else:
        spot_subtitle = f"Image of the core: RMS radius {image.rms_radius_um:.4g} µm"
        if not image.has_light:
            spot_subtitle = "No light reaches the image plane"
        figure = figures.draw_core_image(state, image)
    return card_html(
        "spot",
        "Spot diagram",
        with_orientation(state, spot_subtitle),
        figures.figure_to_inline_svg(figure),
        "span-2",
    )


def crossing_card(state: OpticalState, result: BeamCrossingResult) -> str:
    """The card on where scanned beams cross."""
    subtitle = (
        f"{html.escape(swept_beam_text(state, result.field_index))} from 0 to "
        f"{result.angles_deg[-1]:g}&deg;. Each line follows the centre of the beam at one angle."
    )
    card = card_html(
        "beam_crossing", "Where the beams cross", subtitle, crossing_body(result), "span-6"
    )
    # The note at the top of the page links to this id.
    return card.replace('id="card-beam_crossing"', 'id="beam-crossing"', 1)


def chip_html(label: str, value: str, help_text: str = "") -> str:
    """One small summary tile at the top of the page, with help as hover text if given."""
    title = f' title="{html.escape(help_text)}"' if help_text else ""
    return (
        f'<div class="chip"{title}><span class="label">{html.escape(label)}</span>'
        f'<span class="value">{value}</span></div>'
    )


def vergence_words(vergence: float) -> str:
    """Plain-words description of the beam vergence: collimated, converging or diverging."""
    if vergence == 0.0:
        return "collimated"
    return "converging" if vergence > 0 else "diverging"


def element_html(element: AnyElement) -> str:
    """The name of a lens or aperture, saying if a lens is flipped and which is the stop.

    A name the user gave is followed by the usual one, e.g. "Scan lens (ACT508-200-A)".
    """
    flipped = isinstance(element, PlacedLens) and element.flipped
    notes = f" ({html.escape(element.usual_name)})" if element.label else ""
    if isinstance(element, PlacedLens) and element.is_black_box:
        # a box turned round says which side faces the light (#299)
        notes += f" ({black_box_side_text(element)})" if flipped else ""
    elif isinstance(element, PlacedLens) and element.is_objective:
        notes += f" ({objective_side_text(element)})" if flipped else ""
    else:
        notes += " (flipped)" if flipped else ""
    notes += " (stop)" if element.is_stop else ""
    notes += " (back aperture)" if element.is_back_aperture else ""
    return html.escape(element.name) + notes


def field_html(
    field_index: int, light: AnyField, colour: str, stop_values: StopSetValues | None = None
) -> str:
    """A one-line description of a field, written in the field's colour.

    ``stop_values`` are given for a field that fills the stop: the stop then sets its width
    and offset (a beam) or NA (an object point), in place of the typed ones.
    """
    if isinstance(light, ObjectPoint):
        numerical_aperture = f"NA {light.numerical_aperture:g}"
        if stop_values is not None:
            numerical_aperture = f"NA {stop_values.numerical_aperture:.3f} (set by the stop)"
        text = (
            f"{field_name(field_index)}: object point at {field_position_text(light)}, "
            f"{numerical_aperture}, {light.wavelength_nm:g} nm"
        )
    else:
        width, offset_mm = f"{light.diameter_mm:g} mm", light.offset_mm
        if stop_values is not None:
            assert stop_values.offset_mm is not None  # a beam's
            width = f"{stop_values.diameter_mm:.2f} mm wide (set by the stop)"
            offset_mm = round(stop_values.offset_mm, 2) + 0.0  # + 0.0: never "-0"
        text = (
            f"{field_name(field_index)}: {width} "
            f"{vergence_words(light.vergence_dioptres)} at {_beam_angle_text(light)}, "
            f"{light.wavelength_nm:g} nm{_beam_extras_text(light, offset_mm, stop_values)}"
        )
    return f'<span style="color:{colour}">{html.escape(text)}</span>'


def _beam_angle_text(light: BeamField) -> str:
    angle = f"{light.angle_deg:+.1f}°"
    return angle if light.angle_x_deg == 0.0 else f"y {angle}, x {light.angle_x_deg:+.1f}°"


def _beam_extras_text(
    light: BeamField, offset_mm: float, stop_values: StopSetValues | None = None
) -> str:
    """What else there is to say of a beam, after its width, angle and wavelength."""
    text = ""
    if offset_mm != 0.0:
        text += f", offset {offset_mm:+g} mm"
    if light.offset_x_mm != 0.0:
        text += f", offset in x {light.offset_x_mm:+g} mm"
    if light.round_across_beam and stop_values is None:
        text += ", width measured across the beam"
    return text


def scanned_light_html(state: OpticalState, stop_values: Sequence[StopSetValues | None]) -> str:
    """The light of a bench that scans, in a line: each beam once, then the scan, e.g. "3.96 mm
    collimated beam, 900 nm; X scan ±10°, Y scan ±10°, 25 scan points"."""
    beams = []
    for group in beam_groups(state):
        light = state.fields[group[0]]
        assert isinstance(light, BeamField)  # a scanner scans beams only
        width = f"{light.diameter_mm:g} mm"
        if stop_values[group[0]] is not None:
            width = "stop-filling"  # its width differs from one scan point to the next
        text = f"{width} {vergence_words(light.vergence_dioptres)} beam"
        if light.angle_deg != 0.0 or light.angle_x_deg != 0.0:
            text += f" at {_beam_angle_text(light)}"
        text += f", {light.wavelength_nm:g} nm"
        beams.append(text + _beam_extras_text(light, light.offset_mm, stop_values[group[0]]))
    return html.escape("; ".join([*beams, scan_summary_text(state)]))


def field_sweep_cards(
    state: OpticalState,
    footprint: FootprintResult,
    rms_vs_field: RmsVsFieldResult,
) -> list[str]:
    """The field of view and RMS-against-field cards; a card whose analysis has no data is left
    out, not drawn empty (Rob 261206)."""
    cards: list[str] = []
    swung = swung_text(state, footprint.field_index)
    footprint_notes = [html.escape(f"{field_of_view_text(footprint)} ({swung})")]
    rms_notes = [html.escape(f"{swung}, on the image plane")]
    if rms_vs_field.sheet is not None and rms_vs_field.sheet.note:
        rms_notes = [html.escape(f"{swung}. {rms_vs_field.sheet.text}")]
    if rms_vs_field.vignetted.any():
        rms_notes.append("hollow markers: some light is cut off")
    for notes, result in ((footprint_notes, footprint), (rms_notes, rms_vs_field)):
        warning = unaimable_sweep_text(result.unaimable_angles_deg)
        if warning:
            notes.append(f"<b>{html.escape(warning)}</b>")
    if not footprint.unavailable_reason:
        cards.append(
            card_html(
                "footprint",
                "Field of view",
                with_orientation(state, " &middot; ".join(footprint_notes)),
                figures.figure_to_inline_svg(figures.draw_footprint(state, footprint)),
                "span-3",
            )
        )
    if not rms_vs_field.unavailable_reason:
        cards.append(
            card_html(
                "rms_vs_field",
                "RMS spot radius against field angle",
                " &middot; ".join(rms_notes),
                chart_specs.plot_html(
                    chart_specs.rms_vs_field_chart(rms_vs_field),
                    lambda: figures.draw_rms_vs_field(rms_vs_field),
                ),
                "span-3",
            )
        )
    return cards


def scan_cards(
    state: OpticalState, back_aperture: BackApertureResult, colours: list[str]
) -> list[str]:
    """The back aperture, beam centre on it and power against scan angle cards, where they apply."""
    cards: list[str] = []
    if back_aperture_index(state) is not None:
        inside = extreme_shares_html(
            state,
            [footprint.fraction_inside for footprint in back_aperture.field_footprints],
            colours,
            " inside",
        )
        walk_notes = [html.escape(back_aperture_text(back_aperture))]
        warning = unaimable_sweep_text(back_aperture.unaimable_angles_deg)
        if warning:
            walk_notes.append(f"<b>{html.escape(warning)}</b>")
        cards = [
            card_html(
                "back_aperture",
                "Back aperture",
                with_orientation(state, inside),
                figures.figure_to_inline_svg(figures.draw_back_aperture(state, back_aperture)),
                "span-3",
            ),
            analysis_card_html(
                "pupil_walk",
                "Beam centre on the back aperture",
                back_aperture.unavailable_reason,  # nothing scanned (e.g. a light guide)
                " &middot; ".join(walk_notes),
                lambda: figures.figure_to_inline_svg(figures.draw_pupil_walk(back_aperture)),
                "span-3",
            ),
        ]
    # The power off a scanner needs no back aperture to be marked; with nothing scanned
    # (e.g. a light guide) there is no card.
    if back_aperture.angles_deg.size or back_aperture.mirror_share.size:
        cards.append(
            card_html(
                "pupil_power",
                "Power against scan angle",
                html.escape(power_text(back_aperture)),
                figures.figure_to_inline_svg(figures.draw_pupil_power(back_aperture)),
                "span-3",
            )
        )
    return cards


def distortion_cards(state: OpticalState, distortion: DistortionResult) -> list[str]:
    """The grid distortion and distortion cards: only a design with a field off the axis has a
    grid to distort."""
    if not distortion.has_grid:
        return []
    return [
        card_html(
            "grid_distortion",
            "Grid distortion",
            with_orientation(
                state,
                "Where a square grid of beam angles lands"
                if distortion.is_angle_field
                else "Where a square grid of object points is imaged",
            ),
            figures.figure_to_inline_svg(figures.draw_distortion_grid(distortion)),
            "span-3",
        ),
        card_html(
            "distortion",
            "Distortion",
            distortion_title(distortion),
            chart_specs.plot_html(
                chart_specs.distortion_chart(distortion, distortion_current_value(state)),
                lambda: figures.draw_distortion_curve(distortion, distortion_current_value(state)),
            ),
            "span-3",
        ),
    ]


def detector_card(
    state: OpticalState, detector_light: list[DetectorLight], colours: list[str], with_phantom: bool
) -> str:
    """The detector card: the share of each field's light on it, or with a phantom (whose photons
    could not be followed onto the detector) the ballistic rays only."""
    assert state.detector is not None
    shares = extreme_shares_html(state, [light.fraction for light in detector_light], colours)
    shown = "unscattered rays only" if with_phantom else f"light on it: {shares}"
    return card_html(
        "detector",
        "Ballistic rays on the detector" if with_phantom else "Detector",
        with_orientation(state, f"{html.escape(state.detector.size_text)} &middot; {shown}"),
        figures.figure_to_inline_svg(figures.draw_detector(state, detector_light))
        + detector_notes_html(state),
        "span-3",
    )


def illumination_cards(model: OpticalModel, vignetting: VignettingResult) -> list[str]:
    """The vignetting, rays at focus and footprint diagram cards, each where it has data."""
    state = model.state
    cards: list[str] = []
    if not vignetting.unavailable_reason:
        cards.append(
            card_html(
                "vignetting",
                "Vignetting and relative illumination",
                html.escape(vignetting_text(vignetting)),
                chart_specs.plot_html(
                    chart_specs.vignetting_chart(vignetting),
                    lambda: figures.draw_vignetting(vignetting),
                )
                + figures.notes_html(vignetting_notes(vignetting)),
                "span-3",
            )
        )

    focal = compute_focal_rays(state, state.selected_field_index)
    if not focal.unavailable_reason:
        cards.append(
            card_html(
                "focal_rays",
                "Rays at focus",
                f"{html.escape(label_with_position(state, state.selected_field_index))}, near the "
                "image plane, at every wavelength of the design",
                figures.figure_to_inline_svg(
                    figures.draw_focal_rays(focal, "", size=FOCAL_RAYS_SIZE)
                ),
                "span-3",
            )
        )

    diagram = model.compute_footprint_diagram()
    if not diagram.unavailable_reason:
        cards.append(
            card_html(
                "footprint_diagram",
                "Footprint diagram",
                with_orientation(state, html.escape(headline_text(diagram))),
                figures.figure_to_inline_svg(
                    footprint_figures.draw_footprint_diagram(state, diagram, plot_only=True)
                ),
                "span-3",
            )
        )
    return cards
