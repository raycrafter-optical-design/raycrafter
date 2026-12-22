"""Build a self-contained HTML report of the current lens system.

The report has the ray diagram across the top, a 3D view of the design that can be turned
round (``raycrafter.report.viewer_3d``), and the analysis plots below them (spot diagram,
through-focus, MTF, ray fan, field curvature, footprint, RMS spot radius, vignetting and
Strehl ratio against field angle, the point spread function, the wavefront map and OPD fan,
encircled energy, the angle of incidence against image height, the Seidel coefficients
(``aberration_report``) and, with a field off the axis, two of distortion; with real glass,
transmission and pulse dispersion; with several wavelengths, the spot, MTF and focus shift of
them all), with a row of summary tiles. Every plot has a "?" button that opens a note explaining how to
read it. Plots are inline SVG and the style sheet and scripts (in ``assets``) are copied into
the page, so the result is a single HTML file that can be shared, and needs no other files or
internet connection. The app shows it as a page that updates itself (``raycrafter.report.live_report``).

Example
-------
>>> from raycrafter.core import OpticalModel
>>> from raycrafter.report import build_report_html
>>> page = build_report_html(OpticalModel())  # doctest: +SKIP
"""

from __future__ import annotations

import copy
import functools
import html
import math
from collections.abc import Callable
from dataclasses import replace
from datetime import datetime
from typing import Any

from matplotlib.figure import Figure

import raycrafter
from raycrafter.core import availability, instruments
from raycrafter.core.analysis import StopSetValues, airy_ring
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.beam_crossing import BeamCrossingResult
from raycrafter.core.beam_profile import airy_name, airy_note, airy_scale
from raycrafter.core.black_box_notes import black_box_warnings
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_plane_text, evaluation_z
from raycrafter.core.field_colours import field_colours
from raycrafter.core.fields import chief_ray_angle_deg
from raycrafter.core.focal_rays import compute_focal_rays
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.footprint_diagram import headline_text
from raycrafter.core.immersion import immersion_warnings
from raycrafter.core.light_guide_image import CoreImage, compute_core_image
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    F_NUMBER_HELP,
    back_aperture_text,
    beam_profile_text,
    black_box_side_text,
    collimation_text,
    colour_spot_text,
    detector_fraction_text,
    distortion_current_value,
    distortion_title,
    f_number_text,
    field_name,
    field_of_view_text,
    field_position_text,
    focal_shift_text,
    image_point_text,
    magnification_text,
    power_text,
    psf_text,
    rms_radius_text,
    stop_warnings,
    strehl_text,
    unaimable_sweep_text,
    vignetting_notes,
    vignetting_text,
)
from raycrafter.core.scanner_parts import scanner_warnings
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    ObjectPoint,
    OpticalState,
    PlacedLens,
    state_from_dict,
)
from raycrafter.core.stop import stop_index
from raycrafter.report import (
    chart_specs,
    figures,
    footprint_figures,
    phantom_report,
    ray_diagram_figures,
    report_header,
    report_linked,
    report_page,
    report_sections,
    viewer_3d,
)
from raycrafter.report.aberration_report import (
    seidel_card,
    wavefront_detail_cards,
    zernike_card,
)
from raycrafter.report.collection_report import collection_card, collection_tile
from raycrafter.report.crossing_report import crossing_body, top_note_html
from raycrafter.report.explanations import (
    EXPLANATIONS,
)
from raycrafter.report.glass_report import glass_cards, glass_chips
from raycrafter.report.polychromatic_figures import (
    draw_colour_mtf,
    draw_colour_spot,
    draw_focal_shift,
)
from raycrafter.report.theme import report_css
from raycrafter.report.viewer_3d import json_for_script
from raycrafter.report.wavefront_figures import (
    draw_light_sheet,
    draw_psf,
    draw_wavefront_vs_field,
)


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
            html.escape(sheet.summary_text()),
            lambda: figures.figure_to_inline_svg(draw_light_sheet(sheet)),
            "span-3",
        )
    return [
        psf_card,
        analysis_card_html(
            "wavefront_vs_field",
            "Strehl ratio and wavefront error against field angle",
            sweep.unavailable_reason,
            f"Field {sweep.field_index} swung{against}",
            lambda: (
                chart_specs.wavefront_vs_field_html(sweep, lambda: draw_wavefront_vs_field(sweep))
                + figures.notes_html(sweep.notes)
            ),
            "span-3",
        ),
    ]


def colour_cards(model: OpticalModel) -> list[str]:
    """The cards of the analyses at all wavelengths together; none for a design with only one
    wavelength, which has no colour to show."""
    if len({light.wavelength_nm for light in model.state.fields}) < 2:
        return []
    spot = model.compute_polychromatic_spot()
    mtf = model.compute_polychromatic_mtf()
    shift = model.compute_focal_shift()
    mtf_subtitle = f"Field {mtf.field_index} at every wavelength"
    cards: list[tuple[str, str, Any, str, Callable[[Any], Figure]]] = [
        ("colour_spot", "Spot at all wavelengths", spot, colour_spot_text(spot), draw_colour_spot),
        ("colour_mtf", "Polychromatic MTF", mtf, mtf_subtitle, draw_colour_mtf),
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


def crossing_card(result: BeamCrossingResult) -> str:
    """The card on where scanned beams cross."""
    subtitle = (
        f"{field_name(result.field_index)}'s beam scanned from 0 to "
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
    notes = f" ({element.usual_name})" if element.label else ""
    if isinstance(element, PlacedLens) and element.is_black_box:
        # a box turned round says which side faces the light (#299)
        notes += f" ({black_box_side_text(element)})" if flipped else ""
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
        angle = f"{light.angle_deg:+.1f}°"
        if light.angle_x_deg != 0.0:
            angle = f"y {angle}, x {light.angle_x_deg:+.1f}°"
        text = (
            f"{field_name(field_index)}: {width} "
            f"{vergence_words(light.vergence_dioptres)} at {angle}, "
            f"{light.wavelength_nm:g} nm"
        )
        if offset_mm != 0.0:
            text += f", offset {offset_mm:+g} mm"
        if light.offset_x_mm != 0.0:
            text += f", offset in x {light.offset_x_mm:+g} mm"
        if light.round_across_beam and stop_values is None:
            text += ", width measured across the beam"
    return f'<span style="color:{colour}">{html.escape(text)}</span>'


DEFAULT_TITLE = "Lens system report"
REPORT_TITLE_KEY = "report_title"  # in the request that asks another process for a report


def message_html(message: str) -> str:
    """A page in the report's style that only says why there is no report (yet)."""
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Lens system report</title>
<style>{report_css()}</style>
</head>
<body>
<main>
  <header><h1>Lens system report</h1><p class="when">{html.escape(message)}</p></header>
</main>
</body>
</html>
"""


# The plots of the section "At the evaluation plane" (#245): key, title, width.
EVALUATION_PLANE_CARDS = (
    ("spot_diagram", "Spot diagram", "span-2"),
    ("psf", "PSF", "span-2"),
    ("mtf", "MTF", "span-2"),
    ("ray_fan", "Ray fan", "span-3"),
    ("field_curvature", "Field curvature", "span-3"),
)
# The explanation each of those cards opens, where its key is not the plot's.
EVALUATION_CARD_KEYS = {"spot_diagram": "spot", "field_curvature": "field"}
# Before the id of each of those cards ("card-ep-spot"), as the image plane's have the same keys.
EVALUATION_PREFIX = "ep-"


def at_image_plane(model: OpticalModel) -> OpticalModel:
    """The model with its evaluation plane at the image plane, for the report's main part: a
    shallow copy with a copy of its state while the plane is separate, else the model itself."""
    if evaluation_z(model.state) is None:
        return model
    at_image = copy.copy(model)
    at_image.state = replace(model.state, evaluation_plane_separate=False)
    return at_image


def spot_readouts(state: OpticalState, trace, has_image: bool) -> dict[str, tuple[str, str]]:
    """The readouts that follow the plane, as (label, value) by kind: "rms" (always),
    "image height" (finite object) and "airy", from ``trace`` (the image plane's or the
    evaluation plane's)."""
    readouts = {"rms": ("RMS radius", rms_radius_text(trace.spot, "µm"))}
    if state.has_finite_object:
        image_x, image_y = trace.chief_ray_image_points[state.selected_field_index]
        readouts["image height"] = ("Image height", image_point_text(image_x, image_y))
    airy = airy_ring(state, trace.spot)  # an ellipse with a cylinder: both half widths (#477)
    if airy is not None and has_image:
        readouts["airy"] = (airy_name(airy_note(state)), airy.text_um())
    return readouts


def evaluation_plane_section(state: OpticalState, image_plane_readouts: str) -> str:
    """The section "At the evaluation plane" (#245): spot, PSF, MTF, ray fan and field
    curvature there, each saying so; "" while the evaluation plane is the image plane.
    ``image_plane_readouts`` says the image plane's values, for comparison (#283)."""
    z_mm = evaluation_z(state)
    if z_mm is None:
        return ""
    reasons = availability.unavailable_reasons(evaluated_state(state))
    cards = [
        card_html(
            "evaluation_plane",
            f"At the evaluation plane, z = {z_mm:.1f} mm",
            "The plots below, and the RMS radius, image height and Airy radius at the top of "
            "the page (with the spot size check), are of the design cut off at this plane. "
            "At the image plane: "
            f"{image_plane_readouts}",
            "",
            "span-6",
        )
    ]
    for kind, title, width in EVALUATION_PLANE_CARDS:
        card = analysis_card_html(
            EVALUATION_CARD_KEYS.get(kind, kind),
            title,
            reasons.get(kind, ""),
            html.escape(evaluation_plane_text(state)),
            functools.partial(_evaluation_plane_svg, state, kind),
            width,
        )
        # The image plane's card of the same plot has the plain id.
        cards.append(card.replace('id="card-', f'id="card-{EVALUATION_PREFIX}', 1))
    return f'<div class="grid evaluation-plane">{"".join(cards)}</div>'


def _evaluation_plane_svg(state: OpticalState, kind: str) -> str:
    """One plot of the evaluation-plane section: a chart for the curves, else inline SVG."""
    chart = chart_specs.evaluation_plane_chart(state, kind)
    return chart_specs.plot_html(chart, lambda: figures.draw_named_plot(state, kind))


def build_report_from_data(state_data: dict) -> str:
    """The report of a design given as ``state_to_dict`` data, e.g. sent from another process;
    an entry ``report_title`` (not part of the state) is the page's title.

    With no lens on the bench, the page only says so.
    """
    state_data = dict(state_data)
    title = state_data.pop(REPORT_TITLE_KEY, "")
    # The catalogue tells the transmission which coating each lens has.
    model = OpticalModel(empty=True)
    model.state = state_from_dict(state_data)
    return build_report_html(model, title)


def build_report_html(model: OpticalModel, title: str = "") -> str:
    """Trace the current system, draw every plot and return the whole report as HTML.

    Parameters
    ----------
    model : OpticalModel
        The bench to report on. It is not changed.
    title : str
        The page's title, the design's name. By default the name of the project file the model
        was last saved to or opened from, if any, else "Lens system report".

    Returns
    -------
    str
        A complete, self-contained HTML document. With no lens on the bench it only says so.
    """
    if not model.state.focusing_elements:
        return message_html("There is no lens on the bench: add one to see its report.")
    # The report is of the image plane; a separate evaluation plane gets its own section (#245).
    evaluation_plane_z = evaluation_z(model.state)
    evaluated_trace = None if evaluation_plane_z is None else model.trace_at_evaluation_plane()
    model_with_plane = model
    model = at_image_plane(model)
    state = model.state
    fast_trace = model.trace_fast()
    through_focus = model.compute_through_focus(fast_trace)
    mtf = model.compute_mtf()
    ray_fan = model.compute_ray_fan()
    curvature = model.compute_field_curvature()
    distortion = model.compute_distortion()
    footprint = model.compute_footprint()
    rms_vs_field = model.compute_rms_vs_field()

    spot = fast_trace.spot
    summary = fast_trace.summary
    psf = model.compute_psf()
    sweep = model.compute_wavefront_vs_field()
    vignetting = model.compute_vignetting()
    transmission = model.compute_transmission()
    collection = model.compute_collection()
    selected = state.selected_field

    collimation = model.compute_collimation()
    # A collimated output has no image, so no Airy radius. A system that is afocal, or nearly,
    # has no focal length or f-number worth quoting.
    has_image = not collimation.is_collimated
    phantom_run = phantom_report.phantom_result(state)  # its scattered light replaces the
    phantom_light = phantom_run if phantom_report.usable(phantom_run) else None  # ballistic
    # A collimated design imaging a phantom (#335): no image to judge, the phantom's light only.
    # The window greys its tabs by the same test (#348).
    afocal_phantom = availability.is_afocal_phantom(state, collimation.is_collimated)
    # RMS radius, image height and Airy radius follow the evaluation plane while it is separate
    # (#283), saying so; the image plane's are then in the section on that plane.
    at_plane = " (at the evaluation plane)" if evaluated_trace is not None else ""
    chip_trace = fast_trace if evaluated_trace is None else evaluated_trace
    plane_chips = {
        kind: chip_html(label + at_plane, value)
        for kind, (label, value) in spot_readouts(state, chip_trace, has_image).items()
    }
    image_plane_readouts = spot_readouts(state, fast_trace, has_image).values()
    # A light guide's points are no fields of their own: the image of its core stands in (#331),
    # its RMS radius at the evaluation plane while that is separate, as the other chips'.
    core_image = None if state.light_guide is None else compute_core_image(state)
    core_rms_um = None
    if core_image is not None:
        core_rms_um = core_image.rms_radius_um
        if evaluated_trace is not None:
            core_rms_um = model_with_plane.compute_core_image().rms_radius_um
        label = "Core image RMS radius" + at_plane
        plane_chips = {"rms": chip_html(label, f"{core_rms_um:.4g} µm")}
    evaluation_section = (
        ""
        if afocal_phantom
        else evaluation_plane_section(
            model_with_plane.state,
            ", ".join(f"{label} {value}" for label, value in image_plane_readouts),
        )
    )

    chips = [
        chip_html("Fields", str(len(state.fields))),
        chip_html("Image plane", f"z = {state.image_z:.1f} mm"),
    ]
    if evaluation_plane_z is not None:
        chips.append(chip_html("Evaluation plane", f"z = {evaluation_plane_z:.1f} mm"))
    chips.append(plane_chips["rms"])
    summary, f_number = availability.first_order(state, summary, collimation)
    sections = model.compute_section_summaries()  # a cylindrical lens: both sections (#365)
    if summary is not None or sections is not None:
        shown = has_image or state.has_finite_object
        chips += [
            chip_html(*each) for each in report_header.focal_length_chips(summary, sections, shown)
        ]
    if summary is not None and summary.magnification is not None and sections is None:
        chips.append(chip_html("Magnification", magnification_text(summary.magnification)))
    if "image height" in plane_chips:
        chips.append(plane_chips["image height"])
    if f_number is not None and sections is None:  # else each section's, above (#365)
        chips.append(chip_html("f-number", f_number_text(f_number), F_NUMBER_HELP))
    if "airy" in plane_chips:
        chips.append(plane_chips["airy"])
    stop = stop_index(state)
    if stop is not None:
        filled = "filled by the fields" if state.fields_fill_stop else "not filled"
        name = html.escape(state.elements[stop].name)
        chips.append(chip_html("Aperture stop", f"{name}, {filled}"))
    for assembly_id in sorted(state.instruments):  # live instruments: kind and inputs (#377)
        chips.append(chip_html("Instrument", html.escape(instruments.describe(state, assembly_id))))
    if beam_profile_text(state):
        chips.append(chip_html("Beam profile", html.escape(beam_profile_text(state))))
    if collimation.is_collimated:
        chips.append(chip_html("Output", html.escape(collimation_text(collimation))))
    # With every field on the axis the range swept is only a default, so no tile then.
    off_axis = any(chief_ray_angle_deg(state, light) != 0.0 for light in state.fields)
    if off_axis and not footprint.unavailable_reason:
        chips.append(chip_html("Field of view", html.escape(field_of_view_text(footprint))))
    detector_light = None if state.detector is None else model.compute_detector()
    if detector_light is not None and phantom_light is None:  # -only tiles (#334)
        selected_fraction = detector_light[state.selected_field_index].fraction
        chips.append(
            chip_html("On detector", html.escape(detector_fraction_text(selected_fraction)))
        )

    chips += [
        chip_html(label, value)
        for label, value in glass_chips(transmission, model.compute_dispersion())
    ]

    element_names = ", ".join(element_html(element) for element in state.elements)
    colours = field_colours(state)
    stop_values = fast_trace.stop_values or [None] * len(state.fields)
    warnings = (
        stop_warnings(state, fast_trace.stop_values, model.stop_clipped_by())
        + black_box_warnings(state)
        + immersion_warnings(state)
        + scanner_warnings(state)
    )
    ray_subtitle = " &middot; ".join(
        [element_names]
        + [
            field_html(index, beam, colours[index], stop_values[index])
            for index, beam in enumerate(state.fields)
        ]
        + [f"<b>{html.escape(warning)}</b>" for warning in warnings]
    )

    # The spot shows every field; the RMS radius quoted is the selected field's.
    spot_subtitle = f"RMS radius {rms_radius_text(spot, 'µm')}"
    if len(state.fields) > 1:
        spot_subtitle = (
            f'<span style="color:{colours[state.selected_field_index]}">'
            f"{field_name(state.selected_field_index)}: {spot_subtitle}</span>"
        )

    # "+ 0.0" turns a rounded -0.000 into 0.000.
    best_focus_text = f"{round(through_focus.best_offset, 3) + 0.0:+.3f}"
    angle_text = f"{field_name(state.selected_field_index)}, at {field_position_text(selected)}"
    cards = [
        card_html(
            "rays",
            "Ray diagram",
            ray_subtitle,
            figures.figure_to_inline_svg(
                ray_diagram_figures.draw_ray_diagram(
                    state,
                    fast_trace,
                    scattered=phantom_report.scattered_light_paths(state)
                    if phantom_light is not None
                    else None,
                    collimated=collimation.is_collimated,
                )
            ),
            "span-6",
            with_help=False,
        ),
        card_html(
            "parts",
            "Parts",
            "Rest on a lens in the ray diagram to read it here; click to pick it",
            report_linked.parts_table_html(state),
            "span-6",
            with_help=False,
        ),
        card_html(
            "view_3d",
            "3D view",
            "Drag to rotate &middot; scroll to zoom &middot; right-drag to pan",
            viewer_3d.viewer_html(),
            "span-6",
            with_help=False,
        ),
        spot_card(state, fast_trace, spot_subtitle, core_image),
        analysis_card_html(
            "through_focus",
            "Through-focus",
            through_focus.unavailable_reason,
            f"Best focus {best_focus_text} mm from the image plane",
            lambda: chart_specs.plot_html(
                chart_specs.through_focus_chart(through_focus),
                lambda: figures.draw_through_focus(through_focus),
            ),
            "span-2",
        ),
        analysis_card_html(
            "mtf",
            "MTF",
            mtf.unavailable_reason,
            angle_text,
            lambda: (
                chart_specs.plot_html(chart_specs.mtf_chart(mtf), lambda: figures.draw_mtf(mtf))
                + figures.notes_html(mtf.notes)
            ),
            "span-2",
        ),
        analysis_card_html(
            "ray_fan",
            "Ray fan",
            ray_fan.unavailable_reason,
            angle_text,
            lambda: chart_specs.plot_html(
                chart_specs.ray_fan_chart(ray_fan), lambda: figures.draw_ray_fan(ray_fan)
            ),
            "span-3",
        ),
        analysis_card_html(
            "field",
            "Field curvature",
            curvature.unavailable_reason,
            "Best focus against field angle",
            lambda: chart_specs.plot_html(
                chart_specs.field_curvature_chart(curvature, chief_ray_angle_deg(state, selected)),
                lambda: figures.draw_field_curvature(
                    curvature, chief_ray_angle_deg(state, selected)
                ),
            ),
            "span-3",
        ),
    ]

    crossing = model.compute_beam_crossing()
    crossing_note = ""
    if not crossing.unavailable_reason:
        # High up: what it shows is easy to miss in the ray diagram.
        cards.insert(1, crossing_card(crossing))  # after the ray diagram card
        crossing_note = top_note_html(crossing)

    swung_name = field_name(footprint.field_index)
    chief_points = [
        f'<span style="color:{colours[index]}">{field_name(index)}: '
        f"{html.escape(image_point_text(*point))}</span>"
        for index, point in enumerate(footprint.field_chief_ray_points)
    ]
    footprint_notes = [
        html.escape(f"Field of view: {field_of_view_text(footprint)} ({swung_name} swung)"),
        *chief_points,
    ]
    rms_notes = [html.escape(f"{swung_name} swung, on the image plane")]
    if rms_vs_field.vignetted.any():
        rms_notes.append("hollow markers: some light is cut off")
    for notes, result in ((footprint_notes, footprint), (rms_notes, rms_vs_field)):
        warning = unaimable_sweep_text(result.unaimable_angles_deg)
        if warning:
            notes.append(f"<b>{html.escape(warning)}</b>")
    # A card whose analysis has no data is left out, not drawn empty (Rob 261206).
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

    cards += wavefront_cards(model, psf, sweep)
    cards += [card_html(**card) for card in wavefront_detail_cards(state)]
    cards += colour_cards(model)
    for card in (zernike_card(state), seidel_card(state)):
        if card is not None:
            cards.append(card_html(**card))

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
                "span-6",
            )
        )

    focal = compute_focal_rays(state, state.selected_field_index)
    if not focal.unavailable_reason:
        cards.append(
            card_html(
                "focal_rays",
                "Rays at focus",
                "The selected field near the image plane, at every wavelength of the design",
                figures.figure_to_inline_svg(
                    figures.draw_focal_rays(focal, figures.focus_label(state, focal))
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
                    footprint_figures.draw_footprint_diagram(state, diagram)
                ),
                "span-3",
            )
        )

    back_aperture = model.compute_back_aperture()
    if back_aperture_index(state) is not None:
        inside = " &middot; ".join(
            f'<span style="color:{colours[index]}">{field_name(index)}: '
            f"{html.escape(detector_fraction_text(footprint.fraction_inside))} inside</span>"
            for index, footprint in enumerate(back_aperture.field_footprints)
        )
        walk_notes = [html.escape(back_aperture_text(back_aperture))]
        warning = unaimable_sweep_text(back_aperture.unaimable_angles_deg)
        if warning:
            walk_notes.append(f"<b>{html.escape(warning)}</b>")
        cards += [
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
                "span-6",
            )
        )

    # Only a design with a field off the axis has a grid to distort.
    if distortion.has_grid:
        cards += [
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
                    lambda: figures.draw_distortion_curve(
                        distortion, distortion_current_value(state)
                    ),
                ),
                "span-3",
            ),
        ]

    collected = collection_card(collection)
    phantom_density_card = False  # the phantom's photons drawn on the detector (replaces its card)
    if phantom_light is not None:
        cards.append(card_html(**phantom_report.phantom_card(phantom_light)))
        comparison = phantom_report.comparison_cards(phantom_light, state, afocal_phantom)
        phantom_density_card = any(card["key"] == "phantom-detector" for card in comparison)
        cards += [card_html(**card) for card in comparison]
    elif phantom_run is not None:
        cards.append(card_html(**phantom_report.unavailable_card(phantom_run)))
    if phantom_light is None and collected is not None:
        cards.append(card_html(**collected))

    # With a phantom its photons are drawn on the detector ("phantom-detector"); the ballistic
    # rays' card stays only where those could not be followed there.
    if state.detector is not None and detector_light is not None and not phantom_density_card:
        shares = " &middot; ".join(
            f'<span style="color:{colours[index]}">{field_name(index)}: '
            f"{html.escape(detector_fraction_text(light.fraction))}</span>"
            for index, light in enumerate(detector_light)
        )
        cards.append(
            card_html(
                "detector",
                "Ballistic rays on the detector" if phantom_light is not None else "Detector",
                with_orientation(
                    state,
                    f"{html.escape(state.detector.size_text)} &middot; "
                    + (
                        "ballistic rays only"
                        if phantom_light is not None
                        else f"light on it: {shares}"
                    ),
                ),
                figures.figure_to_inline_svg(figures.draw_detector(state, detector_light)),
                "span-3",
            )
        )

    cards += [card_html(**card) for card in glass_cards(model)]
    if afocal_phantom:
        cards = phantom_report.without_left_out_cards(cards)

    explanation_data = {
        key: {"title": title, "paragraphs": paragraphs}
        for key, (title, paragraphs) in EXPLANATIONS.items()
    }
    explanation_json = json_for_script(explanation_data)

    collimated_note = ""
    if afocal_phantom:
        collimated_note = f'<p class="when">{html.escape(phantom_report.AFOCAL_NOTE)}</p>'
    elif collimation.is_collimated:
        collimated_note = (
            '<p class="when">The output is collimated, so image-plane plots say little: see '
            "Output in the Specification.</p>"
        )

    if state.light_guide is not None:
        collimated_note += f'<p class="when">{html.escape(LIGHT_GUIDE_NOTE)}</p>'

    page_title = title or (
        model_with_plane.project_path.stem
        if model_with_plane.project_path is not None
        else DEFAULT_TITLE
    )
    readings = {
        "layout": f"{len(state.elements)} elements, {len(state.fields)} fields",
        "rays": f"{field_name(state.selected_field_index)}: RMS radius {rms_radius_text(spot, 'µm')}",
    }
    if core_rms_um is not None:
        readings["rays"] = f"Image of the core: RMS radius {core_rms_um:.4g} µm"
    # No word of a PSF that does not apply (Rob 261206), nor of one for a light guide (#331).
    if not psf.unavailable_reason and core_rms_um is None:
        readings["wavefront"] = f"RMS wavefront {psf.rms_wavefront_waves:.3f} waves"
        readings["image"] = f"Strehl {strehl_text(psf.strehl)}"
    if off_axis and not footprint.unavailable_reason:
        readings["field"] = field_of_view_text(footprint)
    ideal_only = report_header.ideal_lenses_only(state)
    field_names = [
        f"{field_name(index)} at {field_position_text(light)}"
        for index, light in enumerate(state.fields)
    ]
    facts = report_header.HeaderFacts(
        spot=chip_trace.spot,
        plane_note=at_plane,
        has_image=has_image,
        through_focus=through_focus,
        sweep=sweep,
        vignetting=vignetting,
        transmission=transmission,
        stop_warnings=warnings,
        has_stop=stop is not None,
        ideal_only=ideal_only,
        field_name=field_name(state.selected_field_index),
        image_spot=spot,
        field_angle_deg=math.inf if off_axis else 0.0,  # every field on the axis: judge the axis
        spots=chip_trace.spots,
        field_names=field_names,
        light_guide=state.light_guide is not None,
        phantom=phantom_run is not None,
        afocal_phantom=afocal_phantom,
        cylinders=has_cylinders(state),
        diffraction_scale=airy_scale(state),
    )
    judged_spot, judged_name = report_header.judged_spot(facts)
    parts, part_names = report_sections.parts_html(cards, readings, evaluation_section)
    generated = datetime.now().strftime("%d %B %Y, %H:%M")
    header = report_header.header_html(
        page_title,
        generated,
        raycrafter.__version__.split("+")[0],
        report_header.key_numbers(
            spot=judged_spot,
            plane_note=at_plane,
            has_image=has_image,
            summary=summary,
            f_number=f_number,
            footprint=footprint if off_axis and not footprint.unavailable_reason else None,
            sweep=sweep,
            transmission=transmission,
            ideal_only=ideal_only,
            field_name=judged_name,
            field_angle_deg=facts.field_angle_deg,
            delivered=(
                phantom_report.phantom_tile(phantom_light)
                if phantom_light is not None
                else collection_tile(collection)
            ),
            core_rms_um=core_rms_um,
            ballistic=phantom_run is not None,
            afocal_phantom=afocal_phantom,
            section_note="of the y-z section" if sections is not None else "",  # (#365)
            cylinders=facts.cylinders,
            diffraction_scale=facts.diffraction_scale,
        ),
        report_header.indicators(facts),
        "".join(chips),
        report_sections.card_ids(parts),  # no link to a card left out (it does not apply)
    )
    return report_page.page_html(
        title=page_title,
        header=header,
        notes=collimated_note + crossing_note,
        sections=parts,
        section_names=part_names,
        legend=report_linked.field_legend_html(state),
        explanation_json=explanation_json,
        scene_scripts=viewer_3d.scripts_html(model.build_scene()),
    )
