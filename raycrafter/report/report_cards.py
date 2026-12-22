"""The building blocks of the HTML report's page: a card, an analysis card, a summary tile, and
the cards and descriptions that ``html_report.build_report_html`` puts together.
"""

from __future__ import annotations

import html
from collections.abc import Callable
from typing import Any

from matplotlib.figure import Figure

from raycrafter.core.analysis import StopSetValues
from raycrafter.core.beam_crossing import BeamCrossingResult
from raycrafter.core.element_drawing import black_box_side_text
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.light_guide_image import CoreImage
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    colour_spot_text,
    field_name,
    field_position_text,
    focal_shift_text,
    psf_text,
)
from raycrafter.core.state import (
    AnyElement,
    AnyField,
    ObjectPoint,
    OpticalState,
    PlacedLens,
)
from raycrafter.report import (
    chart_specs,
    figures,
)
from raycrafter.report.crossing_report import crossing_body
from raycrafter.report.polychromatic_figures import (
    draw_colour_mtf,
    draw_colour_spot,
    draw_focal_shift,
)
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
