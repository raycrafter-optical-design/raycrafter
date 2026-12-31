"""The report's tiles and cards for the glass: transmission (#88) and pulse dispersion (#87).

The transmission card gives each lens's coating, reflection, absorption and the share it passes
(one row per lens, not per surface: RayCrafter works with whole lenses); the dispersion card each
piece of glass's GDD; both give their totals against wavelength. A design with no lens of real
glass has none.

A microscope objective's own losses are left out of the transmission unless the reader ticks a box on
the card (#429): its coatings are rarely known (``objective_to_leave_out``).
"""

from __future__ import annotations

import html

from raycrafter.core.dispersion import DispersionResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.core.polarisation import SHARE_NAME, PolarisationResult, share_words
from raycrafter.core.state import OpticalState
from raycrafter.core.transmission import (
    COATED,
    UNCOATED_SURFACE,
    SurfaceLoss,
    TransmissionResult,
    objective_to_leave_out,
)
from raycrafter.lenscatalog.catalog import COATING_NOT_STATED, UNCOATED
from raycrafter.report import chart_specs, figures, glass_figures
from raycrafter.report.scan_fields import field_label

# The input pulse durations (fs) the report gives the output durations of.
EXAMPLE_PULSES_FS = (50.0, 100.0, 150.0)


def _share_left(polarisation: PolarisationResult) -> str:
    """What wave plates, polarisers and cubes leave of the light, with its range if it has one."""
    return share_words(polarisation.share, polarisation.share_range)


def glass_chips(
    result: TransmissionResult, dispersion: DispersionResult, objective_left_out: bool = False
) -> list[tuple[str, str]]:
    """The (label, value) tiles for the top of the page; none with no glass to speak of."""
    if not dispersion.pieces and not dispersion.black_boxes:
        return []
    chips = []
    # A black box without measured data has a GDD (from its surrogate) but no transmission (#289).
    if not result.unavailable_reason:
        label = "Glass and coating transmission"
        if objective_left_out or result.objectives_not_counted:
            label += " (objective not counted)"
        chips.append((label, percent_text(result.glass_and_coatings)))
    if result.polarisation is not None:  # (#592)
        chips.append((SHARE_NAME, _share_left(result.polarisation)))
    if not dispersion.unavailable_reason:
        label = "Glass GDD"
        if dispersion.objectives_not_counted:
            label += " (objective not counted)"
        chips.append((label, html.escape(gdd_text(dispersion.gdd_fs2))))
    return chips


def glass_cards(model: OpticalModel) -> list[dict]:
    """The two cards, as keyword arguments of ``report_cards.card_html``. A card whose numbers
    were not calculated is left out, and so is its spectrum (Rob 261206): none for a design
    with no real glass, and no transmission card for a black box without measured data,
    whose GDD still comes from its surrogate (#289)."""
    if all(lens.is_paraxial for lens in model.state.lenses):
        return []
    objective = objective_to_leave_out(model.state)
    result = model.compute_transmission(objective)
    dispersion = model.compute_dispersion()
    cards = []
    if not result.unavailable_reason:
        cards.append(_transmission_card(model, result, objective))
    if not dispersion.unavailable_reason:
        cards.append(_dispersion_card(model, dispersion))
    return cards


def _transmission_card(
    model: OpticalModel, result: TransmissionResult, objective: frozenset[int]
) -> dict:
    """The transmission card, with its spectrum. ``result`` is without the elements of
    ``objective``; if there are any, a checkbox shows it with them instead."""
    body = _transmission_body(model, result, objective)
    subtitle = f"{_field_name(model.state, result)}: {percent_text(result.total)} gets through"
    if result.polarisation is not None:
        subtitle += ", with the share left by polarisation"
    if objective or result.objectives_not_counted:
        subtitle += ", the objective not counted"
    if objective:
        with_objective = model.compute_transmission()
        if with_objective.unavailable_reason:
            body += figures.notes_html(
                [f"The objective cannot be counted: {with_objective.unavailable_reason}"]
            )
        else:
            total = percent_text(with_objective.total)
            if with_objective.objectives_not_counted:  # a tick cannot bring this one in
                total += " (the datasheet objective's own losses are not known)"
            # The style sheet shows one of the two blocks after the checkbox (report.css).
            body = (
                '<input type="checkbox" class="count-objective" id="count-objective">'
                '<label for="count-objective">Count the objective</label>'
                f'<div class="objective-left-out">{body}</div>'
                f'<div class="objective-counted"><p>With the objective: {total} gets through</p>'
                f"{_transmission_body(model, with_objective, frozenset())}</div>"
            )
    return dict(
        key="transmission",
        title="Glass and coating transmission",
        subtitle_html=subtitle,
        body=body,
        width_class="span-3",
    )


def _transmission_body(
    model: OpticalModel, result: TransmissionResult, leave_out: frozenset[int]
) -> str:
    """The card's spectrum, table and notes, without the elements ``leave_out``."""
    wavelength_nm = result.wavelength_nm
    spectrum = model.compute_transmission_spectrum(leave_out)
    plot = chart_specs.plot_html(
        chart_specs.transmission_chart(spectrum, wavelength_nm),
        lambda: glass_figures.draw_transmission(spectrum, wavelength_nm),
    )
    notes = list(dict.fromkeys(result.notes + spectrum.notes))
    return plot + _transmission_table(result) + figures.notes_html(notes)


def _dispersion_card(model: OpticalModel, dispersion: DispersionResult) -> dict:
    """The pulse dispersion card, with its spectrum."""
    wavelength_nm = dispersion.wavelength_nm
    spectrum = model.compute_dispersion_spectrum()
    body = chart_specs.plot_html(
        chart_specs.dispersion_chart(spectrum, wavelength_nm),
        lambda: glass_figures.draw_dispersion(spectrum, wavelength_nm),
    )
    notes = list(dict.fromkeys(dispersion.notes + spectrum.notes))
    subtitle = (
        f"{_field_name(model.state, dispersion)}: {html.escape(gdd_text(dispersion.gdd_fs2))}"
    )
    if dispersion.objectives_not_counted:
        subtitle += ", the objective not counted"
    return dict(
        key="dispersion",
        title="Pulse dispersion",
        subtitle_html=subtitle,
        body=body + _dispersion_table(dispersion) + figures.notes_html(notes),
        width_class="span-3",
    )


def _field_name(state: OpticalState, result: TransmissionResult | DispersionResult) -> str:
    return f"{field_label(state, result.field_index)} ({result.wavelength_nm:g} nm), along its central ray"


def _table(headings: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(heading)}</th>" for heading in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _transmission_table(result: TransmissionResult) -> str:
    """One row per lens (RayCrafter works with whole lenses, and a reader can act only on a
    lens): its coating, the share its surfaces reflect, the share its glass absorbs, and the
    share that passes. Then any measured black box and filled gap."""
    rows = []
    for lens in result.lenses:
        surfaces = [each for each in result.surfaces if each.element_index == lens.element_index]
        pieces = [each for each in result.pieces if each.element_index == lens.element_index]
        absorbed = f"{100 * (1 - lens.glass):.2f}%"
        if any(not piece.has_data for piece in pieces):
            absorbed += " (no data for some glass)"
        rows.append(
            [
                lens.lens_name,
                coating_text(surfaces),
                f"{100 * (1 - lens.surfaces):.2f}%",
                absorbed,
                f"{100 * lens.total:.2f}%",
            ]
        )
    for box in result.black_boxes:  # measured for the whole box (#289)
        rows.append([box.lens_name, "whole box", "", "", percent_text(box.transmission)])
    if result.polarisation is not None:  # (#592); the polarisation card says where it goes
        left = _share_left(result.polarisation)
        rows.append([SHARE_NAME, "", "", "", left])
    for medium in result.media:  # the filled gaps (#188)
        absorbed = f"{100 * (1 - medium.internal_transmission):.2f}%"
        if not medium.has_data:
            absorbed = "no data"
        rows.append(
            [
                f"{medium.lens_name}, {medium.length_mm:.2f} mm",
                "",
                "",
                absorbed,
                percent_text(medium.internal_transmission),
            ]
        )
    rows += [[name, "", "", "", "not counted"] for name in result.objectives_not_counted]
    return _table(["Lens", "Coating", "Reflected", "Absorbed", "Passes"], rows)


def coating_text(surfaces: list[SurfaceLoss]) -> str:
    """What the report says of a lens's coating, from its surfaces' losses: its coating's name,
    or why its faces are taken as bare glass. Cemented faces and faces in a medium do not
    count (a coating is designed for air)."""
    in_air = [each for each in surfaces if each.kind in (COATED, UNCOATED_SURFACE)]
    if not in_air:  # wholly in a medium (or cemented only): a coating is designed for air
        return "In a medium: taken as uncoated" if surfaces else ""
    coating = in_air[0].coating  # a lens's faces in air all have its coating, or none
    if in_air[0].kind == COATED:
        return coating
    if coating == UNCOATED:
        return "Uncoated"
    if coating in ("", COATING_NOT_STATED):
        return "Assumed uncoated (coating unknown)"
    return f"{coating}: no reflectance value here, taken as uncoated"


def _dispersion_table(result: DispersionResult) -> str:
    rows = [
        [
            piece.lens_name,
            piece.glass,
            f"{piece.length_mm:.2f}",
            f"{piece.gvd_fs2_per_mm:.1f}",
            f"{piece.gdd_fs2:.0f}",
        ]
        for piece in result.pieces + result.media
    ]
    rows += [  # a black box: from its surrogate's optical path, no glass or path to list
        [box.lens_name, "black box (surrogate)", "", "", f"{box.gdd_fs2:.0f}"]
        for box in result.black_boxes
    ]
    rows += [[name, "", "", "", "not counted"] for name in result.objectives_not_counted]
    total_name = "All lenses and media" if result.media else "All lenses"
    rows.append([total_name, "", "", "", f"{result.gdd_fs2:.0f}"])
    pulses = ", ".join(
        f"{input_fs:g} fs → {result.pulse_duration_fs(input_fs):.0f} fs"
        for input_fs in EXAMPLE_PULSES_FS
    )
    if result.objectives_not_counted:
        pulses += " (the objective comes on top)"
    return _table(["Lens", "Glass", "Path (mm)", "GVD (fs²/mm)", "GDD (fs²)"], rows) + (
        f'<p class="pulses">An unchirped Gaussian pulse leaves lengthened: {html.escape(pulses)}'
        "</p>"
    )
