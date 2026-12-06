"""The report's tiles and cards for the glass: transmission (#88) and pulse dispersion (#87).

The cards give each surface's reflection, each piece of glass's absorption and GDD, and both
totals against wavelength. A design with no lens of real glass has none.
"""

from __future__ import annotations

import html

from raycrafter.core.dispersion import DispersionResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import gdd_text, percent_text
from raycrafter.core.transmission import TransmissionResult
from raycrafter.report import chart_specs, figures, glass_figures

# The input pulse durations (fs) the report gives the output durations of.
EXAMPLE_PULSES_FS = (50.0, 100.0, 150.0)


def glass_chips(result: TransmissionResult, dispersion: DispersionResult) -> list[tuple[str, str]]:
    """The (label, value) tiles for the top of the page; none with no glass to speak of."""
    if not dispersion.pieces and not dispersion.black_boxes:
        return []
    return [
        ("Transmission", percent_text(result.total)),
        ("Glass GDD", html.escape(gdd_text(dispersion.gdd_fs2))),
    ]


def glass_cards(model: OpticalModel) -> list[dict]:
    """The two cards, as keyword arguments of ``html_report.card_html``; none for a design
    with no real glass."""
    if all(lens.is_paraxial for lens in model.state.lenses):
        return []
    result = model.compute_transmission()
    dispersion = model.compute_dispersion()
    wavelength_nm = result.wavelength_nm
    field_name = f"Field {result.field_index} ({wavelength_nm:g} nm), along its central ray"
    spectrum = model.compute_transmission_spectrum()
    dispersion_spectrum = model.compute_dispersion_spectrum()
    transmission_body = chart_specs.plot_html(
        chart_specs.transmission_chart(spectrum, wavelength_nm),
        lambda: glass_figures.draw_transmission(spectrum, wavelength_nm),
    )
    dispersion_body = chart_specs.plot_html(
        chart_specs.dispersion_chart(dispersion_spectrum, wavelength_nm),
        lambda: glass_figures.draw_dispersion(dispersion_spectrum, wavelength_nm),
    )
    # Each on its own: a black box (#289) has a GDD from its surrogate but no transmission.
    if result.unavailable_reason:
        transmission_title = html.escape(result.unavailable_reason)
        transmission_table = ""
    else:
        transmission_title = f"{field_name}: {percent_text(result.total)} gets through"
        transmission_table = _transmission_table(result)
    if dispersion.unavailable_reason:
        dispersion_title = html.escape(dispersion.unavailable_reason)
        dispersion_table = ""
    else:
        dispersion_title = f"{field_name}: {html.escape(gdd_text(dispersion.gdd_fs2))}"
        dispersion_table = _dispersion_table(dispersion)
    return [
        dict(
            key="transmission",
            title="Transmission",
            subtitle_html=transmission_title,
            body=transmission_body
            + transmission_table
            + figures.notes_html(list(dict.fromkeys(result.notes + spectrum.notes))),
            width_class="span-3",
        ),
        dict(
            key="dispersion",
            title="Pulse dispersion",
            subtitle_html=dispersion_title,
            body=dispersion_body
            + dispersion_table
            + figures.notes_html(list(dict.fromkeys(dispersion.notes + dispersion_spectrum.notes))),
            width_class="span-3",
        ),
    ]


def _table(headings: list[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{html.escape(heading)}</th>" for heading in headings)
    body = "".join(
        "<tr>" + "".join(f"<td>{html.escape(cell)}</td>" for cell in row) + "</tr>" for row in rows
    )
    return f'<table class="data"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table>'


def _transmission_table(result: TransmissionResult) -> str:
    """Each lens's surfaces and glass in the order the light meets them, then its total."""
    rows = []
    for lens in result.lenses:
        steps = [
            (
                surface.surface_number,
                0,
                f"surface {surface.surface_number}, {surface.kind}",
                f"{100 * surface.reflectance:.2f}% reflected",
            )
            for surface in result.surfaces
            if surface.element_index == lens.element_index
        ]
        # A piece of glass follows the surface it is behind.
        numbers = sorted(step[0] for step in steps)
        pieces = [p for p in result.pieces if p.element_index == lens.element_index]
        for number, piece in zip(numbers, pieces):
            lost = f"{100 * (1 - piece.internal_transmission):.2f}% absorbed"
            if not piece.has_data:
                lost = "no absorption data"
            steps.append((number, 1, f"{piece.glass}, {piece.length_mm:.2f} mm", lost))
        rows += [[lens.lens_name, what, loss] for _n, _o, what, loss in sorted(steps)]
        rows.append([lens.lens_name, "whole lens", f"{percent_text(lens.total)} passes"])
    for box in result.black_boxes:  # measured for the whole box (#289)
        rows.append(
            [box.lens_name, "whole box, measured", f"{percent_text(box.transmission)} passes"]
        )
    for medium in result.media:  # the filled gaps (#188)
        lost = f"{100 * (1 - medium.internal_transmission):.2f}% absorbed"
        if not medium.has_data:
            lost = "no absorption data"
        rows.append([medium.lens_name, f"{medium.length_mm:.2f} mm", lost])
    return _table(["Lens", "Along the light", "Loss"], rows)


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
    total_name = "All lenses and media" if result.media else "All lenses"
    rows.append([total_name, "", "", "", f"{result.gdd_fs2:.0f}"])
    pulses = ", ".join(
        f"{input_fs:g} fs → {result.pulse_duration_fs(input_fs):.0f} fs"
        for input_fs in EXAMPLE_PULSES_FS
    )
    return _table(["Lens", "Glass", "Path (mm)", "GVD (fs²/mm)", "GDD (fs²)"], rows) + (
        f'<p class="pulses">An unchirped Gaussian pulse leaves lengthened: {html.escape(pulses)}'
        "</p>"
    )
