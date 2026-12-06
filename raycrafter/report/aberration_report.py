"""The report's cards for the aberrations in depth (#229): the wavefront map and OPD fan, the
encircled energy, the angle of incidence against image height, and the Seidel coefficients.

They are in the report only for now (not in the window), so they are computed from the bench
state here rather than through ``OpticalModel``.
"""

from __future__ import annotations

import html

import numpy as np

from raycrafter.core.encircled_energy import compute_encircled_energy
from raycrafter.core.fold_path import image_orientation_text
from raycrafter.core.plot_geometry import field_name, unaimable_sweep_text
from raycrafter.core.seidel import TERM_NAMES, TERM_TITLES, SeidelResult, compute_seidel
from raycrafter.core.state import OpticalState
from raycrafter.core.telecentricity import compute_incident_angles
from raycrafter.core.wavefront_map import compute_opd_fan, compute_wavefront_map
from raycrafter.report import aberration_figures, chart_specs, figures

UNAVAILABLE_SUBTITLE = "Not available for this design"


def wavefront_detail_cards(state: OpticalState) -> list[dict]:
    """The wavefront map and OPD fan, then the encircled energy and the angle of incidence,
    two to a row, as keyword arguments of ``html_report.card_html``."""
    return [
        _wavefront_map_card(state),
        _opd_fan_card(state),
        _encircled_energy_card(state),
        _incident_angle_card(state),
    ]


def seidel_card(state: OpticalState) -> dict:
    """The Seidel diagram across the page, with a table of the coefficients below it."""
    result = compute_seidel(state)
    title = "Seidel coefficients"
    if result.unavailable_reason:
        return _unavailable("seidel", title, result.unavailable_reason)
    short, long = result.colour_wavelengths_nm
    colour = (
        f"colour between {short:g} and {long:g} nm"
        if long > short
        else "one wavelength, so no colour terms"
    )
    subtitle = (
        f"Full field {html.escape(result.full_field)} &middot; {field_name(state.selected_field_index)}'s "
        f"pupil at {result.wavelength_nm:g} nm &middot; {colour}"
    )
    body = figures.figure_to_inline_svg(aberration_figures.draw_seidel(result)) + _seidel_tables(
        result
    )
    return dict(key="seidel", title=title, subtitle_html=subtitle, body=body, width_class="span-6")


def _unavailable(key: str, title: str, reason: str, width_class: str = "span-6") -> dict:
    """A card that only says why its analysis means nothing for this design."""
    body = f'<p class="unavailable">{html.escape(reason)}</p>'
    return dict(
        key=key, title=title, subtitle_html=UNAVAILABLE_SUBTITLE, body=body, width_class=width_class
    )


def _with_orientation(state: OpticalState, subtitle_html: str) -> str:
    """A subtitle with the sentence about a mirrored image, if the folds make it so (as
    ``html_report.with_orientation``, which cannot be imported here: it imports this module)."""
    note = image_orientation_text(state)
    return f"{subtitle_html} &middot; {html.escape(note)}" if note else subtitle_html


def _wavefront_map_card(state: OpticalState) -> dict:
    result = compute_wavefront_map(state)
    title = "Wavefront map"
    if result.unavailable_reason:
        return _unavailable("wavefront_map", title, result.unavailable_reason, "span-3")
    against = " &middot; against a plane wave" if result.collimated else ""
    subtitle = (
        f"{field_name(result.field_index)}, {result.wavelength_nm:g} nm &middot; "
        f"P-V {result.peak_to_valley_waves:.3g} waves &middot; RMS {result.rms_waves:.3g} "
        f"({result.rms_without_tilt_waves:.3g} without tilt){against}"
    )
    body = figures.figure_to_inline_svg(aberration_figures.draw_wavefront_map(result))
    return dict(
        key="wavefront_map",
        title=title,
        subtitle_html=_with_orientation(state, subtitle),
        body=body,
        width_class="span-3",
    )


def _opd_fan_card(state: OpticalState) -> dict:
    result = compute_opd_fan(state)
    title = "OPD fan"
    if result.unavailable_reason:
        return _unavailable("opd_fan", title, result.unavailable_reason, "span-3")
    against = " &middot; against a plane wave" if result.collimated else ""
    subtitle = (
        f"{field_name(result.field_index)}, at every wavelength of the design &middot; "
        f"from the chief ray{against}"
    )
    body = figures.figure_to_inline_svg(aberration_figures.draw_opd_fan(result))
    return dict(key="opd_fan", title=title, subtitle_html=subtitle, body=body, width_class="span-3")


def _encircled_energy_card(state: OpticalState) -> dict:
    result = compute_encircled_energy(state)
    title = "Encircled energy"
    if result.unavailable_reason:
        return _unavailable("encircled_energy", title, result.unavailable_reason, "span-3")
    curve = "diffraction" if result.diffraction.size else "geometric"
    parts = [f"{field_name(result.field_index)}, {result.wavelength_nm:g} nm"]
    for share in (0.5, 0.8):
        radius = result.radius_for_share_um(share, curve)
        limit = result.radius_for_share_um(share, "limit")
        if np.isfinite(radius):
            perfect = f" (perfect lens {limit:.3g})" if np.isfinite(limit) else ""
            parts.append(f"{share:.0%} within {radius:.3g} µm{perfect}")
    body = chart_specs.plot_html(
        chart_specs.encircled_energy_chart(
            result, aberration_figures.encircled_energy_view_um(result)
        ),
        lambda: aberration_figures.draw_encircled_energy(result),
    ) + figures.notes_html(result.notes)
    return dict(
        key="encircled_energy",
        title=title,
        subtitle_html=" &middot; ".join(parts),
        body=body,
        width_class="span-3",
    )


def _incident_angle_card(state: OpticalState) -> dict:
    result = compute_incident_angles(state)
    title = "Angle of incidence against image height"
    if result.unavailable_reason:
        return _unavailable("incident_angles", title, result.unavailable_reason, "span-3")
    parts = [f"{field_name(result.field_index)} swung"]
    largest = result.largest_chief_angle_deg
    if np.isfinite(largest):
        parts.append(f"chief ray within {largest:.3g}° of the normal")
    warning = unaimable_sweep_text(result.unaimable_angles_deg)
    if warning:
        parts.append(f"<b>{html.escape(warning)}</b>")
    body = figures.figure_to_inline_svg(aberration_figures.draw_incident_angles(result))
    return dict(
        key="incident_angles",
        title=title,
        subtitle_html=" &middot; ".join(parts),
        body=body,
        width_class="span-3",
    )


def _seidel_tables(result: SeidelResult) -> str:
    """The coefficients of every surface and their sums (mm), and the wavefront coefficients
    of the sums (waves)."""
    head = "".join(f'<th title="{TERM_TITLES[name]}">{name}</th>' for name in TERM_NAMES)
    rows = [
        f"<tr><td>{html.escape(label)}</td>"
        + "".join(f"<td>{value:+.3e}</td>" for value in values)
        + "</tr>"
        for label, values in zip(result.surface_labels, result.terms)
    ]
    rows.append(
        "<tr><td><b>Sum</b></td>"
        + "".join(f"<td><b>{value:+.3e}</b></td>" for value in result.sums)
        + "</tr>"
    )
    coefficients = result.wavefront_coefficients_waves
    wave_head = "".join(f"<th>{name}</th>" for name in coefficients)
    wave_row = "".join(f"<td>{value:+.4g}</td>" for value in coefficients.values())
    return (
        '<div class="tables">'
        f'<table class="data numbers full-row"><tr><th>Surface (mm)</th>{head}</tr>'
        f"{''.join(rows)}</table>"
        f'<table class="data numbers"><tr><th>Waves at {result.wavelength_nm:g} nm</th>{wave_head}</tr>'
        f"<tr><td>of the sums</td>{wave_row}</tr></table>"
        "</div>"
    )
