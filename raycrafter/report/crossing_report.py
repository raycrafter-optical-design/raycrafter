"""The report's card on where scanned beams cross (``raycrafter.core.beam_crossing``): what it
shows in plain words, two plots, and tables of the focal points and the crossings."""

from __future__ import annotations

import html

import numpy as np
from matplotlib.figure import Figure

from raycrafter import palette
from raycrafter.core.beam_crossing import NEAR_AXIS_DEG, BeamCrossingResult
from raycrafter.core.focal_links import ON_FOCUS_MM
from raycrafter.report.figures import figure_to_inline_svg, style_axes

FIGURE_SIZE = (13.4, 3.9)  # inches: the full width of the page
MARGINS = dict(left=0.06, right=0.99, top=0.91, bottom=0.15, wspace=0.18)
# Crossings this far apart (mm) between the near-axis beam and the widest are worth a sentence.
SPREAD_WORTH_SAYING_MM = 1.0


def crossing_body(result: BeamCrossingResult) -> str:
    """The inside of the card: findings, plots and tables."""
    findings = "".join(f"<p>{sentence}</p>" for sentence in findings_html(result))
    return (
        f'<div class="findings">{findings}</div>'
        f"{figure_to_inline_svg(draw_beam_crossing(result))}"
        f'<div class="tables">{_focal_table(result)}{_crossing_table(result)}</div>'
    )


def top_note_html(result: BeamCrossingResult) -> str:
    """The note at the top of the report that leads to the card; "" if nothing needs saying."""
    if result.pivot_is_off_focus:
        pivot = result.offsets[0]
        said = (
            f"The {html.escape(pivot.plane.lower())} is {_beside(pivot.offset_mm)} {pivot.target}, so the "
            "beams do not cross where a 4f relay would have them"
        )
    elif result.moves_noticeably:
        said = "The beam does not stay still as it is scanned"
    else:
        return ""
    return (
        f'<p class="warning">{html.escape(said)}: see '
        '<a href="#beam-crossing">Where the beams cross</a>.</p>'
    )


def findings_html(result: BeamCrossingResult) -> list[str]:
    """What the numbers mean, a short paragraph each (HTML; what needs attention is bold)."""
    findings = []
    crossing = result.crossing_z_mm
    near = crossing[result.index_of(NEAR_AXIS_DEG)]
    rear = result.rear_focal

    if result.offsets:
        assert rear is not None  # known together with the offsets
        pivot = result.offsets[0]
        where = f"F′ of {html.escape(rear.owner)} (z = {rear.z_mm:.1f} mm)"
        target = html.escape(pivot.target)
        near_text = _near_axis_text(near, rear.z_mm)
        if pivot.is_on_it:
            text = f"The {html.escape(pivot.plane.lower())} is on {target}, as in a 4f relay: {near_text}"
            if abs(near - rear.z_mm) > ON_FOCUS_MM:
                text += " The small difference comes from aberration across the beam's width."
            findings.append(text)
        else:
            findings.append(
                f"<b>The {html.escape(pivot.plane.lower())} is {_beside(pivot.offset_mm)} {target}.</b> "
                f"In a 4f relay it is on that point, and the beams cross at {where}. "
                f"As it is, {near_text}"
            )

    widest = result.angles_deg[-1]
    far = crossing[-1]
    if abs(far - near) > SPREAD_WORTH_SAYING_MM:
        findings.append(
            f"<b>The beams do not all cross at one plane.</b> Near the axis they cross at "
            f"z = {near:.1f} mm, but the beam at {widest:g}° crosses at z = {far:.1f} mm. "
            "The lenses cause this (spherical aberration of the pupil), so no single plane "
            "holds every beam still."
        )

    planes = [("on the image plane", result.image_z_mm)]
    if rear is not None and abs(rear.z_mm - result.image_z_mm) > ON_FOCUS_MM:
        planes.append((f"at F′ of {rear.owner}", rear.z_mm))
    shifts = [
        f"by up to <b>{result.max_shift_mm(z):.2f} mm</b> {html.escape(name)} (z = {z:.1f} mm; "
        f"{100 * result.max_shift_mm(z) / result.beam_diameter_mm(z):.0f}% of the beam's width "
        "there)"
        for name, z in planes
    ]
    text = f"Scanning from 0 to {widest:g}° moves the beam's centre {' and '.join(shifts)}."
    best = result.least_shift_z_mm
    if np.isfinite(best):
        text += (
            f" It moves least at z = {best:.1f} mm, by up to {result.max_shift_mm(best):.2f} mm."
        )
    findings.append(text)

    if np.any(result.share_through < result.share_through[0] - 0.005):
        findings.append(
            "<b>Part of the beam is cut off at some angles</b>, which also moves its centre."
        )
    return findings


def draw_beam_crossing(result: BeamCrossingResult) -> Figure:
    """Left: each beam's centre near where they cross, seen from the side. Right: how far the
    centre is from the axial beam's against scan angle, on the planes that matter."""
    figure = Figure(figsize=FIGURE_SIZE)
    figure.subplots_adjust(**MARGINS)
    side, shift = figure.subplots(1, 2)
    _draw_side(side, result)
    _draw_shift(shift, result)
    return figure


def _planes(result: BeamCrossingResult) -> list[tuple[str, float, str, str]]:
    """The planes to mark: (name, z, colour, line style)."""
    planes = [("image plane", result.image_z_mm, palette.IMAGE, "-")]
    rear = result.rear_focal
    if rear is not None:
        if abs(rear.z_mm - result.image_z_mm) <= ON_FOCUS_MM:
            planes = [("image plane, on F′", result.image_z_mm, palette.IMAGE, "-")]
        else:
            planes.append(("F′", rear.z_mm, palette.KEY_PLANE, "--"))
    if np.isfinite(result.least_shift_z_mm):
        planes.append(("least movement", result.least_shift_z_mm, palette.TEXT_MUTED, ":"))
    return planes


def _draw_side(axes, result: BeamCrossingResult) -> None:
    style_axes(axes)
    axes.set_xlabel("z (mm)")
    axes.set_ylabel("beam centre (mm)")
    axes.set_title("Beam centres where they cross", fontsize=10, color=palette.TEXT)
    crossing = result.crossing_z_mm
    wanted = [z for _name, z, _colour, _style in _planes(result)]
    wanted += [
        crossing[result.index_of(angle)]
        for angle in result.field_angles_deg
        if np.isfinite(crossing[result.index_of(angle)])
    ]
    margin = max(20.0, 0.2 * (max(wanted) - min(wanted)))
    # Behind the lenses only: in front of the last one the beams are not these straight lines.
    low = max(min(wanted) - margin, result.last_lens_z_mm)
    high = max(max(wanted) + margin, low + 2 * margin)
    z = np.array([low, high])

    axes.axhline(0.0, color=palette.TEXT, linewidth=1, label="0°")
    for number, angle in enumerate(result.field_angles_deg):
        index = result.index_of(angle)
        height = result.centre_mm - result.centre_mm[0]
        slope = result.slope - result.slope[0]
        colour = palette.LOSS_COLOURS[number % len(palette.LOSS_COLOURS)]
        line = height[index] + slope[index] * (z - result.image_z_mm)
        axes.plot(z, line, color=colour, linewidth=1.8, label=f"{angle:g}°")
    for name, plane_z, colour, style in _planes(result):
        axes.axvline(plane_z, color=colour, linestyle=style, linewidth=1.8, label=name)
    axes.set_xlim(low, high)
    axes.legend(frameon=False, fontsize=8, labelcolor=palette.TEXT, ncols=2)


def _draw_shift(axes, result: BeamCrossingResult) -> None:
    style_axes(axes)
    axes.set_xlabel("optical scan angle (deg)")
    axes.set_ylabel("beam centre from on-axis (mm)")
    axes.set_title("Movement of the beam on each plane", fontsize=10, color=palette.TEXT)
    axes.axhline(0.0, color=palette.FAINT, linewidth=1)
    for name, plane_z, colour, style in _planes(result):
        axes.plot(
            result.angles_deg,
            result.centre_at(plane_z),
            color=colour,
            linestyle=style,
            linewidth=2,
            label=f"{name} (z = {plane_z:.1f})",
        )
    axes.legend(frameon=False, fontsize=8, labelcolor=palette.TEXT)


def _near_axis_text(near_mm: float, rear_z_mm: float) -> str:
    """Where beams near the axis cross, relative to F' (the end of a sentence)."""
    if not np.isfinite(near_mm):
        return "beams near the axis leave parallel to it and cross nowhere."
    offset = near_mm - rear_z_mm
    if abs(offset) <= ON_FOCUS_MM:
        return f"beams near the axis cross at F′ (z = {near_mm:.1f} mm)."
    return (
        f"beams near the axis cross at z = {near_mm:.1f} mm, {_beside(offset)} F′ "
        f"(z = {rear_z_mm:.1f} mm)."
    )


def _beside(offset_mm: float) -> str:
    """ "9.17 mm in front of" or "9.17 mm behind", light travelling towards larger z."""
    return f"{abs(offset_mm):.2f} mm {'behind' if offset_mm > 0 else 'in front of'}"


def _focal_table(result: BeamCrossingResult) -> str:
    """How far each plane of the relay is from its focal point; nothing for other designs."""
    if not result.offsets:
        return ""
    rows = []
    for each in result.offsets:
        apart = "on it" if each.is_on_it else f"{_beside(each.offset_mm)} it"
        rows.append(
            f"<tr><td>{html.escape(each.plane)} (z = {each.z_mm:.2f})</td>"
            f"<td>{html.escape(each.target)} (z = {each.target_z_mm:.2f})</td>"
            f"<td>{apart}</td></tr>"
        )
    return (
        '<table class="data"><tr><th>Plane</th><th>In a 4f relay, on</th><th>Here</th></tr>'
        + "".join(rows)
        + "</table>"
    )


def _crossing_table(result: BeamCrossingResult) -> str:
    """Where the beam at each angle crosses the on-axis beam."""
    crossing = result.crossing_z_mm
    rows = []
    near = (min(NEAR_AXIS_DEG, result.angles_deg[-1]), "near the axis")
    listed = [near] + [(angle, f"{angle:g}°") for angle in result.field_angles_deg]
    for angle, name in listed:
        z = crossing[result.index_of(angle)]
        if not result.share_through[result.index_of(angle)]:
            where = "no light gets through"
        elif not np.isfinite(z):
            where = "nowhere (parallel to it)"
        else:
            where = f"{z:.1f} mm" + (" (virtual)" if z < result.last_lens_z_mm else "")
        rows.append(f"<tr><td>{name}</td><td>{where}</td></tr>")
    return (
        '<table class="data"><tr><th>Beam angle</th><th>Crosses the on-axis beam at z</th></tr>'
        + "".join(rows)
        + "</table>"
    )
