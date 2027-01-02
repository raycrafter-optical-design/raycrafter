"""How the design report speaks of the fields of a bench that scans.

Scanners make a field of every scan point, 25 for two of five angles, all with the same light. Named
"Field 0" to "Field 24" and listed one by one they fill the page and say little. So the report names
a scan point by its angles (``field_label``), sums the scan up in a line (``scan_summary_text``),
gives the numbers of its extremes only (``extreme_shares_html``), and picks scan points
from a small grid laid out as the scan (``scan_grid_html``).

A design without scanners is reported as ever: ``field_label`` is then the field's number.
"""

from __future__ import annotations

import html
import re
from dataclasses import replace

import numpy as np

from raycrafter.core import field_names, scanners
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_names import field_name, named_angles, swept_line_text
from raycrafter.core.plot_geometry import detector_fraction_text, field_position_text
from raycrafter.core.state import AnyField, ColourRule, OpticalState

FIELD_NUMBER_PATTERN = re.compile(r"\bField (\d+)\b")


def is_scan(state: OpticalState) -> bool:
    """True if every field of the design is a scan position, and there are several."""
    return len(state.fields) > 1 and all(
        scanners.is_scanned(state, light) for light in state.fields
    )


def angle_text(angle_deg: float) -> str:
    """A scan angle as the report names it: "\u221210\u00b0", "0\u00b0", "+10\u00b0"."""
    if abs(angle_deg) < 5e-4:
        return "0\u00b0"
    return f"{'+' if angle_deg > 0.0 else chr(0x2212)}{abs(angle_deg):.3g}\u00b0"


def beam_groups(state: OpticalState) -> list[list[int]]:
    """The fields of each beam that is scanned: those that differ only in their scan angles."""
    groups: dict[str, list[int]] = {}
    for index, light in enumerate(state.fields):
        beam = repr(replace(light, scan_angles_deg=(), colour=None))
        groups.setdefault(beam, []).append(index)
    return list(groups.values())


def field_label(state: OpticalState, index: int) -> str:
    """What the report calls a field: "Scan \u221210\u00b0, +5\u00b0" for a scan point (the angles in the order the
    light meets the scanners), with its number too if several beams are scanned; else "Field 0"."""
    if not is_scan(state):
        return field_name(index)
    angles = ", ".join(angle_text(angle) for _, angle in named_angles(state, state.fields[index]))
    several_beams = len(beam_groups(state)) > 1
    return f"{field_name(index)} (scan {angles})" if several_beams else f"Scan {angles}"


def label_with_position(state: OpticalState, index: int, joint: str = " at ") -> str:
    """A field's name and where it is, "Field 1 at +5.0 deg"; a scan point's name says both."""
    if is_scan(state):
        return field_label(state, index)
    return f"{field_name(index)}{joint}{field_position_text(state.fields[index])}"


def with_labels(state: OpticalState, text: str) -> str:
    """A sentence of the core, which numbers the fields as the window does, with the report's
    names in place of "Field 3"."""
    if not is_scan(state):
        return text

    def label(match: re.Match[str]) -> str:
        index = int(match.group(1))
        return field_label(state, index) if index < len(state.fields) else match.group(0)

    return FIELD_NUMBER_PATTERN.sub(label, text)


def axis_names(state: OpticalState) -> list[str]:
    """What each scanner does, in the order the light meets them: "X scan" or "Y scan", or the
    scanners' own names where x and y do not tell them apart (``field_names.axis_names``)."""
    return [
        f"{name.upper()} scan" if name in ("x", "y") else name
        for name in field_names.axis_names(state)
    ]


def swung_text(state: OpticalState, index: int) -> str:
    """What a sweep against angle turns: "Field 0 swung", or for a scan point the fast scanner,
    with where the others stand, e.g. "X scan swung, Y scan at \u221210\u00b0": the window's
    ``field_names.scan_line`` in the report's words."""
    if not is_scan(state):
        return f"{field_name(index)} swung"
    fast = scanners.fast_number(state)
    angles = named_angles(state, state.fields[index], axis_names(state))
    towards = field_names.swept_backwards(state)
    return swept_line_text(angles, [fast], angle_text, verb="swung", towards=towards)


def sweep_zero_name(state: OpticalState, index: int) -> str:
    """What angle 0 of a sweep is, for the focus there: "axial focus", or for a scan point whose
    other scanners are turned, "focus at X scan 0\u00b0, Y scan \u221210\u00b0": that is off the axis."""
    if not is_scan(state):
        return "axial focus"
    fast = scanners.fast_number(state)
    angles = [
        (name, 0.0 if number == fast else angle)
        for number, (name, angle) in enumerate(
            named_angles(state, state.fields[index], axis_names(state))
        )
    ]
    if not any(angle for _name, angle in angles):
        return "axial focus"
    places = [f"{name} {angle_text(angle)}" for name, angle in angles]
    return f"focus at {', '.join(places)}"


def swept_beam_text(state: OpticalState, index: int) -> str:
    """The beam whose crossings are looked at: "Field 0's beam scanned", or for a scan point the
    fast scanner's sweep, "The beam of the X scan, turned"."""
    if not is_scan(state):
        return f"{field_name(index)}'s beam scanned"
    return f"The beam of the {axis_names(state)[scanners.fast_number(state)]}, turned"


def scan_summary_text(state: OpticalState) -> str:
    """The scan in a line: "X scan \u00b110\u00b0, Y scan \u00b110\u00b0, 25 scan points"."""
    reaches = [
        f"{name} \u00b1{mirror.scan.max_angle_deg:.3g}\u00b0"
        for name, mirror in zip(axis_names(state), scanners.scanning_mirrors(state), strict=True)
        if mirror.scan is not None
    ]
    return ", ".join([*reaches, f"{len(beam_groups(state)[0])} scan points"])


def extreme_shares_html(
    state: OpticalState, shares: list[float], colours: list[str], ending: str = ""
) -> str:
    """The share of each field's light that lands somewhere, each in its field's colour; of a scan
    only the least and the most, or one share where they are all the same. ``ending`` follows
    each share, e.g. " inside"."""

    def entry(index: int, before: str = "") -> str:
        text = f"{before}{field_label(state, index)}: {detector_fraction_text(shares[index])}"
        return f'<span style="color:{colours[index]}">{html.escape(text)}{ending}</span>'

    if not is_scan(state):
        return " &middot; ".join(entry(index) for index in range(len(shares)))
    known = np.nan_to_num(np.asarray(shares, dtype=float), nan=0.0)
    least, most = int(np.argmin(known)), int(np.argmax(known))
    if detector_fraction_text(shares[least]) == detector_fraction_text(shares[most]):
        return f"every scan point: {html.escape(detector_fraction_text(shares[most]))}{ending}"
    return f"{entry(least, 'least at ')} &middot; {entry(most, 'most at ')}"


def colour_key(state: OpticalState) -> list[tuple[str, str]] | None:
    """What the colours of a scan stand for, as (colour, words), highest angle first: the angle of
    the scanner the fields are coloured by, or the wavelength. None where a few words cannot
    say it (no scan, several beams, colours chosen by hand)."""
    if not is_scan(state) or len(beam_groups(state)) > 1:
        return None
    colours = field_colours(state)
    if state.colour_rule == ColourRule.WAVELENGTH:
        return [(colours[0], f"{state.fields[0].wavelength_nm:g} nm")]
    if state.colour_rule != ColourRule.ANGLE:
        return None
    number = scanners.drawn_number(state)
    name = axis_names(state)[number]
    angles = {
        named_angles(state, light)[number][1]: colour
        for light, colour in zip(state.fields, colours)
    }
    return [(angles[angle], f"{name} {angle_text(angle)}") for angle in sorted(angles)[::-1]]


def scan_grid_html(state: OpticalState) -> str:
    """The scan points as a small grid for each beam, a dot for each in its colour, laid out as
    the scan: X across and Y up. Clicking a dot hides or shows its scan point in every plot and
    in the 3D view, clicking an angle at the edge does so for its whole row or column, and
    resting on either highlights them. "" for a design it cannot lay out (no scan, or more than
    two scanners)."""
    names = axis_names(state)
    if not is_scan(state) or len(names) > 2:
        return ""
    across = names.index("X scan") if "X scan" in names else 0
    up = 1 - across if len(names) == 2 else None
    colours = field_colours(state)
    beams = beam_groups(state)
    grids = "".join(
        _grid_table_html(
            state, indices, across, up, colours, _beam_caption(state, indices, len(beams))
        )
        for indices in beams
    )
    axes = names[across] + (f" across, {names[up]} up" if up is not None else "")
    return (
        '<div class="field-legend scan-legend" role="group" aria-label="Scan points">'
        f'<span class="scan-axes">Scan points<small>{html.escape(axes)}</small></span>{grids}</div>'
    )


def _beam_caption(state: OpticalState, indices: list[int], beams: int) -> str:
    """Which beam a grid is of, "Fields 25\u201349, 900 nm"; "" where there is only one."""
    if beams == 1:
        return ""
    light = state.fields[indices[0]]
    return f"Fields {min(indices)}\u2013{max(indices)}, {light.wavelength_nm:g} nm"


def _grid_table_html(
    state: OpticalState,
    indices: list[int],
    across: int,
    up: int | None,
    colours: list[str],
    caption: str,
) -> str:
    """One beam's grid. A place the scan pattern leaves out is empty."""

    def place(light: AnyField) -> tuple[float, float]:
        angles = [angle for _name, angle in named_angles(state, light)]
        return angles[across], 0.0 if up is None else angles[up]

    at = {place(state.fields[index]): index for index in indices}
    columns = sorted({x for x, _y in at})
    rows = sorted({y for _x, y in at}, reverse=True)

    def line_button(angle: float, members: list[int]) -> str:
        numbers = " ".join(str(index) for index in members)
        return (
            f'<th><button type="button" class="scan-line" data-fields="{numbers}" '
            f'title="Hide or show this line">{angle_text(angle)}</button></th>'
        )

    def dot(x: float, y: float) -> str:
        index = at.get((x, y))
        if index is None:
            return "<td></td>"
        label = html.escape(field_label(state, index), quote=True)
        return (
            f'<td><button type="button" class="field-chip scan-dot" data-field="{index}" '
            f'aria-pressed="true" aria-label="{label}" title="{label}">'
            f'<span class="swatch" style="background:{colours[index]}"></span></button></td>'
        )

    body = "".join(
        "<tr>"
        + ("" if up is None else line_button(y, [at[x, y] for x in columns if (x, y) in at]))
        + "".join(dot(x, y) for x in columns)
        + "</tr>"
        for y in rows
    )
    foot = "".join(line_button(x, [at[x, y] for y in rows if (x, y) in at]) for x in columns)
    corner = "" if up is None else "<td></td>"
    title = f"<caption>{html.escape(caption)}</caption>" if caption else ""
    return f'<table class="scan-grid">{title}<tbody>{body}<tr>{corner}{foot}</tr></tbody></table>'
