"""What a field is called, and which line a sweep of it follows.

Fields are numbered from 0 (``field_name``), as the Python API and the agents' tools number them.
On a bench that scans the number says nothing of where the field is, so the window's lists and plot
titles add its scan angles (``field_title``, #645): "Field 1: x=-10.00°, y=0.00°".

A sweep against angle turns the fast scanner and leaves the others where the selected field has
them. Its 0 is then not the middle of the scan, unless they stand at 0, so the plots of sweeps say
which line they follow (``scan_line``): "x swept, y at -10.00°".

**x and y** (``axis_names``) are the directions in which the scanners move the beam, unfolded
(``scanners.scan_direction``). Where that says too little, as two scanners move it the same way or one
moves it at a slant, all go by their mirrors' names. The sign is that of the scan angle as it is set
(``BeamField.scan_angles_deg``): a scanner that sends the light on to -y turns it towards -y at a
positive angle.

The web report's wording (``report.scan_fields``) is made from the same functions. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from raycrafter.core import scanners
from raycrafter.core.state import AnyField, OpticalState

# A scanner is called x or y if it moves the beam within this angle of that axis.
NEAR_AXIS_DEG = 30.0


def field_name(field_index: int) -> str:
    """What a field is called by its number alone, e.g. ``"Field 0"``."""
    return f"Field {field_index}"


def angle_text(angle_deg: float) -> str:
    """A scan angle to two decimal places, e.g. "-10.00°"; never "-0.00°"."""
    return f"{round(angle_deg, 2) + 0.0:.2f}\N{DEGREE SIGN}"


def axis_names(state: OpticalState) -> list[str]:
    """What each scanner is called, in the order the light meets them: "x" or "y", the direction
    in which it moves the beam; or the mirrors' own names where two move it the same way, or one
    is further than ``NEAR_AXIS_DEG`` from both. Mirrors of one name are numbered."""
    mirrors = scanners.scanning_mirrors(state)
    letters = []
    for mirror in mirrors:
        along_x, along_y = (abs(part) for part in scanners.scan_direction(mirror))
        off_axis_deg = math.degrees(math.atan2(min(along_x, along_y), max(along_x, along_y)))
        if off_axis_deg <= NEAR_AXIS_DEG + 1e-9:
            letters.append("x" if along_x > along_y else "y")
    if len(set(letters)) == len(mirrors):
        return letters
    names = [mirror.name for mirror in mirrors]
    return [
        f"{name} {names[:number].count(name) + 1}" if names.count(name) > 1 else name
        for number, name in enumerate(names)
    ]


def scan_position_text(state: OpticalState, light: AnyField) -> str:
    """A scan position, e.g. "x=-10.00°, y=0.00°"; "" for a field that no scanner turns."""
    if not scanners.is_scanned(state, light):
        return ""
    angles = zip(axis_names(state), light.scan_angles_deg)
    return ", ".join(f"{name}={angle_text(angle)}" for name, angle in angles)


def field_title(state: OpticalState, field_index: int) -> str:
    """What the window calls a field: its number and, for a scan position, its scan angles, with
    the wavelength if the design has more than one: "Field 1: x=-10.00°, y=0.00°, 920 nm"."""
    name = field_name(field_index)
    light = state.fields[field_index]
    where = scan_position_text(state, light)
    if not where:
        return name
    several_colours = len({each.wavelength_nm for each in state.fields}) > 1
    return f"{name}: {where}" + (f", {light.wavelength_nm:g} nm" if several_colours else "")


def titled(name: str, text: str) -> str:
    """A plot's title: a field's name, then what the plot says of it: "Field 1: Strehl 0.93", or
    after a name with a colon of its own, "Field 1: x=-10.00°, y=0.00° · Strehl 0.93"."""
    return f"{name} \N{MIDDLE DOT} {text}" if ":" in name else f"{name}: {text}"


def swept_line_text(
    light: AnyField,
    swept: Sequence[int],
    names: Sequence[str],
    angle: Callable[[float], str] = angle_text,
    verb: str = "swept",
) -> str:
    """Which scanners turn (``swept``, their numbers) and where the others stay, as a scan
    position has them: "x swept, y at -10.00°". ``names`` are the scanners', in order."""
    moving = " and ".join(names[number] for number in swept)
    staying = [
        f"{names[number]} at {angle(angle_deg)}"
        for number, angle_deg in enumerate(light.scan_angles_deg)
        if number not in swept
    ]
    return ", ".join([f"{moving} {verb}", *staying])


def scan_line(state: OpticalState, field_index: int) -> str:
    """The line that a sweep of a scan position against angle follows, which its fast scanner
    draws: "x swept, y at -10.00°", with the field's number in front if several beams are scanned;
    "" for a field that no scanner turns (a sweep of it is named by the field)."""
    light = state.fields[field_index]
    if not scanners.is_scanned(state, light):
        return ""
    line = swept_line_text(light, [scanners.fast_number(state)], axis_names(state))
    of_this_beam = scanners.fields_sharing(state, field_index, "diameter_mm") or []
    several_beams = len(of_this_beam) < len(state.fields)
    return f"{field_name(field_index)}: {line}" if several_beams else line


def with_scan_line(label: str, line: str) -> str:
    """An axis's label with the line that its plot follows, "scan angle (deg) · x swept, ..."."""
    return f"{label} \N{MIDDLE DOT} {line}" if line else label
