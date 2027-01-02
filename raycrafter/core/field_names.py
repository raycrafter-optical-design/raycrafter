"""What a field is called, and which line a sweep of it follows.

Fields are numbered from 0 (``field_name``), as the Python API and the agents' tools number them.
On a bench that scans the number says nothing of where the field is, so the window's lists and plot
titles add its scan angles (``field_title``, #645): "Field 1: x=-10.00°, y=0.00°".

A sweep against angle turns the fast scanner and leaves the others where the selected field has
them. Its 0 is then not the middle of the scan, unless they stand at 0, so the plots of sweeps say
which line they follow (``scan_line``): "x swept, y at -10.00°".

**x and y** (``axis_names``) are the directions in which the scanners move the beam, unfolded
(``scanners.scan_direction``). Where that says too little, as two scanners move it the same way or one
moves it at a slant, all go by their mirrors' names.

**Signs** (``axis_signs``): on an axis called x or y, + is the beam moving towards +x or +y as it leaves that
mirror (a relay behind it may turn the image over). A scanner
that turns it towards -y at a positive scan angle, as set (``BeamField.scan_angles_deg``), is then at
y=-5.00° with its angle at 5°. Under a mirror's own name the sign is that of the angle as set. The sweeps
themselves go by the angle as set, so a line that runs the other way says it: "x swept towards -x".

The web report's wording (``report.scan_fields``) is made from the same functions. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence

from raycrafter.core import scanners
from raycrafter.core.state import AnyField, OpticalState, PlacedMirror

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
    letters = _axis_letters(mirrors)
    if letters:
        return letters
    names = [mirror.name for mirror in mirrors]
    return [
        f"{name} {names[:number].count(name) + 1}" if names.count(name) > 1 else name
        for number, name in enumerate(names)
    ]


def _axis_letters(mirrors: Sequence[PlacedMirror]) -> list[str]:
    """ "x" or "y" for each of the scanners; empty where those do not tell them apart."""
    letters = []
    for mirror in mirrors:
        along_x, along_y = (abs(part) for part in scanners.scan_direction(mirror))
        off_axis_deg = math.degrees(math.atan2(min(along_x, along_y), max(along_x, along_y)))
        if off_axis_deg <= NEAR_AXIS_DEG + 1e-9:
            letters.append("x" if along_x > along_y else "y")
    return letters if len(set(letters)) == len(mirrors) else []


def axis_signs(state: OpticalState) -> list[float]:
    """What each scanner's angle as set is multiplied by to be the one shown under its name
    (``axis_names``): -1.0 for an axis x or y that a positive angle moves the beam down, else 1.0."""
    mirrors = scanners.scanning_mirrors(state)
    letters = _axis_letters(mirrors)
    if not letters:
        return [1.0] * len(mirrors)
    return [
        -1.0 if scanners.scan_direction(mirror)["xy".index(letter)] < 0.0 else 1.0
        for letter, mirror in zip(letters, mirrors, strict=True)
    ]


def named_angles(
    state: OpticalState, light: AnyField, names: Sequence[str] | None = None
) -> list[tuple[str, float]]:
    """Each scanner's name (``axis_names``, or ``names``) and a field's scan angle there, in the order
    the light meets them. The names of scan positions and the lines of sweeps take their angles from
    here, signed as ``axis_signs`` says. (The map over a scan has angles of its own, of the same signs,
    ``scan_map.compute_scan_map``.)

    A design cut off at its evaluation plane (``evaluation_plane.cut_off``) has lost the scanners
    behind it, but its fields keep every angle: those left over turn nothing, and are left out."""
    shown = [sign * angle + 0.0 for sign, angle in zip(axis_signs(state), light.scan_angles_deg)]
    return list(zip(axis_names(state) if names is None else names, shown))


def swept_backwards(state: OpticalState) -> str:
    """Where a sweep's positive angles take the beam, if that is down its axis: "-x" or "-y"; else ""."""
    fast = scanners.fast_number(state)
    return f"-{axis_names(state)[fast]}" if axis_signs(state)[fast] < 0.0 else ""


def scan_position_text(state: OpticalState, light: AnyField) -> str:
    """A scan position, e.g. "x=-10.00°, y=0.00°"; "" for a field that no scanner turns."""
    if not scanners.is_scanned(state, light):
        return ""
    return ", ".join(f"{name}={angle_text(angle)}" for name, angle in named_angles(state, light))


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
    angles: Sequence[tuple[str, float]],
    swept: Sequence[int],
    angle: Callable[[float], str] = angle_text,
    verb: str = "swept",
    towards: str = "",
) -> str:
    """Which scanners turn (``swept``, their numbers) and where the others stay, as a scan
    position has them (``named_angles``): "x swept, y at -10.00°". ``towards``: where positive
    angles take the beam, if it has to be said (``swept_backwards``)."""
    moving = " and ".join(angles[number][0] for number in swept)
    staying = [
        f"{name} at {angle(angle_deg)}"
        for number, (name, angle_deg) in enumerate(angles)
        if number not in swept
    ]
    way = f" towards {towards}" if towards else ""
    return ", ".join([f"{moving} {verb}{way}", *staying])


def scan_line(state: OpticalState, field_index: int) -> str:
    """The line that a sweep of a scan position against angle follows, which its fast scanner
    draws: "x swept, y at -10.00°", with the field's number in front if several beams are scanned;
    "" for a field that no scanner turns (a sweep of it is named by the field)."""
    light = state.fields[field_index]
    if not scanners.is_scanned(state, light):
        return ""
    fast = scanners.fast_number(state)
    line = swept_line_text(named_angles(state, light), [fast], towards=swept_backwards(state))
    of_this_beam = scanners.fields_sharing(state, field_index, "diameter_mm") or []
    several_beams = len(of_this_beam) < len(state.fields)
    return f"{field_name(field_index)}: {line}" if several_beams else line


def with_scan_line(label: str, line: str) -> str:
    """An axis's label with the line that its plot follows, "scan angle (deg) · x swept, ..."."""
    return f"{label} \N{MIDDLE DOT} {line}" if line else label
