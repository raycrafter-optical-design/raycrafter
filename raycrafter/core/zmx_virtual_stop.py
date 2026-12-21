"""Read a ZMX file's virtual stop: the beams' pivot, off the source plane (#433).

Zemax aims each beam's chief ray through the centre of the paraxial entrance pupil (with ray
aiming off), so the beams pivot there. A file can put that pupil anywhere along the incoming
axis with a virtual stop: a flat STOP as surface 1, with nothing in front of it to image it,
and a negative thickness behind it that leads back to the surfaces in front of it. Save ZMX
writes one where beams pivot off the source plane (``zmx_export.put_stop_at_pivot``), for
example a stop inside a lens that was imported with ray aiming off.

RayCrafter's elements stand in order along the axis, and the unfolder refuses a surface
behind the one in front of it. So the stop's thickness is taken out of the text before it
is read (``take_out_virtual_stop``): the stop is then at the plane behind it, where the
source plane goes, and the bench is read as for any stop in front of the first lens. The
beams then get their pivot back (``pivot_at_virtual_stop``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import replace

from raycrafter.core.fields import pivoted
from raycrafter.core.state import BeamField, OpticalState

# The only lines a virtual stop's surface may have: its shape, and what Zemax writes for any
# surface when it saves a file (a floating aperture is the semi-diameter, which holds the whole
# pupil at the stop, so it blocks nothing). Never a fixed aperture or obscuration.
_PLAIN_LINES = {
    "TYPE", "STOP", "CURV", "CONI", "MIRR", "DISZ", "GLAS", "HIDE", "SLAB", "DIAM", "COMM",
    "SSID", "FIMP", "MEMA", "POPS", "COAT", "OPDC", "BLNK", "XDAT", "FLAP", "PARM",
}  # fmt: skip


def take_out_virtual_stop(text: str) -> tuple[str, float | None]:
    """The file's text with a virtual stop's thickness made 0, and that thickness (mm).

    A virtual stop is surface 1, flat, plain (no aperture, no other type) and a STOP, behind an
    object at infinity, with a negative thickness: the path runs back from it. Any other file
    is returned as it is, with None.
    """
    lines = text.split("\n")
    object_block = _block(lines, 0)
    stop_block = _block(lines, 1)
    if object_block is None or stop_block is None:
        return text, None
    if not _is_infinite(_value(lines, object_block, "DISZ")):
        return text, None
    words = [lines[number].split() for number in range(*stop_block)]
    if ["STOP"] not in words or any(w and w[0] not in _PLAIN_LINES for w in words[1:]):
        return text, None
    if any(w[:1] == ["PARM"] and len(w) > 2 and float(w[2]) != 0.0 for w in words):
        return text, None  # a parameter of a standard surface that is set
    if _value(lines, stop_block, "TYPE") not in (None, "STANDARD"):
        return text, None
    curvature = _value(lines, stop_block, "CURV")
    thickness = _value(lines, stop_block, "DISZ")
    if curvature is None or float(curvature) != 0.0 or thickness is None:
        return text, None
    if _is_infinite(thickness) or float(thickness) >= 0.0:
        return text, None
    for number in range(*stop_block):
        if lines[number].split()[:1] == ["DISZ"]:
            indent = lines[number][: len(lines[number]) - len(lines[number].lstrip())]
            lines[number] = f"{indent}DISZ 0"
    return "\n".join(lines), float(thickness)


def virtual_stop_not_used(stop_to_source_mm: float) -> list[str]:
    """The note for a virtual stop whose pivot the beams cannot take (a galvo's beams, or fields
    that fill a stop): it was read at the plane behind it."""
    return [
        f"The file's stop (surface 1) is virtual, {-stop_to_source_mm:.4g} mm behind the plane "
        "after it; it was read at that plane, as the beams here do not pivot in it."
    ]


def pivot_at_virtual_stop(state: OpticalState, stop_to_source_mm: float) -> list[str]:
    """Give every beam its pivot at the virtual stop, ``-stop_to_source_mm`` behind the source
    plane (where the stop was read), with the offset that aims it there; the note to show."""
    pivot_z = state.source_z - stop_to_source_mm
    state.fields = [
        pivoted(state, replace(light, pivot_z_mm=pivot_z))
        if isinstance(light, BeamField)
        else light
        for light in state.fields
    ]
    return [
        f"The file's stop (surface 1) is virtual, {-stop_to_source_mm:.4g} mm behind the "
        "source plane: the beams pivot there, as Zemax aims them through it."
    ]


def _block(lines: list[str], surface_number: int) -> tuple[int, int] | None:
    """The line range (start, end) of a surface's block, from its ``SURF`` line on."""
    start = next(
        (n for n, line in enumerate(lines) if line.split() == ["SURF", str(surface_number)]),
        None,
    )
    if start is None:
        return None
    end = next(
        (n for n in range(start + 1, len(lines)) if lines[n] and not lines[n][0].isspace()),
        len(lines),
    )
    return start, end


def _value(lines: list[str], block: tuple[int, int], name: str) -> str | None:
    """The first word after ``name`` in a surface's block, if it has that line."""
    for number in range(*block):
        words = lines[number].split()
        if words[:1] == [name] and len(words) > 1:
            return words[1]
    return None


def _is_infinite(value: str | None) -> bool:
    return value is not None and value.upper().lstrip("+-").startswith("INF")
