"""The surfaces of a catalogue lens's file, read directly from its text: for reading them all.

``prescription.prescription_from_zmx_text`` reads one lens file through Optiland, which looks up
every glass: 15 to 25 ms, minutes for the whole catalogue. The vendors' files are simple, so their
surfaces can be read from the lines that give them (``CURV``, ``CONI``, ``PARM``, ``DISZ``,
``GLAS``), in well under a millisecond. A value picked up from another surface stands in the file
as Zemax solved it. Any file with more in it than that (another type of surface, a mirror) is
handed to ``prescription_from_zmx_text``. Both give the same surfaces
(``tests/test_unit/test_lens_shapes.py``).

It has no Qt code.
"""

from __future__ import annotations

import math
import re

from raycrafter.core.prescription import (
    MAX_ASPHERIC_COEFFICIENTS,
    LensSurface,
    flat_base_as_parabola,
    model_glass_of_line,
    own_surfaces,
    prescription_from_zmx_text,
    unsupported_asphere_reason,
)
from raycrafter.core.zmx_errors import without_air_pickups

_SURFACE_LINE = re.compile(r"(?m)^SURF\s+\d+\s*$")
# What a file may hold that is not read here: a mirror, or another unit or mode.
_NEEDS_OPTILAND = re.compile(r"(?m)^\s*(?:GLAS\s+MIRROR|UNIT\s+(?!MM)|MODE\s+(?!SEQ))\b")
_GLASS_PICKUP = re.compile(r"(?m)^\s*GLAS\s+\S+\s+2\b")
_STANDARD, _ASPHERE, _TOROID = "STANDARD", "EVENASPH", "TOROIDAL"


def read_lens_surfaces(zmx_text: str, surface_apertures: bool = False) -> list[LensSurface]:
    """The surfaces of a lens file, as ``prescription.prescription_from_zmx_text`` gives them
    (same parameters and errors), but read directly where the file is simple enough."""
    if _GLASS_PICKUP.search(zmx_text):
        zmx_text = without_air_pickups(zmx_text)
    surfaces = None if _NEEDS_OPTILAND.search(zmx_text) else _read_directly(zmx_text)
    if surfaces is None:
        return prescription_from_zmx_text(zmx_text, surface_apertures)
    return own_surfaces(surfaces, zmx_text, surface_apertures)


def _read_directly(zmx_text: str) -> list[LensSurface] | None:
    """Every surface between the object and the image; None if one is not simple."""
    surfaces = []
    for block in _SURFACE_LINE.split(zmx_text)[2:-1]:  # the header, the object, ..., the image
        surface = _surface(block)
        if surface is None:
            return None
        surfaces.append(surface)
    return surfaces


def _surface(block: str) -> LensSurface | None:
    """The surface one block of lines describes; None if it is not a simple one."""
    kind, curvature, conic, thickness, material = _STANDARD, 0.0, 0.0, 0.0, "air"
    parameters: dict[int, float] = {}
    for line in block.splitlines():
        words = line.split()
        if len(words) < 2:
            continue
        match words[0]:
            case "TYPE":
                kind = words[1]
            case "CURV":
                curvature = float(words[1])
            case "CONI":
                conic = float(words[1])
            case "PARM":
                parameters[int(words[1])] = float(words[2])
            case "DISZ":
                thickness = float(words[1])
            case "GLAS":
                material = model_glass_of_line(line) or words[1]

    first_term = 1
    if kind == _TOROID:
        # A cylinder: PARM 1 is the radius of its other section, 0 for a flat (``zmx_toroid``).
        first_term = 2
        if parameters.get(1, 0.0) != 0.0:
            return None
    elif kind not in (_STANDARD, _ASPHERE):
        return None
    coefficients: tuple[float, ...] = ()
    if kind != _STANDARD:
        terms = range(first_term, first_term + MAX_ASPHERIC_COEFFICIENTS)
        coefficients = tuple(parameters.get(number, 0.0) for number in terms)
    radius, conic, coefficients = flat_base_as_parabola(
        math.inf if curvature == 0.0 else 1.0 / curvature, conic, coefficients
    )
    if unsupported_asphere_reason(coefficients) is not None:
        return None
    return LensSurface(
        radius,
        thickness,
        material,
        conic=conic,
        aspheric_coefficients=coefficients,
        is_cylinder=kind == _TOROID,
    )
