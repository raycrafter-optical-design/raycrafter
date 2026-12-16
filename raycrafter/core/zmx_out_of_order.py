"""Flat dummy surfaces in air that a Zemax file puts out of order along the path (#151).

Zemax traces surfaces in sequence, so a file may step backwards to a surface that is only an
aperture (a mount's port, say) and then forwards again to the next lens, putting the dummy
inside or beyond a lens. RayCrafter's surfaces must be in order along one axis, so such a
dummy is left out: a flat standard surface in air on both sides, with no stop, obscuration,
tilt or mirror. Its distances are merged into its neighbour's, so every other surface stays
where Zemax puts it. Only its aperture is lost, which the user is told.

This module has no Qt code and needs no Optiland.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.zmx_obstructions import SHAPES, SPIDER
from raycrafter.core.zmx_plate import ZERO_TOLERANCE, has_tilt

if TYPE_CHECKING:
    from raycrafter.core.zmx_unfold import _Surface


def is_dummy_in_air(surface: _Surface, glass_in_front: str | None) -> bool:
    """True if the surface is a flat standard surface in air that holds at most an aperture."""
    if glass_in_front is not None or surface.glass is not None or surface.is_mirror:
        return False
    if surface.kind != "STANDARD" or abs(surface.number_after("CURV")) > ZERO_TOLERANCE:
        return False
    if surface.words("STOP") is not None or has_tilt(surface):
        return False
    return not any(surface.words(key) is not None for key in (*SHAPES, SPIDER, "OBDC"))


def _aperture_words(surface: _Surface) -> str:
    """The dummy's aperture in a few words, e.g. "its circular aperture (radius 15 mm)"."""
    circle = surface.words("CLAP")
    if circle is not None and len(circle) > 2:
        return f"its circular aperture (radius {surface.number_after('CLAP', 2):g} mm)"
    rectangle = surface.words("SQAP")
    if rectangle is not None and len(rectangle) > 2:
        width = 2 * surface.number_after("SQAP", 1)
        height = 2 * surface.number_after("SQAP", 2)
        return f"its rectangular aperture ({width:g} x {height:g} mm)"
    if surface.words("ELAP") is not None:
        return "its elliptical aperture"
    return "nothing else (it has no aperture of its own)"


def left_out_note(surface: _Surface, neighbour: _Surface, step_mm: float) -> str:
    """What the user is told about a dummy left out because it is out of order.

    Parameters
    ----------
    surface : _Surface
        The dummy left out.
    neighbour : _Surface
        The surface on the other side of the backward step.
    step_mm : float
        The length of the backward step along the path (mm, positive).
    """
    label = f' ("{surface.comment}")' if surface.comment else ""
    return (
        f"Surface {surface.number}{label}, a flat surface in air, is {step_mm:g} mm out of order "
        f"with surface {neighbour.number} along the light's path. RayCrafter's surfaces must be in "
        f"order along the axis, so it was left out, with {_aperture_words(surface)}; every other "
        "surface is where the file puts it."
    )
