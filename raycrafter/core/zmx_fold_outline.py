"""A fold mirror's outline, read from the aperture lines of its mirror surface (#152).

Split off from zmx_unfold. The preference is SQAP, ELAP, CLAP or FLAP, then DIAM; see
read_outline. Duck-typed on zmx_unfold's private surface class (words, number_after), which
is imported only for type checking. No Qt, no Optiland.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from raycrafter.core.state import MirrorShape
from raycrafter.core.zmx_errors import ZmxImportError
from raycrafter.core.zmx_errors import number_from_file as _number

if TYPE_CHECKING:
    from raycrafter.core.zmx_unfold import ZmxFold, _Surface

ZERO_TOLERANCE = 1e-9  # decentres this small count as zero
ELLIPSE_RATIO_TOLERANCE = 0.01  # an ELAP this close to a ratio of sqrt(2) is our ellipse


def read_outline(fold: ZmxFold, mirror: _Surface, tilts_about_x: bool) -> None:
    """Set the fold's shape and size from the mirror's aperture lines, with notes.

    The preference is SQAP (rectangle), ELAP (ellipse), CLAP or FLAP (round, by the outer
    radius), then DIAM (round: Zemax draws the surface that big but does not block there).
    The aperture's x and y are the mirror's own axes: for a tilt about x, x runs across the
    tilt and y along it; for a tilt about y, the other way round.

    An aperture centred off the axis (OBDC) cannot be reproduced, as the outlines are centred.
    A rectangle or a circle is made smaller, so that it lies inside the file's aperture and
    the note says so; an ellipse is refused. An ELAP that is not the ratio of our ellipse
    (along the tilt / across it = sqrt(2) within 1%) is replaced by the largest of the ellipse
    of our ratio, a circle and a rectangle that fits inside it (by area), with a note.
    """

    def across_along(first: float, second: float) -> tuple[float, float]:
        return (first, second) if tilts_about_x else (second, first)

    obdc = mirror.words("OBDC")
    offset_x = _number(obdc[1]) if obdc and len(obdc) > 1 else 0.0
    offset_y = _number(obdc[2]) if obdc and len(obdc) > 2 else 0.0
    is_off_centre = abs(offset_x) > ZERO_TOLERANCE or abs(offset_y) > ZERO_TOLERANCE
    offset_across, offset_along = across_along(abs(offset_x), abs(offset_y))
    name = fold.description

    def off_centre_note(what: str) -> str:
        return (
            f"{name} has its aperture centred {offset_x:g}, {offset_y:g} mm off the axis; "
            f"RayCrafter mirrors are centred, so {what} inside it was used."
        )

    square = mirror.words("SQAP")
    ellipse = mirror.words("ELAP")
    clear = mirror.words("CLAP") or mirror.words("FLAP")
    semi_diameter = mirror.number_after("DIAM")
    if square and len(square) > 2:
        across, along = across_along(_number(square[1]), _number(square[2]))
        if is_off_centre:
            across, along = across - offset_across, along - offset_along
            if across <= 0.0 or along <= 0.0:
                raise ZmxImportError(
                    f"{name} has an off-centre rectangular aperture that does not reach the axis."
                )
            fold.notes.append(off_centre_note("the largest centred rectangle"))
        fold.shape = MirrorShape.RECTANGLE
        fold.width_mm, fold.length_mm = 2.0 * across, 2.0 * along
    elif ellipse and len(ellipse) > 2:
        if is_off_centre:
            raise ZmxImportError(
                f"{name} has an off-centre elliptical aperture, which RayCrafter cannot reproduce."
            )
        across, along = across_along(_number(ellipse[1]), _number(ellipse[2]))
        _set_elliptical_outline(fold, across, along)
    elif clear and len(clear) > 2 and _number(clear[2]) > 0.0:
        radius = _number(clear[2])
        if is_off_centre:
            radius -= math.hypot(offset_x, offset_y)
            if radius <= 0.0:
                raise ZmxImportError(
                    f"{name} has an off-centre round aperture that does not reach the axis."
                )
            fold.notes.append(off_centre_note("the largest centred circle"))
        fold.shape, fold.diameter_mm = MirrorShape.ROUND, 2.0 * radius
    elif semi_diameter > 0.0:
        fold.shape, fold.diameter_mm = MirrorShape.ROUND, 2.0 * semi_diameter
        fold.drawn_only = True  # the caller adds the note, once it knows what the rays need
    # else: no usable size; the caller makes it from the file's rays.


def _set_elliptical_outline(fold: ZmxFold, across: float, along: float) -> None:
    """Our ellipse if the ELAP has its ratio, else the largest of ours that fits inside it."""
    stretch = math.sqrt(2.0)
    if across > 0.0 and abs(along / across / stretch - 1.0) <= ELLIPSE_RATIO_TOLERANCE:
        fold.shape, fold.diameter_mm = MirrorShape.ELLIPSE, 2.0 * across
        return
    # Candidates inside an ellipse with semi-axes (across, along), by area; all are centred.
    ellipse_minor = min(across, along / stretch)  # semi-minor axis of our ellipse
    candidates = [
        (math.pi * stretch * ellipse_minor**2, MirrorShape.ELLIPSE, "ellipse"),
        (math.pi * min(across, along) ** 2, MirrorShape.ROUND, "circle"),
        (2.0 * across * along, MirrorShape.RECTANGLE, "rectangle"),
    ]
    _, shape, word = max(candidates, key=lambda candidate: candidate[0])
    if shape == MirrorShape.ELLIPSE:
        fold.diameter_mm = 2.0 * ellipse_minor
    elif shape == MirrorShape.ROUND:
        fold.diameter_mm = 2.0 * min(across, along)
    else:
        fold.width_mm, fold.length_mm = math.sqrt(2.0) * across, math.sqrt(2.0) * along
    fold.shape = shape
    fold.notes.append(
        f"{fold.description} has an elliptical aperture {2 * across:g} x {2 * along:g} mm "
        f"(across x along the tilt). RayCrafter has no such outline, so the largest {word} that "
        "fits inside it was used."
    )
