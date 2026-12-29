"""Build errors of a mirror: how one that is off its place stands in a build (#613).

A mirror moves as one rigid body: across the axis (x and y), along it (z), tipped about x and about
y, and turned about z, all in the path's axes in front of it and about the point where the axis
meets its face. The axis and every other part stay where the design has them, so the light leaves
the axis, as on the bench (``mirror_optiland.displace_mirror``). A longer focal length scales the
radius of a curved mirror; an off-axis parabola keeps its angle.

This differs from a gap error, which moves everything behind along with the part.

**Met twice.** A fold mirror that light sent back meets again (``return_pass``) is one mirror, so its
errors are given for the first pass. The way back comes from the other side of the fold, where the
path's axes are the mirror images of those in front, with z reversed: ``met_from_behind`` writes the
same displacement in those axes.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np

from raycrafter.core.plate_tilt import rotation_xy, rotation_z
from raycrafter.core.state import PlacedMirror

if TYPE_CHECKING:
    from raycrafter.core.perturbation import ElementErrors

Rows = tuple[tuple[float, ...], ...]
NOT_TURNED: Rows = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))


@dataclass(frozen=True)
class MirrorMisalignment:
    """Where a mirror is moved (``offset_mm``: x, y, z) and turned to (``turn``, the rows of a
    rotation matrix), in the path's axes in front of it. Plain tuples, so that two builds can be
    compared."""

    offset_mm: tuple[float, ...] = (0.0, 0.0, 0.0)
    turn: Rows = NOT_TURNED


def mirror_misalignment(errors: ElementErrors) -> MirrorMisalignment | None:
    """How a mirror with these errors stands; None if it is in its place."""
    turn = rotation_xy(errors.tilt_x_deg, errors.tilt_y_deg) @ rotation_z(errors.turn_deg)
    found = _misalignment(
        np.array([errors.decentre_x_mm, errors.decentre_y_mm, errors.decentre_z_mm]), turn
    )
    return None if found == MirrorMisalignment() else found


def changed_mirror(mirror: PlacedMirror, errors: ElementErrors) -> PlacedMirror:
    """The mirror with its focal length changed (a flat one has none)."""
    if mirror.radius_mm is None or errors.focal_length_percent == 0.0:
        return mirror
    scale = 1.0 + errors.focal_length_percent / 100.0
    return replace(mirror, radius_mm=mirror.radius_mm * scale)


def mirror_error_problem(mirror: PlacedMirror, errors: ElementErrors) -> str | None:
    """Why a mirror cannot have these errors; None if it can. Leaving them out without a word
    would make it look as if they did no harm."""
    if errors.centre_thickness_mm or errors.wedge_x_deg or errors.wedge_y_deg:
        return f"{mirror.name} is a mirror: it has no centre thickness or wedge to be wrong"
    if errors.focal_length_percent and mirror.radius_mm is None:
        return f"{mirror.name} is flat: it has no focal length to be wrong"
    return None


def met_from_behind(misalignment: MirrorMisalignment, mirror: PlacedMirror) -> MirrorMisalignment:
    """How a misaligned fold mirror stands for light that comes back to it (module docstring)."""
    from raycrafter.core.fold_mirrors import face_axes  # it needs modules that need this one

    normal = face_axes(mirror)[:, 2]
    behind_the_fold = np.eye(3) - 2.0 * np.outer(normal, normal)
    to_way_back = np.diag([1.0, 1.0, -1.0]) @ behind_the_fold
    return _misalignment(
        to_way_back @ np.array(misalignment.offset_mm),
        to_way_back @ np.array(misalignment.turn) @ to_way_back.T,
    )


def _misalignment(offset_mm: np.ndarray, turn: np.ndarray) -> MirrorMisalignment:
    rows = tuple(tuple(float(value) for value in row) for row in turn)
    return MirrorMisalignment(tuple(float(value) for value in offset_mm), rows)
