"""Lenses of the two arms of a beam splitter cube that would be in one another's way (#592).

The bench is kept as a straight path, on which the gap rules keep neighbours apart. A cube puts
two stretches of that path side by side in space: a wide lens just beyond the cube's side can then
stand in a lens of the arm it leaves, though the two are far apart along the light. Nothing is
refused for it: ``clash_warnings`` says so, in the status bar, the report and the summary for
scripts and agents.

Only glass is looked at (lenses, windows and cubes, as the 3D view draws them), and only on a
bench with a cube: mounts, mirrors and the light itself are not. A hollow face counts as filled.
It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog

from raycrafter.core import fold_path
from raycrafter.core.return_pass import return_of
from raycrafter.core.scene import in_space, lens_object
from raycrafter.core.state import AnyElement, OpticalState, PlacedLens, is_beam_splitter_cube

# Each part is made smaller by this fraction first, so that parts that only touch do not clash.
SHRUNK_BY = 1e-3
# Two parts further apart than this (mm) do not overlap: it is only rounding.
SEPARATION_TOLERANCE_MM = 1e-7
SAME_PLACE_MM = 1e-6  # two like parts whose boxes in space agree to this are one


@dataclass(frozen=True)
class _Part:
    """A piece of glass in space: its element's index, its leg of the path, points (n, 3) whose
    hull it fills, and the box around them (its two corners, 2 x 3)."""

    index: int
    leg: int
    corners: np.ndarray
    box: np.ndarray


def clashes(state: OpticalState) -> list[tuple[int, int]]:
    """Each two pieces of glass on different legs of the path that overlap in space, by index;
    none for a bench without a beam splitter cube."""
    if not any(map(is_beam_splitter_cube, state.elements)):
        return []
    parts = _glass_in_space(state)
    legs_list = fold_path.legs(state)

    def is_one_part(first: _Part, second: _Part) -> bool:
        away = legs_list[first.leg].frame[:, 2] @ legs_list[second.leg].frame[:, 2] < -0.5
        return _is_like(state.elements[first.index], state.elements[second.index], away)

    return [
        (first.index, second.index)
        for number, first in enumerate(parts)
        for second in parts[number + 1 :]
        if first.leg != second.leg
        and not (_in_one_place(first, second) and is_one_part(first, second))
        and _overlap(first, second)
    ]


def clash_warnings(state: OpticalState) -> list[str]:
    """A sentence for each of the ``clashes``."""
    return [clash_text(state, first, second) for first, second in clashes(state)]


def clash_text(state: OpticalState, first: int, second: int) -> str:
    """The sentence for one clash, which names both parts."""
    return (
        f"In space {state.elements[second].name} (element {second}) overlaps "
        f"{state.elements[first].name} (element {first}): move one of them further from the cube"
    )


def short_clash_text(found: list[tuple[int, int]]) -> str:
    """The clashes in a few words, for the status bar, e.g. "Elements 1 and 5 overlap";
    "" for none."""
    if not found:
        return ""
    more = f" (and {len(found) - 1} more)" if len(found) > 1 else ""
    return f"Elements {found[0][0]} and {found[0][1]} overlap{more}"


def _glass_in_space(state: OpticalState) -> list[_Part]:
    """Every piece of glass once."""
    legs_list = fold_path.legs(state)
    parts = []
    leg = 0
    for index, element in enumerate(state.elements):
        # A part met again on the way back (#588) is where it was
        if isinstance(element, PlacedLens) and not element.is_paraxial:
            if return_of(state, index) is None:
                drawn = in_space(lens_object(element), legs_list, leg)
                corners = np.concatenate([mesh.vertices for mesh in drawn.meshes])
                middle = 0.5 * _box_around(corners).sum(axis=0)
                corners = middle + (1.0 - SHRUNK_BY) * (corners - middle)
                parts.append(_Part(index, leg, corners, _box_around(corners)))
        leg += fold_path.folds_path(element)
    return parts


def _box_around(points: np.ndarray) -> np.ndarray:
    """The corners (2 x 3) of the box around some points (n, 3). Axis by axis, which is some
    times quicker than NumPy's ``min(axis=0)`` of so narrow an array."""
    return np.array([[each.min(), each.max()] for each in points.T]).T


def _in_one_place(first: _Part, second: _Part) -> bool:
    """True if two pieces of glass fill the same box in space."""
    return bool(np.abs(first.box - second.box).max() < SAME_PLACE_MM)


def _is_like(first: AnyElement, second: AnyElement, from_behind: bool) -> bool:
    """True if two lenses have the same faces and glass, the second met from the other side if
    ``from_behind``. In one place they are then one part that the light meets twice, in a design
    with no return pass to say so (one read from a ZMX file)."""
    assert isinstance(first, PlacedLens) and isinstance(second, PlacedLens)
    faces, others = first.surfaces_in_use(), second.surfaces_in_use()
    curvatures, their_curvatures = [
        [1.0 / face.radius for face in each] for each in (faces, others)
    ]
    glasses, their_glasses = [
        [face.material_after for face in each[:-1]] for each in (faces, others)
    ]
    if from_behind:
        their_curvatures = [-curvature for curvature in reversed(their_curvatures)]
        their_glasses = their_glasses[::-1]
    return glasses == their_glasses and np.allclose(curvatures, their_curvatures, atol=1e-9)


def _overlap(one: _Part, other: _Part) -> bool:
    """True if the hulls of two pieces of glass have a point in common: no plane has the one on
    one side and the other on the other."""
    if np.any(one.box[1] < other.box[0]) or np.any(other.box[1] < one.box[0]):
        return False
    first, second = one.corners, other.corners
    # The plane w . p = c with the widest margin m to both: w . p + m <= c for the first set and
    # w . p - m >= c for the second, with no component of w beyond 1. With none, m is 0.
    middle = first.mean(axis=0)
    signed = np.concatenate([first - middle, middle - second])
    sides = np.concatenate([-np.ones(len(first)), np.ones(len(second))])
    constraints = np.column_stack([signed, sides, np.ones(len(signed))])
    widest = linprog(
        c=[0.0, 0.0, 0.0, 0.0, -1.0],
        A_ub=constraints,
        b_ub=np.zeros(len(constraints)),
        bounds=[(-1.0, 1.0)] * 3 + [(None, None), (0.0, None)],
    )
    return bool(widest.success) and -widest.fun <= SEPARATION_TOLERANCE_MM
