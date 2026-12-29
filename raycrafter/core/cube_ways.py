"""What leaves a beam splitter cube each way, for the drawings of the bench (#592).

A design follows one of the two ways out of a cube's diagonal. ``cube_ways`` says, for each cube and
each pass through it, what share of the light that reaches the diagonal goes on along the design and
what share leaves the other way (whole numbers of percent, ``way_text``), and ``aside_lines`` gives
the first STUB_MM of each ray of the latter. The side view, its folded drawing, the 3D views and the
report draw both.

**Where the other way is.** The mirror image of a cube in its own diagonal is the cube itself. So in the
axes of the unfolded path (``fold_path``) behind a cube the light that leaves the other way always goes
towards ``BeamSplitterCube.turn_deg``: turned out of the straight path if the design goes straight on,
and, where the design is turned, straight on in space, which is that same side seen from the leg behind
the cube. On that leg (``CubeWays.leg``) one rule draws both.

A ray that would leave through the back face at a point leaves through the side face at the mirror
image of it in the diagonal, in the mirror image of its direction, as the glass it crosses is the same.

Nothing here changes a ray or a number of the design. It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from raycrafter.core import fold_path
from raycrafter.core.analysis import RayPaths
from raycrafter.core.plot_geometry import detector_fraction_text
from raycrafter.core.polarisation import (
    NO_LIGHT,
    RANGE_WARNED,
    PolarisationStep,
    compute_polarisation,
    percent_of,
    straight_shares,
    turned_shares,
)
from raycrafter.core.return_pass import return_of
from raycrafter.core.state import BeamSplitterCube, OpticalState, PlacedLens, is_beam_splitter_cube

STUB_MM = 15.0  # how far beyond the cube's side the light leaving the other way is drawn
LEAST_DRAWN = 0.005  # of the light reaching the diagonal: with less, no stub is drawn
WIDEST_ABOUT = 0.1  # a share that can be this much less or more is given by its two ends instead
ROOM_MM = 4.0  # beyond a stub, for its arrow
# How strongly a stub is drawn (opacity): with next to no light, and with all of it
FAINTEST, STRONGEST = 0.3, 0.85
AWAY, TOWARDS = "away from you", "towards you"  # a way out that leaves the page

Polyline = tuple[np.ndarray, np.ndarray]  # horizontal and vertical positions (mm)


@dataclass(frozen=True)
class CubeWays:
    """How the light parts at one cube, on one pass through it.

    Attributes
    ----------
    element_index : int
        The cube's; of a cube met again on the way back, the element there.
    is_return : bool
        True on the way back of a return pass.
    leg : int
        The leg of the folded path behind it.
    ahead, aside : float
        Of the selected field's light that reaches the diagonal, the share that goes on along the
        design and the share that leaves the other way: together 1, but for what a maker's cube loses.
    ahead_text, aside_text : str
        Both in whole percent, e.g. "81%", or "about 25%" or "1 to 95%" where a coating's
        unknown phase matters.
    field_shares : tuple of float
        ``aside`` for each field, at its own wavelength.
    """

    element_index: int
    is_return: bool
    leg: int
    ahead: float
    aside: float
    ahead_text: str
    aside_text: str
    field_shares: tuple[float, ...]


@dataclass
class CubeWaysDrawing:
    """One ``CubeWays`` in the plane of a drawing (mm).

    Attributes
    ----------
    ways : CubeWays
    lines : list of list of Polyline
        Per field, the first of each ray that leaves the other way, from the diagonal on; empty
        for a field with too little light there.
    aside : Polyline or None
        The middle of that light: from the cube's side to the end of the stub. None if it leaves the page.
    ahead : Polyline
        As far along the design, from the cube's back.
    centre : tuple of float
        The middle of the cube.
    half_cube_mm : float
        From the middle of the cube to its sides.
    half_width_mm : float
        How far the light is from the middle of it where it leaves the cube.
    out_of_page : str
        ``AWAY`` or ``TOWARDS`` for light that leaves the page, else "".
    """

    ways: CubeWays
    lines: list[list[Polyline]]
    aside: Polyline | None
    ahead: Polyline
    centre: tuple[float, float]
    half_cube_mm: float
    half_width_mm: float
    out_of_page: str = ""


# ------------------------------------------------------------------------- the shares


def way_text(share: float, limits: tuple[float, float] | None = None) -> str:
    """A share of the light at a cube in whole percent: "<1%" for a little; where ``limits``, the least
    and the most it can be, are apart enough to warn about, "about 25%", or "1 to 95%" if they are so far
    apart that one number would mislead."""
    text = detector_fraction_text(percent_of(share) / 100.0)
    if limits is None or limits[1] - limits[0] <= RANGE_WARNED:
        return text
    if limits[1] - limits[0] <= WIDEST_ABOUT:
        return f"about {text}"
    return f"{percent_of(limits[0]):.0f} to {percent_of(limits[1]):.0f}%"


def _ahead_and_aside(step: PolarisationStep) -> tuple[float, float]:
    """Of the light that reaches a cube, the two shares; 0 and 0 where none does."""
    assert step.leaves is not None  # as at every cube
    reaching = step.share + step.leaves + step.absorbed  # only a maker's cube loses some
    if reaching < NO_LIGHT:
        return 0.0, 0.0
    return step.share / reaching, step.leaves / reaching


Limits = tuple[float, float]


def _limits(step: PolarisationStep, cube: BeamSplitterCube) -> tuple[Limits, Limits]:
    """The least and the most that each of ``_ahead_and_aside`` can be. What reaches the cube may be
    uncertain too, in step with what leaves it, so these are the widest that the ranges allow.

    Both shares follow from how much of the light that reaches the cube is p, and that from the ratio
    of the two: worked out for each end of the ratio's range."""
    assert step.leaves_range is not None
    straight, turned = straight_shares(cube), turned_shares(cube)
    (p_ahead, s_ahead), (p_aside, s_aside) = (
        (turned, straight) if cube.turns else (straight, turned)
    )
    (least, most), (least_aside, most_aside) = step.share_range, step.leaves_range
    ends = []
    for ahead, aside, p_if_unknown in ((least, most_aside, 0.0), (most, least_aside, 1.0)):
        slope = aside * (p_ahead - s_ahead) - ahead * (p_aside - s_aside)
        if ahead + aside < NO_LIGHT or abs(slope) < NO_LIGHT:
            p_part = p_if_unknown  # no light, or a split, which treats p and s alike
        else:
            p_part = min(max((ahead * s_aside - aside * s_ahead) / slope, 0.0), 1.0)
        ends.append(
            (
                s_ahead + p_part * (p_ahead - s_ahead),
                s_aside + p_part * (p_aside - s_aside),
            )
        )
    (first, first_aside), (last, last_aside) = ends
    return (
        (min(first, last), max(first, last)),
        (min(first_aside, last_aside), max(first_aside, last_aside)),
    )


def cube_ways(state: OpticalState) -> list[CubeWays]:
    """How the light parts at each cube, in the order it meets them. A cube that sends all the
    light one way, or that no light reaches, is left out. No ray is traced."""
    if not any(map(is_beam_splitter_cube, state.elements)):
        return []
    results = {
        nm: {step.element_index: step for step in compute_polarisation(state, nm).steps}
        for nm in {light.wavelength_nm for light in state.fields}
    }
    selected = results[state.selected_field.wavelength_nm]
    found = []
    leg = 0
    for index, element in enumerate(state.elements):
        leg += fold_path.folds_path(element)
        if not is_beam_splitter_cube(element) or index not in selected:
            continue
        step = selected[index]
        ahead, aside = _ahead_and_aside(step)
        if aside < NO_LIGHT:
            continue
        assert isinstance(element, PlacedLens) and element.cube is not None  # it is a cube
        limits, limits_aside = _limits(step, element.cube)
        found.append(
            CubeWays(
                element_index=index,
                is_return=return_of(state, index) is not None,
                leg=leg,
                ahead=ahead,
                aside=aside,
                ahead_text=way_text(ahead, limits),
                aside_text=way_text(aside, limits_aside),
                field_shares=tuple(
                    _ahead_and_aside(results[light.wavelength_nm][index])[1]
                    for light in state.fields
                ),
            )
        )
    return found


def strength(share: float) -> float:
    """How strongly (opacity, 0 to 1) to draw a stub of this share of the light; 0 for none."""
    return 0.0 if share < LEAST_DRAWN else FAINTEST + (STRONGEST - FAINTEST) * min(share, 1.0)


# ------------------------------------------------------------------------- the places


def reach_mm(state: OpticalState) -> float:
    """How far from the axis a drawing must reach to show every stub with its arrow (mm); 0 for a
    bench without a cube."""
    cubes = [each for each in state.elements if is_beam_splitter_cube(each)]
    return max((0.5 * cube.thickness + STUB_MM + ROOM_MM for cube in cubes), default=0.0)


def _turned(vectors: np.ndarray, turn_deg: float) -> np.ndarray:
    """The mirror images in a cube's diagonal of vectors (3, n): the part along the light and the
    part along the side it turns to change places."""
    angle = math.radians(turn_deg)
    side = np.round([math.cos(angle), math.sin(angle), 0.0])[:, None]  # one of four, exactly
    along = np.array([[0.0], [0.0], [1.0]])
    to_side, forward = np.sum(vectors * side, axis=0), vectors[2]
    return vectors + (forward - to_side) * (side - along)


def aside_rays(state: OpticalState, index: int, paths: RayPaths) -> list[np.ndarray]:
    """The first of each ray that leaves the cube ``index`` the other way: points (3, 3), from the
    diagonal to the cube's side and STUB_MM beyond it, in x, y and z of the unfolded path behind the
    cube. ``paths`` are a field's rays as traced; one that does not get through the cube has none."""
    cube = state.elements[index]
    assert isinstance(cube, PlacedLens) and cube.cube is not None
    first, last = state.surface_range(index)
    if last + 1 >= len(paths.z):
        return []
    front, back, after = (
        np.array([paths.x[row], paths.y[row], paths.z[row]]) for row in (first, last, last + 1)
    )
    fold = fold_path.Fold(index, cube.z + 0.5 * cube.thickness, 45.0, cube.cube.turn_deg)
    middle = np.array([[0.0], [0.0], [fold.z]])
    with np.errstate(invalid="ignore", divide="ignore"):
        inside = back - front
        short_mm = fold_path.mirror_face_point_z(fold, front[0], front[1]) - front[2]
        past_mm = back[2] - fold_path.mirror_face_point_z(fold, back[0], back[1])
        diagonal = front + inside * short_mm / (short_mm + past_mm)
        onwards = after - back
        length = np.linalg.norm(onwards, axis=0)
        inside_length = np.linalg.norm(inside, axis=0)
        # Stopped by what is behind the cube or right against it: as it went in the glass
        direction = np.where(length > 1e-9, onwards / length, inside / inside_length)
        side = middle + _turned(back - middle, cube.cube.turn_deg)
        end = side + STUB_MM * _turned(direction, cube.cube.turn_deg)
    points = np.stack([diagonal, side, end])  # points x axes x rays
    whole = np.isfinite(points).all(axis=(0, 1))
    return [points[:, :, ray] for ray in np.flatnonzero(whole)]


def _reaches(state: OpticalState, index: int, paths: RayPaths) -> float:
    """How far from the axis the rays are at the back of the cube (mm); NaN if none gets there."""
    row = state.surface_range(index)[1]
    heights = np.abs(paths.y[row])
    heights = heights[np.isfinite(heights)]
    return float(heights.max()) if heights.size else math.nan


def ways_drawing(
    state: OpticalState,
    ways: list[CubeWays],
    field_paths: list[RayPaths],
    legs_list: list[fold_path.Leg] | None = None,
) -> list[CubeWaysDrawing]:
    """The ways out of the cubes in the plane of the side view.

    Parameters
    ----------
    state : OpticalState
        The bench as drawn (``section_view.drawn_state``).
    ways : list of CubeWays
        From the design itself: a section seen from above has other directions, not other shares.
    field_paths : list of RayPaths
        Each field's rays, in the same section.
    legs_list : list of Leg, optional
        To draw them folded, in space (``folded_drawing``). Light that leaves the other way along the
        path itself, back to the source for one, then has no lines, as the rays are there.
    """
    drawings = []
    for each in ways:
        cube = state.elements[each.element_index]
        assert isinstance(cube, PlacedLens) and cube.cube is not None
        reach = [_reaches(state, each.element_index, paths) for paths in field_paths]
        if all(map(math.isnan, reach)):  # no ray gets there
            continue
        turn = math.radians(cube.cube.turn_deg)
        half_mm = 0.5 * cube.thickness
        middle_z = cube.z + half_mm
        towards = np.array([math.cos(turn), math.sin(turn), 0.0])

        def placed(points: np.ndarray, leg: int = each.leg) -> np.ndarray:
            """Points (n, 3) of the path behind the cube, in the drawing's space."""
            if legs_list is None:
                return points
            x, y, z = points.T
            return np.column_stack(fold_path.to_space(legs_list, x, y, z, leg))

        middle = np.array([0.0, 0.0, middle_z])
        ends_mm = np.array([[half_mm], [half_mm + STUB_MM]])
        aside = placed(middle + ends_mm * towards)
        ahead = placed(middle + ends_mm * np.array([0.0, 0.0, 1.0]))
        centre = placed(middle[None])[0]
        off_page = float(aside[1, 0] - aside[0, 0]) / STUB_MM
        in_page = abs(off_page) < 0.5
        lines: list[list[Polyline]] = [[] for _ in field_paths]
        if in_page and not (legs_list and _is_along_the_path(state, legs_list, each, aside)):
            for number, (paths, share) in enumerate(
                zip(field_paths, each.field_shares, strict=True)
            ):
                if share >= LEAST_DRAWN:
                    rays = [placed(ray) for ray in aside_rays(state, each.element_index, paths)]
                    lines[number] = [(ray[:, 2], ray[:, 1]) for ray in rays]
        drawings.append(
            CubeWaysDrawing(
                ways=each,
                lines=lines,
                aside=(aside[:, 2], aside[:, 1]) if in_page else None,
                ahead=(ahead[:, 2], ahead[:, 1]),
                centre=(float(centre[2]), float(centre[1])),
                half_cube_mm=half_mm,
                half_width_mm=float(np.nanmax(reach)),
                out_of_page="" if in_page else (AWAY if off_page > 0.0 else TOWARDS),
            )
        )
    return drawings


def dashes(line: np.ndarray, on_mm: float = 2.0, off_mm: float = 1.5) -> list[np.ndarray]:
    """A polyline (points x axes) cut into dashes, for a drawing that has no dashed lines."""
    steps = np.linalg.norm(np.diff(line, axis=0), axis=1)
    along = np.concatenate([[0.0], np.cumsum(steps)])
    pieces = []
    for start in np.arange(0.0, along[-1], on_mm + off_mm):
        end = min(start + on_mm, along[-1])
        inner = along[(along > start) & (along < end)]
        at = np.concatenate([[start], inner, [end]])
        pieces.append(np.column_stack([np.interp(at, along, axis) for axis in line.T]))
    return pieces


@dataclass(frozen=True)
class AsideInSpace:
    """What one field sends out of one cube the other way, in space (mm), for the 3D views.

    Attributes
    ----------
    cube_name : str
    field_index : int
    share : float
        Of the field's light reaching the diagonal.
    rays : list of numpy.ndarray
        Points (n, 3) of each ray, from the diagonal on.
    tip, direction : numpy.ndarray
        The end of the stub's middle, and the unit vector the light goes along there.
    """

    cube_name: str
    field_index: int
    share: float
    rays: list[np.ndarray]
    tip: np.ndarray
    direction: np.ndarray


def aside_in_space(
    state: OpticalState, legs_list: list[fold_path.Leg], field_paths: list[RayPaths]
) -> list[AsideInSpace]:
    """The light leaving every cube the other way, per field, where it is in space. What goes back
    along the design's own light, or is too little to draw, is left out."""
    found = []
    for each in cube_ways(state):
        cube = state.elements[each.element_index]
        assert isinstance(cube, PlacedLens) and cube.cube is not None
        turn = math.radians(cube.cube.turn_deg)
        half_mm = 0.5 * cube.thickness
        towards = np.array([math.cos(turn), math.sin(turn), 0.0])
        middle = np.array([0.0, 0.0, cube.z + half_mm])
        line = middle + np.array([[half_mm], [half_mm + STUB_MM]]) * towards

        def placed(points: np.ndarray, leg: int = each.leg) -> np.ndarray:
            x, y, z = points.T
            return np.column_stack(fold_path.to_space(legs_list, x, y, z, leg))

        ends = placed(line)
        if _is_along_the_path(state, legs_list, each, ends):
            continue
        for number, (paths, share) in enumerate(zip(field_paths, each.field_shares, strict=True)):
            if share < LEAST_DRAWN:
                continue
            rays = [placed(ray) for ray in aside_rays(state, each.element_index, paths)]
            if rays:
                direction = (ends[1] - ends[0]) / STUB_MM
                tip = np.mean([ray[-1] for ray in rays], axis=0)
                found.append(AsideInSpace(cube.name, number, share, rays, tip, direction))
    return found


def _is_along_the_path(
    state: OpticalState, legs_list: list[fold_path.Leg], ways: CubeWays, aside: np.ndarray
) -> bool:
    """True if the light leaving a cube the other way (the points ``aside``, in space) runs where the
    design's own light does, on another leg of the path."""
    point = aside.mean(axis=0)
    direction = (aside[1] - aside[0]) / np.linalg.norm(aside[1] - aside[0])
    for number, leg in enumerate(legs_list):
        axis = leg.frame[:, 2]
        if number == ways.leg or abs(axis @ direction) < 1.0 - 1e-6:
            continue
        along = float((point - leg.origin) @ axis)
        off_mm = np.linalg.norm(point - leg.origin - along * axis)
        z = leg.anchor_z + along
        end_z = min(leg.end_z, max(state.image_z, state.last_back_z()))
        if off_mm < 1e-6 and leg.start_z < z < end_z:
            return True
    return False
