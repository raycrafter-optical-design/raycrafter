"""Focus guides: faint rays that show which side of an off-axis parabola holds its focus (#495).

For each off-axis parabola (OAP) the side view draws two "marginal" rays in faint dotted lines:

- on one side, from its parent focus on the axis to the top and bottom of its face;
- on the other side, carried on parallel to the axis, out to a third of its focal length.

The bench marks a focal point one reflected focal length either side of every OAP
(``key_planes.off_axis_focal_planes``), so the spacing of a relay looks the same either way
round; only the parent focus is real, on the side ``PlacedMirror.collimates`` says. These lines
tell the two legs apart, and they swap when the OAP is flipped. Lenses and other mirrors get
none: their two focal points are equally real, so the lines would say nothing (Rob, 261222).

Everything is first order: the focus is one RFL from the mirror along the path (times the
index of the medium on that side), the rim is the mirror's drawn face, and no ray is traced.

``straight_polylines`` gives the lines for the straight side view (z along the light);
``folded_polylines`` the same lines for the folded side view (``folded_drawing``), each split
where it crosses a mirror's face so that it bends with the path.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import fold_path
from raycrafter.core.media import medium_index
from raycrafter.core.plot_geometry import mirror_outline_mm
from raycrafter.core.state import OpticalState, PlacedMirror

# The parallel rays run on this share of the focal length past the element (Rob: "about f/3").
PARALLEL_SHARE = 1.0 / 3.0

# A straight line from (z, y) to (z, y), in mm along the path and across it.
Segment = tuple[float, float, float, float]
# A pair of arrays: horizontal and vertical positions (mm) of a polyline.
Polyline = tuple[np.ndarray, np.ndarray]


@dataclass(frozen=True)
class FocusGuide:
    """The guide rays of one off-axis parabola.

    Attributes
    ----------
    element_indices : tuple of int
        The mirror's index, alone.
    focus_z_mm : float
        Its parent focus, which the rays meet on the axis.
    in_front : tuple of Segment
        The two rays on the side the light comes from, each ending on the element's rim.
    behind : tuple of Segment
        The two rays on the side the light goes on to, each starting on the element's rim.
    """

    element_indices: tuple[int, ...]
    focus_z_mm: float
    in_front: tuple[Segment, ...]
    behind: tuple[Segment, ...]


def focus_guides(state: OpticalState) -> list[FocusGuide]:
    """The focus guides of every off-axis parabola, left to right.

    Parameters
    ----------
    state : OpticalState
        The design as the side view draws it.

    Returns
    -------
    list of FocusGuide
        One per off-axis parabola.
    """
    return [
        _mirror_guide(state, index)
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and element.is_off_axis
    ]


def straight_polylines(guides: list[FocusGuide]) -> list[Polyline]:
    """Every ray of these guides as a two-point polyline (z, y) for the straight side view."""
    return [
        (np.array([start_z, end_z]), np.array([start_y, end_y]))
        for guide in guides
        for start_z, start_y, end_z, end_y in (*guide.in_front, *guide.behind)
    ]


def folded_polylines(state: OpticalState, guides: list[FocusGuide]) -> list[Polyline]:
    """Every ray of these guides as the folded side view draws it: horizontal the space Z,
    vertical the space Y (``folded_drawing``). A ray bends where it crosses a mirror's face, as
    the light does. Empty if a fold leaves the plane of the side view (nothing is drawn then).

    An OAP's face is drawn on the leg after it (``folded_drawing``): its rays meet
    that face, so the rays in front of it come in at the height where the real face is.
    """
    if not fold_path.is_in_side_plane(state):
        return []
    legs_list = fold_path.legs(state)
    mirrors = {
        index: element
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror)
    }
    polylines = []
    for guide in guides:
        first, last = guide.element_indices[0], guide.element_indices[-1]
        legs_in_front = sum(index < first for index in mirrors)
        legs_behind = sum(index <= last for index in mirrors)
        mirrors_in_front = [mirrors[index] for index in reversed(mirrors) if index < first]
        mirrors_behind = [mirrors[index] for index in mirrors if index > last]
        for segment in guide.in_front:
            segment = _onto_real_face(legs_list, segment, legs_in_front, legs_behind)
            start_z, start_y, rim_z, rim_y = segment
            points = _across_mirrors(
                (rim_z, rim_y), (start_z, start_y), legs_in_front, mirrors_in_front, -1
            )
            polylines.append(_in_space(legs_list, points[::-1]))
        for rim_z, rim_y, end_z, end_y in guide.behind:
            points = _across_mirrors((rim_z, rim_y), (end_z, end_y), legs_behind, mirrors_behind, 1)
            polylines.append(_in_space(legs_list, points))
    return polylines


# ---------------------------------------------------------------------- internals


def _rays(
    focus_z_mm: float, reach_mm: float, rims: tuple[tuple[float, float], ...], focus_in_front: bool
) -> tuple[tuple[Segment, ...], tuple[Segment, ...]]:
    """The rays in front of and behind a mirror whose face's top and bottom are ``rims``
    ((z, y)): from the focus to the rim on the side ``focus_in_front`` says, and parallel for
    ``reach_mm`` on the other."""
    to_focus = tuple((focus_z_mm, 0.0, rim_z, rim_y) for rim_z, rim_y in rims)
    if focus_in_front:
        behind = tuple((rim_z, rim_y, rim_z + reach_mm, rim_y) for rim_z, rim_y in rims)
        return to_focus, behind
    in_front = tuple((rim_z - reach_mm, rim_y, rim_z, rim_y) for rim_z, rim_y in rims)
    return in_front, tuple((rim_z, rim_y, focus_z_mm, 0.0) for rim_z, rim_y in rims)


def _mirror_guide(state: OpticalState, index: int) -> FocusGuide:
    """The guide of an off-axis parabola. Its rim is the top and bottom of its face as the side
    view draws it, the same in front and behind (it has no thickness). Its parent focus is on
    the side it collimates from (``collimates``), one RFL away."""
    mirror = state.elements[index]
    assert isinstance(mirror, PlacedMirror)
    rfl_mm = mirror.focal_length_mm
    wavelength_nm = state.selected_field.wavelength_nm
    if mirror.collimates:
        index_in_front = medium_index(state.medium_behind(index - 1), wavelength_nm)
        focus_z_mm = mirror.z - index_in_front * rfl_mm
    else:
        focus_z_mm = mirror.z + medium_index(mirror.medium_after, wavelength_nm) * rfl_mm
    face_z_mm, face_y_mm = mirror_outline_mm(mirror)
    top, bottom = int(np.nanargmax(face_y_mm)), int(np.nanargmin(face_y_mm))
    rims = (
        (float(face_z_mm[top]), float(face_y_mm[top])),
        (float(face_z_mm[bottom]), float(face_y_mm[bottom])),
    )
    rays = _rays(focus_z_mm, PARALLEL_SHARE * rfl_mm, rims, mirror.collimates)
    return FocusGuide((index,), focus_z_mm, *rays)


def _across_mirrors(
    rim: tuple[float, float],
    far: tuple[float, float],
    leg: int,
    mirrors: list[PlacedMirror],
    step: int,
) -> list[tuple[float, float, int]]:
    """A ray from an element's rim (on ``leg``) out to ``far``, as (z, y, leg) points: split
    where it crosses the face of each of ``mirrors`` (in the order it meets them), the leg
    changing by ``step`` there."""
    points = [(rim[0], rim[1], leg)]
    near = rim
    for mirror in mirrors:
        # How far each end is past the mirror's face plane, along z. The path is unfolded, so
        # the line is straight on both legs, and they meet on the face.
        near_past = near[0] - float(fold_path.mirror_face_point_z(mirror, 0.0, near[1]))
        far_past = far[0] - float(fold_path.mirror_face_point_z(mirror, 0.0, far[1]))
        if near_past == far_past:
            break
        share = near_past / (near_past - far_past)
        if not 0.0 < share < 1.0:
            break
        crossing = (near[0] + share * (far[0] - near[0]), near[1] + share * (far[1] - near[1]))
        points.append((crossing[0], crossing[1], leg))  # the same point seen from either leg
        near = crossing
        leg += step
    points.append((far[0], far[1], leg))
    return points


def _onto_real_face(
    legs_list: list[fold_path.Leg], segment: Segment, leg_in_front: int, leg_behind: int
) -> Segment:
    """A curved mirror's ray in front of it, ending where the folded view draws its face
    rather than on the face as the straight view draws it (the real face mirrored through its
    tangent plane, a few mm away on a strongly tilted OAP). A parallel ray stays parallel."""
    start_z, start_y, rim_z, rim_y = segment
    space = fold_path.to_space(legs_list, 0.0, rim_y, rim_z, leg=leg_behind)
    _x, real_y, real_z = (
        float(value) for value in fold_path.to_path(legs_list, *space, leg_in_front)
    )
    if start_y == rim_y:
        return (start_z + real_z - rim_z, real_y, real_z, real_y)
    return (start_z, start_y, real_z, real_y)


def _in_space(legs_list: list[fold_path.Leg], points: list[tuple[float, float, int]]) -> Polyline:
    """(z, y, leg) points of the plane of the side view as a polyline of the folded drawing."""
    path_z, path_y, legs = (np.array(values) for values in zip(*points))
    _x, space_y, space_z = fold_path.to_space(legs_list, 0.0, path_y, path_z, leg=legs.astype(int))
    return space_z, space_y
