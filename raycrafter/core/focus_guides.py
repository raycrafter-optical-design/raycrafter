"""Focus guides: faint rays that show which side of each element holds its focus (#495).

For every element with optical power (a lens, a lens assembly taken as one optic, a curved
mirror, an off-axis parabola) the side view draws two "marginal" rays in faint dotted lines:

- on one side, from the element's true focus on the axis to the top and bottom of its rim;
- on the other side, carried on parallel to the axis, out to a third of its focal length.

Which focus is the true one:

- An **off-axis parabola** (OAP): its parent focus, on the side ``PlacedMirror.collimates``
  says. The bench marks a focal point one reflected focal length either side of every OAP
  (``key_planes.off_axis_focal_planes``), so the spacing of a relay looks the same either way
  round; only these lines tell the two legs apart, and they swap when the OAP is flipped.
- A **lens**, an assembly, or a **curved mirror** on axis: the front focal point F (light from
  F leaves parallel). A lens's two foci are equally real; F is drawn so that every element is
  drawn the same way. A curved mirror's F and F′ are the same point in space.
- A **diverging** element (a negative lens, a convex mirror): its focus is virtual. The rays
  come in parallel and leave diverging as if from F′, out to a third of its focal length; the
  virtual part between F′ and the element is not drawn.

Everything is first order: the focal points are paraxial (``key_planes.focal_planes``, cached
here for each lens or assembly as ``focal_links`` caches them), the rim is the clear
semi-diameter (a mirror's drawn face), and no ray is traced. A lens with a cylinder has its
lines only in a section where it has power: pass ``section_view.x_section_view`` of the design
for the x-z section.

``straight_polylines`` gives the lines for the straight side view (z along the light);
``folded_polylines`` the same lines for the folded side view (``folded_drawing``), each split
where it crosses a mirror's face so that it bends with the path.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from raycrafter.core import fold_path, key_planes
from raycrafter.core.cylinders import side_section
from raycrafter.core.focal_links import lens_optics_key
from raycrafter.core.media import medium_index
from raycrafter.core.plot_geometry import face_z, mirror_outline_mm
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror

# The parallel rays run on this share of the focal length past the element (Rob: "about f/3").
PARALLEL_SHARE = 1.0 / 3.0
CACHE_SIZE = 256  # lenses and assemblies whose focal points are remembered

# A straight line from (z, y) to (z, y), in mm along the path and across it.
Segment = tuple[float, float, float, float]
# A pair of arrays: horizontal and vertical positions (mm) of a polyline.
Polyline = tuple[np.ndarray, np.ndarray]

# (wavelength, medium in front, the lenses' optics and spacing) -> the front and rear focal
# points, behind the first lens's front vertex (mm); None if the optic has no power.
_focal_point_cache: dict[tuple, tuple[float, float] | None] = {}


@dataclass(frozen=True)
class FocusGuide:
    """The guide rays of one element, or of one assembly taken as one optic.

    Attributes
    ----------
    element_indices : tuple of int
        The elements it belongs to, in order.
    focus_z_mm : float
        The true focus the rays meet on the axis; for a diverging element, the virtual one
        they leave as if from.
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
    """The focus guides of every element with optical power, left to right.

    Parameters
    ----------
    state : OpticalState
        The design as the side view draws it (its x-z section for the view from above).

    Returns
    -------
    list of FocusGuide
        One per element or assembly with power in this section, except one whose focus is
        inside its own glass.
    """
    guides = []
    done: set[int] = set()
    for index, element in enumerate(state.elements):
        if index in done:
            continue
        if isinstance(element, PlacedMirror):
            guide = _mirror_guide(state, index) if element.is_curved else None
        elif isinstance(element, PlacedLens):
            unit = key_planes.lens_unit(state, index)
            done.update(unit)
            guide = _lens_guide(state, unit) if unit else None
        else:
            guide = None
        if guide is not None:
            guides.append(guide)
    return guides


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

    A curved mirror's face is drawn on the leg after it (``folded_drawing``): its rays meet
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
            if isinstance(state.elements[first], PlacedMirror):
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
    focus_z_mm: float,
    focal_length_mm: float,
    front_rims: tuple[tuple[float, float], ...],
    back_rims: tuple[tuple[float, float], ...],
    focus_in_front: bool,
) -> tuple[tuple[Segment, ...], tuple[Segment, ...]] | None:
    """The rays in front of and behind an element whose rim is at ``front_rims`` (top and
    bottom, (z, y)) as the light meets it and ``back_rims`` as it leaves; None if the focus is
    on the wrong side of the rim to draw them (inside thick glass).

    A converging element (``focal_length_mm`` > 0) has them meet at the focus on the side
    ``focus_in_front`` says and parallel on the other; a diverging one comes in parallel and
    leaves as if from the (virtual) focus ``focus_z_mm`` in front of it."""
    reach_mm = PARALLEL_SHARE * abs(focal_length_mm)
    if focal_length_mm > 0.0 and focus_in_front:
        if any(focus_z_mm >= rim_z for rim_z, _y in front_rims):
            return None
        in_front = tuple((focus_z_mm, 0.0, rim_z, rim_y) for rim_z, rim_y in front_rims)
        behind = tuple((rim_z, rim_y, rim_z + reach_mm, rim_y) for rim_z, rim_y in back_rims)
        return in_front, behind
    in_front = tuple((rim_z - reach_mm, rim_y, rim_z, rim_y) for rim_z, rim_y in front_rims)
    if focal_length_mm > 0.0:  # converging behind
        if any(focus_z_mm <= rim_z for rim_z, _y in back_rims):
            return None
        behind = tuple((rim_z, rim_y, focus_z_mm, 0.0) for rim_z, rim_y in back_rims)
        return in_front, behind
    # Diverging: on from the rim, away from the virtual focus in front.
    if any(focus_z_mm >= rim_z for rim_z, _y in back_rims):
        return None
    behind = tuple(
        (rim_z, rim_y, rim_z + reach_mm, rim_y * (1.0 + reach_mm / (rim_z - focus_z_mm)))
        for rim_z, rim_y in back_rims
    )
    return in_front, behind


def _mirror_guide(state: OpticalState, index: int) -> FocusGuide | None:
    """The guide of a curved mirror or an off-axis parabola. Its rim is the top and bottom of
    its face as the side view draws it, the same in front and behind (it has no thickness)."""
    mirror = state.elements[index]
    assert isinstance(mirror, PlacedMirror)
    focal_length_mm = mirror.focal_length_mm
    if not np.isfinite(focal_length_mm) or focal_length_mm == 0.0:
        return None
    wavelength_nm = state.selected_field.wavelength_nm
    front_z = (
        mirror.z - medium_index(state.medium_behind(index - 1), wavelength_nm) * focal_length_mm
    )
    rear_z = mirror.z + medium_index(mirror.medium_after, wavelength_nm) * focal_length_mm
    face_z_mm, face_y_mm = mirror_outline_mm(mirror)
    top, bottom = int(np.nanargmax(face_y_mm)), int(np.nanargmin(face_y_mm))
    rims = (
        (float(face_z_mm[top]), float(face_y_mm[top])),
        (float(face_z_mm[bottom]), float(face_y_mm[bottom])),
    )
    # An OAP's parent focus is on the side it collimates from; any other mirror is drawn as a
    # lens is, from F (its F and F′ are one point in space).
    focus_in_front = mirror.collimates if mirror.is_off_axis else True
    if focal_length_mm > 0.0:
        focus_z_mm = front_z if focus_in_front else rear_z
    else:
        focus_z_mm = rear_z  # a convex mirror's F′ is in front of it, virtual
    rays = _rays(focus_z_mm, focal_length_mm, rims, rims, focus_in_front)
    if rays is None:
        return None
    return FocusGuide((index,), focus_z_mm, *rays)


def _lens_guide(state: OpticalState, unit: tuple[int, ...]) -> FocusGuide | None:
    """The guide of a lens, or of the lenses of an assembly taken as one optic (``unit``)."""
    focal_points = _focal_points(state, unit)
    if focal_points is None:
        return None
    first = state.elements[unit[0]]
    last = state.elements[unit[-1]]
    assert isinstance(first, PlacedLens) and isinstance(last, PlacedLens)
    front_z, rear_z = (first.z + offset for offset in focal_points)
    # The rays are as high as the smaller of the two outer lenses' clear apertures, where the
    # light meets the first lens's front face and leaves the last lens's back face.
    rim_mm = min(side_section(first).semi_aperture, side_section(last).semi_aperture)
    heights = np.array([rim_mm, -rim_mm])
    front_faces = face_z(first, heights, at_back=False)
    back_faces = face_z(last, heights, at_back=True)
    front_rims = tuple((float(z), float(y)) for z, y in zip(front_faces, heights))
    back_rims = tuple((float(z), float(y)) for z, y in zip(back_faces, heights))
    # Converging if the rear focal point is behind the front one. Half their distance is near
    # enough the focal length for how far the parallel rays run.
    focal_length_mm = 0.5 * (rear_z - front_z)
    focus_z_mm = front_z if focal_length_mm > 0.0 else rear_z
    rays = _rays(focus_z_mm, focal_length_mm, front_rims, back_rims, True)
    if rays is None:
        return None
    return FocusGuide(unit, focus_z_mm, *rays)


def _focal_points(state: OpticalState, unit: tuple[int, ...]) -> tuple[float, float] | None:
    """The y-z section's front and rear focal points of the lenses ``unit`` taken as one optic,
    behind the first lens's front vertex (mm); None if it has no power there. Remembered for
    each lens or assembly, so that asking again is cheap."""
    lenses = [state.elements[index] for index in unit]
    first = lenses[0]
    key = (
        state.selected_field.wavelength_nm,
        state.medium_behind(unit[0] - 1),
        tuple(
            (*lens_optics_key(lens), lens.medium_after, round(lens.z - first.z, 9))
            for lens in lenses
            if isinstance(lens, PlacedLens)
        ),
    )
    if key not in _focal_point_cache:
        planes = [
            plane
            for plane in key_planes.focal_planes(state, unit)
            if plane.section in ("", "y")  # the section drawn
        ]
        front = [plane.z_mm for plane in planes if plane.kind == key_planes.FRONT_FOCAL]
        rear = [plane.z_mm for plane in planes if plane.kind == key_planes.REAR_FOCAL]
        if len(_focal_point_cache) >= CACHE_SIZE:
            _focal_point_cache.clear()
        _focal_point_cache[key] = (
            (front[0] - first.z, rear[0] - first.z) if front and rear else None
        )
    return _focal_point_cache[key]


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
