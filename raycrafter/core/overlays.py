"""Teaching overlays: the chief and marginal rays, the stop and pupils, the cardinal points
and the focal lengths, as one list that the side view and the report both draw (#85).

Everything is for the selected field:

- **Rays** (``RAYS``): the real chief ray of the selected field, through the centre of the
  aperture stop, and the real marginal rays of the same field put on the axis, through the
  stop's top and bottom edges.
- **Stop and pupils** (``PUPILS``): the aperture stop, the entrance pupil (the stop as seen
  from in front, through the elements before it) and the exit pupil (seen from behind). A
  pupil is virtual where the light only seems to pass, e.g. inside the lenses; the drawn
  rays are then carried on to it in dashed lines.
- **Cardinal points** (``CARDINAL``): the front and rear focal points (F, F′), principal
  planes (P, P′) and nodal points (N, N′) of all the lenses together.
- **Lengths** (``LENGTHS``): the effective focal length (P′ to F′), the front and back focal
  distances (from the outermost lens vertices to F and F′) and the working distance (from
  the last element to the image plane).

The stop is the element chosen as the stop; with none chosen, a datasheet objective's back
aperture, or else the front of the first lens, stands in (and the result says so). For a scanned
beam with no stop chosen the fast scanner does, and the marginal rays are the edges of the beam as
it is set, not of an aperture filled with light (``_add_scanned_beam``, #502). The rays
are real traces, aimed through the stop as when the fields fill it. The pupils and cardinal
points are paraxial (near the axis), so the drawn rays need not pass exactly through them: they
are found by tracing rays very close to the axis and the centre of the stop, and seeing where
they cross the axis. Each item names its explanation (``raycrafter.report.explanations``).

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import scanners
from raycrafter.core.analysis import _ray_paths, transmitted
from raycrafter.core.cylinders import cylinder_reason
from raycrafter.core.fields import pivoted, source_to_lens_mm
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic, is_afocal
from raycrafter.core.plate_tilt import has_tilted_mirror, tilted_plates
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_reference_rays,
)
from raycrafter.core.replacement import lenses_alone
from raycrafter.core.state import (
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
    PlacedLens,
    VignettingFactors,
)
from raycrafter.core.stop import (
    STOP_FILL_FRACTION,
    back_aperture_behind_mm,
    stand_in_text,
    stop_holder,
    stop_index,
    stop_radius_mm,
    stop_stand_in,
    stop_surface_number,
    stop_z_mm,
    with_stop_filled,
)

RAYS, PUPILS, CARDINAL, LENGTHS = "rays", "pupils", "cardinal", "lengths"
GROUPS = (RAYS, PUPILS, CARDINAL, LENGTHS)
# The near-axis rays that find the pupils: their angle (or height) and place on the stop are
# this small fraction of the real ones, so that they behave paraxially.
PARAXIAL_FRACTION = 1e-4
PARAXIAL_ANGLE_DEG = 1e-3
LARGEST_PUPIL_DISTANCE_MM = 1e5  # a pupil further than this is at infinity (telecentric)
MIN_PUPIL_SLOPE = 1e-12  # a chief ray with less sideways slope than this never crosses the axis


@dataclass
class OverlayRay:
    """A real ray, drawn through the system; ``virtual_z``/``virtual_y`` carry it in a
    straight dashed line to a virtual pupil (empty if none)."""

    kind: str  # "chief" or "marginal"
    z: np.ndarray  # mm, at every surface; NaN beyond where it is blocked
    y: np.ndarray
    virtual_z: list[np.ndarray] = field(default_factory=list)
    virtual_y: list[np.ndarray] = field(default_factory=list)
    group: str = RAYS


@dataclass
class OverlayPlane:
    """A plane across the axis: the stop or a pupil (an opening of ``radius_mm``), or a
    principal plane (``radius_mm`` None: drawn across the lenses)."""

    kind: str  # "stop", "entrance_pupil", "exit_pupil", "principal_front", "principal_rear"
    label: str
    z_mm: float
    radius_mm: float | None
    virtual: bool
    group: str


@dataclass
class OverlayPoint:
    """A point on the axis: a focal or nodal point."""

    kind: str  # "focal_front", "focal_rear", "nodal_front", "nodal_rear"
    label: str  # "F", "F′", "N", "N′"
    z_mm: float
    group: str = CARDINAL


@dataclass
class OverlayLength:
    """A dimension line along the axis from ``start_z_mm`` to ``end_z_mm``."""

    kind: str  # "efl", "ffd", "bfl", "working_distance"
    label: str  # e.g. "EFL 100.0 mm"
    start_z_mm: float
    end_z_mm: float
    group: str = LENGTHS


@dataclass
class Annotations:
    """Every teaching overlay of the design, and notes on what could not be shown."""

    rays: list[OverlayRay] = field(default_factory=list)
    planes: list[OverlayPlane] = field(default_factory=list)
    points: list[OverlayPoint] = field(default_factory=list)
    lengths: list[OverlayLength] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    stop_chosen: bool = False  # False: ``stop_stand_in`` stands in as the stop
    # Or "objective's back aperture" (``stop.stand_in_text``), or "fast scanner".
    stop_stand_in: str = "first lens"
    field_index: int = 0
    unavailable_reason: str = ""  # with a reason there are no overlays (a light guide's)

    def only(self, groups: tuple[str, ...] | set[str]) -> Annotations:
        """A copy holding only the overlays of these groups (``GROUPS``)."""
        return replace(
            self,
            rays=[each for each in self.rays if each.group in groups],
            planes=[each for each in self.planes if each.group in groups],
            points=[each for each in self.points if each.group in groups],
            lengths=[each for each in self.lengths if each.group in groups],
        )

    def plane(self, kind: str) -> OverlayPlane | None:
        """The plane of this kind, if there is one."""
        return next((plane for plane in self.planes if plane.kind == kind), None)

    def point(self, kind: str) -> OverlayPoint | None:
        """The point of this kind, if there is one."""
        return next((point for point in self.points if point.kind == kind), None)

    def length(self, kind: str) -> OverlayLength | None:
        """The length of this kind, if there is one."""
        return next((length for length in self.lengths if length.kind == kind), None)


def compute_annotations(state: OpticalState) -> Annotations:
    """Every teaching overlay for the selected field (see the module docstring)."""
    result = Annotations(field_index=state.selected_field_index)
    result.unavailable_reason = light_guide_reason(state, "teaching") or cylinder_reason(
        state, "teaching"
    )
    if result.unavailable_reason:
        return result
    if not state.focusing_elements:
        result.notes.append("No lens on the bench")
        return result
    if stop_index(stop_holder(state)) is None and scanners.is_scanned(state, state.selected_field):
        _add_scanned_beam(state, result)
        _add_cardinal_points(state, result)
        return result
    try:
        stopped = with_stop_filled(state)
    except ValueError as error:  # nothing on the bench can be its stop
        result.unavailable_reason = str(error)
        return result
    result.stop_chosen = stop_index(state) is not None
    if not result.stop_chosen:
        result.stop_stand_in = stand_in_text(state)
        stand_in = state.elements[stop_stand_in(state)]
        where = result.stop_stand_in
        if back_aperture_behind_mm(stand_in) == 0.0:
            front = stop_surface_number(stand_in) == 0
            where = f"{'front' if front else 'own stop'} of the {where}"
        result.notes.append(f"No stop chosen: the {where} stands in for it")
    _add_stop_rays_and_pupils(stopped, result)
    _add_cardinal_points(state, result)
    return result


def exit_pupil_distance_mm(state: OpticalState) -> float | None:
    """How far (mm, along the axis) the exit pupil is in front of the image plane, negative if
    it is behind it (virtual); None if there is none (telecentric, or the rays near the axis
    are blocked) or there is no lens.

    The chief ray of the selected field put just off the axis, as the field launches it (so
    through the middle of its beam, or of the stop where the rays are aimed at it), crosses
    the axis there, or the ray on the axis where a tilted plate moves that one: it is the pupil
    of the light as it is traced (Zemax's pupil, for a beam that pivots in front of the first
    lens). A scanned beam is put off the axis by the fast scanner, whatever its scan position, so
    the pupil is the scanner's image and does not depend on where a collimated source stands. The
    ray is followed from where it meets the image plane, so nothing depends on how the rays are
    drawn in front of it (``compute_annotations`` reads two points of the drawn path, and aims at
    the first lens where no stop is chosen).
    """
    if not state.focusing_elements:
        return None
    optic = build_optic(state)
    on_axis = _on_axis(_at_rest(state.selected_field))
    if isinstance(on_axis, BeamField):  # an offset beam does not cross the axis at the pupil
        on_axis = replace(on_axis, offset_mm=0.0, offset_x_mm=0.0)
    if scanners.is_scanned(state, on_axis):
        light = scanners.with_swept_angle(state, on_axis, PARAXIAL_ANGLE_DEG)
    else:
        light = _slightly_off_axis(on_axis, state)
    # In a build with a lens decentred or tilted (``perturbation``, tolerancing) the ray on the
    # axis is bent too, a tilted return mirror turns it (#588),
    # and a tilted plate shifts it, or turns it where the media in front and
    # behind differ (#542). The pupil is then where the two rays cross, as Zemax has it; a centred
    # design keeps its axis ray on the axis and is traced with the one ray, as it always was.
    axis_ray_moves = (
        bool(getattr(state, "misalignments", None))
        or bool(tilted_plates(state))
        or has_tilted_mirror(state)
    )
    lights = [on_axis, light] if axis_ray_moves else [light]
    launched, unaimable = launch_fields_reporting(state, lights, optic, np.zeros(1), np.zeros(1))
    if unaimable:
        return None
    rays = trace_reference_rays(optic, join_rays(launched))
    if not transmitted(rays).all():
        return None
    position = np.array(
        [[float(getattr(rays, name)[n]) for name in "xy"] for n in range(len(lights))]
    )
    heading = np.array(
        [[float(getattr(rays, name)[n]) for name in "LMN"] for n in range(len(lights))]
    )
    if axis_ray_moves:
        # On a curved image surface the two rays land at different z: carried to the image plane.
        image_vertex_z = float(np.ravel(optic.surfaces.surfaces[-1].geometry.cs.z)[0])
        beyond_plane_mm = np.array([[float(rays.z[n]) - image_vertex_z] for n in range(2)])
        position = position - beyond_plane_mm * heading[:, :2] / heading[:, 2:]
    else:  # the axis ray: on the axis, along it
        position = np.vstack([np.zeros(2), position])
        heading = np.vstack([[0.0, 0.0, 1.0], heading])
    turned = heading[1, :2] - heading[0, :2]
    axis_across = int(np.argmax(np.abs(turned)))  # the sideways direction it moves most in
    if abs(turned[axis_across]) < MIN_PUPIL_SLOPE:
        return None
    # From where the two rays cross to the image, along z: by their slopes, not their direction
    # cosines, which differ once the axis ray is turned.
    slope = heading[:, axis_across] / heading[:, 2]
    along_z_mm = (position[1, axis_across] - position[0, axis_across]) / (slope[1] - slope[0])
    if abs(along_z_mm) > LARGEST_PUPIL_DISTANCE_MM:
        return None
    return float(along_z_mm)


def _on_axis(light: AnyField) -> AnyField:
    """The same field put on the axis."""
    if isinstance(light, ObjectPoint):
        return replace(light, height_x_mm=0.0, height_y_mm=0.0)
    return replace(light, angle_deg=0.0, angle_x_deg=0.0, vignetting=VignettingFactors())


def _at_rest(light: AnyField) -> AnyField:
    """The same field with the scanners at rest (#375)."""
    if not light.scan_angles_deg:
        return light
    return replace(light, scan_angles_deg=(0.0,) * len(light.scan_angles_deg))


def _slightly_off_axis(light: AnyField, state: OpticalState) -> AnyField:
    """The field put just off the axis, for a paraxial chief ray."""
    if isinstance(light, ObjectPoint):
        distance_mm = max(source_to_lens_mm(state), 1.0)
        return replace(
            light,
            height_x_mm=0.0,
            height_y_mm=-distance_mm * float(np.tan(np.radians(PARAXIAL_ANGLE_DEG))),
        )
    # A beam aimed through a pivot (Zemax's entrance pupil) is given the offset that keeps it
    # there, as the field sweep gives it (``fields.swung_to_angle``): the exit pupil is the
    # image of that point.
    return pivoted(state, replace(light, angle_deg=PARAXIAL_ANGLE_DEG, angle_x_deg=0.0))


def _add_stop_rays_and_pupils(state: OpticalState, result: Annotations) -> None:
    """The real chief and marginal rays, then the stop and pupils from paraxial rays.

    One trace: the selected field and the paraxial chief light each send a ray through the
    centre of the stop; the field on the axis sends the real marginal rays through its
    edges, and the paraxial one through a point just off its centre.
    """
    optic = build_optic(state)
    selected = state.selected_field
    at_rest = _on_axis(_at_rest(selected))
    lights = [selected, at_rest, _slightly_off_axis(at_rest, state)]
    pupil_x = np.zeros(4)
    pupil_y = np.array([0.0, -1.0, 1.0, PARAXIAL_FRACTION])
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    rays = trace_reference_rays(optic, join_rays(launched))
    paths = _ray_paths(state, optic, slice(None))
    through = transmitted(rays)
    if unaimable:
        result.notes.append("The light cannot be aimed through the stop; it is drawn as typed")

    chief, marginal_low, marginal_high = 0, 5, 6  # light 0's first ray; light 1's 2nd, 3rd
    # light 1's 1st and 4th rays; light 2's first
    axis, paraxial_marginal, paraxial_chief = 4, 7, 8
    for kind, number in (("chief", chief), ("marginal", marginal_low), ("marginal", marginal_high)):
        result.rays.append(OverlayRay(kind, paths.z[:, number], paths.y[:, number]))
    if not through[chief]:
        result.notes.append("The chief ray is blocked")

    index = stop_index(state)
    assert index is not None  # set by with_stop_filled
    stop_element = state.elements[index]
    stop_radius = stop_radius_mm(stop_element)
    stop_z = stop_z_mm(stop_element)
    # An objective's back aperture is behind its surface (in front, turned round): with another
    # element nearer than that, the light only seems to pass it.
    low_z, high_z = sorted((stop_element.z, stop_z))
    stop_virtual = any(low_z < element.z < high_z for element in state.elements)
    result.planes.append(OverlayPlane("stop", "stop", stop_z, stop_radius, stop_virtual, PUPILS))
    if {1, 2} & set(unaimable):
        return  # the lights that find the pupils do not go through the stop, whose images they are
    # Pupils are real or virtual as seen from the first and last lens or aperture: a fold
    # mirror in front or behind bends nothing and changes none of them.
    first_z = state.first_surface_z_ignoring_mirrors()
    last_z = state.last_back_z_ignoring_mirrors()
    for side, label, kind in (
        ("front", "entrance pupil", "entrance_pupil"),
        ("back", "exit pupil", "exit_pupil"),
    ):
        rows = (0, 1) if side == "front" else (-2, -1)  # the straight part in front or behind
        chief_line = _line_from_axis_ray(paths, paraxial_chief, axis, rows)
        marginal_line = _line_from_axis_ray(paths, paraxial_marginal, axis, rows)
        if chief_line is None or marginal_line is None:
            result.notes.append(f"No {label}: the rays near the axis are blocked")
            continue
        pupil_z = _axis_crossing_z(chief_line)
        if pupil_z is None:
            result.notes.append(f"The {label} is at infinity (telecentric)")
            continue
        # The ray crosses the stop at this fraction of its radius (as aimed), so its height
        # at the pupil, scaled up as much, is the pupil's radius.
        scale = PARAXIAL_FRACTION * STOP_FILL_FRACTION
        radius = abs(_height_at(marginal_line, pupil_z)) / scale
        virtual = pupil_z > first_z if side == "front" else pupil_z < last_z
        result.planes.append(OverlayPlane(kind, label, pupil_z, radius, virtual, PUPILS))
        # Carry the real rays on to it, dashed.
        if virtual:
            for ray, number in zip(result.rays, (chief, marginal_low, marginal_high)):
                line = _line(paths, number, rows)
                if line is None:
                    continue
                edge_z = line[0][1] if side == "front" else line[0][0]
                z = np.array([edge_z, pupil_z])
                ray.virtual_z.append(z)
                ray.virtual_y.append(np.array([_height_at(line, each) for each in z]))


def _add_scanned_beam(state: OpticalState, result: Annotations) -> None:
    """The rays, stop and pupils of a scanned beam with no stop chosen (#502): the beam pivots at
    the fast scanner, which so stands in for the stop, lit as wide as the beam there.

    The chief ray is the middle of the selected beam, and the marginal rays the edges of the same
    beam with the scanners at rest (a Gaussian beam's 1/e^2 radius, or the edge of the first
    face if that is nearer). The exit pupil is where a beam turned a little by the fast
    scanner crosses the axis behind the lenses.
    """
    fast_mirror = scanners.fast_mirror(state)
    index = next(n for n, element in enumerate(state.elements) if element is fast_mirror)
    result.stop_stand_in = "fast scanner"
    result.notes.append("No stop chosen: the fast scanner stands in for it")
    selected = state.selected_field
    at_rest = _at_rest(selected)
    turned = scanners.with_swept_angle(state, at_rest, PARAXIAL_ANGLE_DEG)

    # How far out in the pupil, up and down, the edge of the beam is: rays may reach further
    # into a Gaussian beam than its 1/e^2 radius (``scanners.launch_window``).
    up, across = np.array([-1.0, 1.0]), np.zeros(2)
    reach = np.hypot(*scanners.windowed_pupil(state, at_rest, across, up))
    edges = up * np.minimum(1.0, 1.0 / reach) * STOP_FILL_FRACTION
    edge_x, edge_y = scanners.pupil_drawn_in_to_face(state, at_rest, across, edges)
    pupil_x = np.concatenate([[0.0], edge_x, [0.0]])
    pupil_y = np.concatenate([[0.0], edge_y, [PARAXIAL_FRACTION * edge_y[1]]])

    optic = build_optic(state)
    launched, _unaimable = launch_fields_reporting(
        state, [selected, at_rest, turned], optic, pupil_x, pupil_y
    )
    rays = trace_reference_rays(optic, join_rays(launched))
    paths = _ray_paths(state, optic, slice(None))
    chief, marginal_low, marginal_high = 0, 5, 6  # the first beam's 1st ray; the second's 2nd, 3rd
    axis, paraxial_marginal, paraxial_chief = 4, 7, 8  # the second's 1st and 4th; the third's 1st
    for kind, number in (("chief", chief), ("marginal", marginal_low), ("marginal", marginal_high)):
        result.rays.append(OverlayRay(kind, paths.z[:, number], paths.y[:, number]))
    if not transmitted(rays)[chief]:
        result.notes.append("The chief ray is blocked")

    # Half the beam's height at the scanner, which it meets as light along the axis does.
    surface = state.surface_range(index)[0]
    heights = np.asarray(optic.surfaces.y, dtype=float)[surface]
    radius_mm = 0.5 * abs(heights[marginal_high] - heights[marginal_low])
    if not np.isfinite(radius_mm):
        result.notes.append("No stop or pupils: the edges of the beam miss the fast scanner")
        return
    scanner_z = state.elements[index].z
    result.planes.append(OverlayPlane("stop", "stop", scanner_z, radius_mm, False, PUPILS))
    if index < state.elements.index(state.focusing_elements[0]):  # seen through no lens
        result.planes.append(
            OverlayPlane("entrance_pupil", "entrance pupil", scanner_z, radius_mm, False, PUPILS)
        )
    else:
        result.notes.append("No entrance pupil is drawn: there is a lens in front of the scanner")

    # The scan may lean any way across the axis, and the lenses behind are round about it, so
    # the turned beam is followed in its own direction and the marginal ray in y.
    leaving = -1  # the last surface, the image plane
    across_x, across_y = scanners.sweep_direction(state, at_rest)
    position, slope = _along_scan(rays, (across_x, across_y))
    slope_apart = slope[paraxial_chief] - slope[axis]
    if not transmitted(rays)[[axis, paraxial_marginal, paraxial_chief]].all():
        result.notes.append("No exit pupil: the rays near the axis are blocked")
        return
    from_image_mm = (
        -(position[paraxial_chief] - position[axis]) / slope_apart if slope_apart else np.inf
    )
    if abs(from_image_mm) > LARGEST_PUPIL_DISTANCE_MM:
        result.notes.append("The exit pupil is at infinity (telecentric)")
        return
    pupil_z = float(paths.z[leaving, axis] + from_image_mm)
    marginal_line = _line_from_axis_ray(paths, paraxial_marginal, axis, (-2, -1))
    if marginal_line is None:
        return
    radius = abs(_height_at(marginal_line, pupil_z)) / PARAXIAL_FRACTION
    virtual = pupil_z < state.last_back_z_ignoring_mirrors()
    result.planes.append(OverlayPlane("exit_pupil", "exit pupil", pupil_z, radius, virtual, PUPILS))


def _along_scan(rays, direction: tuple[float, float]) -> tuple[np.ndarray, np.ndarray]:
    """Each ray's place (mm) and slope at the image plane along a direction (x, y) across the
    axis."""
    x, y, along_x, along_y, along_z = (
        np.asarray(getattr(rays, name), dtype=float) for name in ("x", "y", "L", "M", "N")
    )
    place = direction[0] * x + direction[1] * y
    return place, (direction[0] * along_x + direction[1] * along_y) / along_z


def _line(paths, number: int, rows: tuple[int, int]):
    """((z0, z1), (y0, y1)) of a ray between two rows of its path, or None if it is not
    there (blocked)."""
    z = paths.z[list(rows), number]
    y = paths.y[list(rows), number]
    if not (np.isfinite(z).all() and np.isfinite(y).all()) or z[0] == z[1]:
        return None
    return (float(z[0]), float(z[1])), (float(y[0]), float(y[1]))


def _line_from_axis_ray(paths, number: int, axis: int, rows: tuple[int, int]):
    """``_line`` with its heights measured from the ray on the axis (number ``axis``), which a
    tilted plate moves off it (#542); None if either ray is not there."""
    line, axis_line = _line(paths, number, rows), _line(paths, axis, rows)
    if line is None or axis_line is None:
        return None
    (z0, z1), (y0, y1) = line
    return (z0, z1), (y0 - _height_at(axis_line, z0), y1 - _height_at(axis_line, z1))


def _height_at(line, z_mm: float) -> float:
    """The height (mm) of a straight line at ``z_mm``."""
    (z0, z1), (y0, y1) = line
    return y0 + (y1 - y0) * (z_mm - z0) / (z1 - z0)


def _axis_crossing_z(line) -> float | None:
    """Where a straight line crosses the axis; None if it is parallel to it, or nearly."""
    (z0, z1), (y0, y1) = line
    if y1 == y0:
        return None
    crossing = z0 - y0 * (z1 - z0) / (y1 - y0)
    return crossing if abs(crossing - z0) < LARGEST_PUPIL_DISTANCE_MM else None


def _add_cardinal_points(state: OpticalState, result: Annotations) -> None:
    """The cardinal points of the lenses taken together, and the lengths between them."""
    lenses = state.focusing_elements
    first_index = next(i for i, element in enumerate(state.elements) if element is lenses[0])
    alone = lenses_alone(
        lenses, state.selected_field.wavelength_nm, state.medium_behind(first_index - 1)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        paraxial = build_optic(alone).paraxial
        focal_length = float(paraxial.f2())
        if is_afocal(focal_length):
            result.notes.append("No focal points: the lenses together are afocal")
            return
        # Optiland gives the front points relative to the first surface, the rear ones
        # relative to the image surface.
        front = {
            name: lenses[0].z + float(getattr(paraxial, name)()) for name in ("F1", "P1", "N1")
        }
        rear = {
            name: alone.image_z + float(getattr(paraxial, name)()) for name in ("F2", "P2", "N2")
        }
    result.points += [
        OverlayPoint("focal_front", "F", front["F1"]),
        OverlayPoint("focal_rear", "F′", rear["F2"]),
        OverlayPoint("nodal_front", "N", front["N1"]),
        OverlayPoint("nodal_rear", "N′", rear["N2"]),
    ]
    result.planes += [
        OverlayPlane("principal_front", "P", front["P1"], None, False, CARDINAL),
        OverlayPlane("principal_rear", "P′", rear["P2"], None, False, CARDINAL),
    ]
    first_z, last_z = lenses[0].z, lenses[-1].back_z
    result.lengths += [
        OverlayLength("efl", f"EFL {focal_length:.1f} mm", rear["P2"], rear["F2"]),
        OverlayLength("ffd", f"FFD {first_z - front['F1']:.1f} mm", front["F1"], first_z),
        OverlayLength("bfl", f"BFL {rear['F2'] - last_z:.1f} mm", last_z, rear["F2"]),
    ]
    last_element_z = state.last_back_z_ignoring_mirrors()  # along the path: a fold adds nothing
    last_lens = lenses[-1]
    if (
        isinstance(last_lens, PlacedLens)
        and last_lens.is_objective_to_sample
        and last_lens.objective is not None
    ):  # from its front face
        front_z = last_lens.z + last_lens.objective.front_behind_plane_mm
        last_element_z = max(last_element_z, front_z)
    working = state.image_z - last_element_z
    result.lengths.append(
        OverlayLength("working_distance", f"WD {working:.1f} mm", last_element_z, state.image_z)
    )
