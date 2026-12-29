"""Where scanned beams cross behind the lenses, and how far the beam's centre moves.

Beams that tilt about the source plane and leave collimated cross the axis
somewhere behind the lenses: the pupil, where an objective's back aperture would go. Two things
decide how still the beam is there:

- **Where the source plane is.** Near the axis the beams cross at the image of the source plane.
  In a 4f relay the source plane is at the front focal point F of the first lens (or assembly),
  and that image is at the back focal point F' of the second.
- **Aberration.** Real lenses cross the beams at larger angles elsewhere (spherical aberration
  of the pupil), so no plane has every beam perfectly still.

The selected field is swung from 0 to the largest angle of the design's fields. With scanning
mirrors part way along the path (#375) the fast scanner is turned instead
(``fields.swung_to_angle``): the beams swing about it, so it takes the source plane's part
below, and the centre is measured along the plane it scans in (``scanners.sweep_direction``). The centre of
each beam (the centroid of its rays that get through) is a straight line behind the last lens,
so one trace gives where it is on every plane there.

It has no Qt code.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from scipy.optimize import minimize_scalar

from raycrafter.core import scanners
from raycrafter.core.beam_profile import weighted_mean
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.field_sweep import default_max_angle_deg
from raycrafter.core.fields import chief_ray_angle_deg, has_one_beam_angle, swung_to_angle
from raycrafter.core.focal_links import ON_FOCUS_MM, on_focus_tolerance_mm
from raycrafter.core.focusing import FURTHEST_IMAGE_MM
from raycrafter.core.image_surface import on_vertex_plane
from raycrafter.core.key_planes import KeyPlane, focal_planes, lens_unit, one_section
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    trace_rays,
)
from raycrafter.core.spot_pupil import quadrature_pupil
from raycrafter.core.spots import SpotResult, spot_from_rays
from raycrafter.core.state import BeamField, OpticalState
from raycrafter.core.stop import filled_stop, stop_z_mm

NEAR_AXIS_DEG = 0.1  # a beam this close to the axis shows where the paraxial beams cross
CURVE_POINTS = 21  # angles from 0 to the largest, for the curves of the beam's movement
# The beam's movement is worth pointing out when it is more than this share of its width.
NOTICEABLE_SHIFT = 0.05


@dataclass(frozen=True)
class PlaneOffset:
    """How far one plane is from the focal point a 4f relay would have it on."""

    plane: str  # e.g. "Source plane"
    z_mm: float
    target: str  # e.g. "F of AC508-075-A"
    target_z_mm: float
    tolerance_mm: float = ON_FOCUS_MM

    @property
    def offset_mm(self) -> float:
        """Positive when the plane is further along the axis than the focal point."""
        return self.z_mm - self.target_z_mm

    @property
    def is_on_it(self) -> bool:
        """Whether the plane is on the focal point."""
        return abs(self.offset_mm) <= self.tolerance_mm


@dataclass
class BeamCrossingResult:
    """The centre of the beam behind the lenses against scan angle.

    ``angles_deg`` starts at 0. ``centre_mm`` and ``slope`` give each beam's centre on the image
    plane and its dy/dz there, NaN where no light arrives. The relay's focal points
    (``offsets`` and ``rear_focal``) are known only for a design of exactly two lenses or
    assemblies, each with focal points.
    """

    unavailable_reason: str = ""
    field_index: int = 0  # the field that was swung
    angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    centre_mm: np.ndarray = field(default_factory=lambda: np.empty(0))
    slope: np.ndarray = field(default_factory=lambda: np.empty(0))
    # Of each beam's rays, the share that get through; 0 if it cannot fill the stop.
    share_through: np.ndarray = field(default_factory=lambda: np.empty(0))
    field_angles_deg: tuple[float, ...] = ()  # the angles to list: the fields', off the axis
    image_z_mm: float = float("nan")
    last_lens_z_mm: float = float("nan")  # the back of the last lens
    on_axis: SpotResult | None = None  # the rays of the beam at 0 degrees
    pivot_name: str = "Source plane"  # what the beams swing about
    offsets: tuple[PlaneOffset, ...] = ()
    rear_focal: KeyPlane | None = None  # F' of the second lens or assembly
    least_shift_z_mm: float = float("nan")  # NaN if that is not behind the lenses

    def index_of(self, angle_deg: float) -> int:
        """The position of an angle of the sweep in the arrays."""
        return int(np.argmin(np.abs(self.angles_deg - angle_deg)))

    def centre_at(self, z_mm: float) -> np.ndarray:
        """Each beam's centre (mm) on the plane at ``z_mm``, from where the on-axis beam's is."""
        centres = self.centre_mm + self.slope * (z_mm - self.image_z_mm)
        return centres - centres[0]

    def max_shift_mm(self, z_mm: float) -> float:
        """The furthest (mm) the beam's centre gets from the on-axis beam's on that plane."""
        return float(np.nanmax(np.abs(self.centre_at(z_mm))))

    def beam_diameter_mm(self, z_mm: float) -> float:
        """The width of the on-axis beam on the plane at ``z_mm``: a Gaussian beam's 1/e^2 diameter,
        or to the edge of the light where something cuts it closer in."""
        spot, offset_mm = self.on_axis, z_mm - self.image_z_mm
        assert spot is not None  # set whenever there is a result
        x = spot.position_x + spot.slope_x * offset_mm
        y = spot.position_y + spot.slope_y * offset_mm
        from_x, from_y = weighted_mean(x, spot.weight), weighted_mean(y, spot.weight)
        width_mm = float(2.0 * np.hypot(x - from_x, y - from_y).max())
        # The rays of a scanned Gaussian beam go beyond its 1/e^2 radius (``scanners``).
        return width_mm * min(1.0, spot.light_fill_factor or 1.0)

    @property
    def crossing_z_mm(self) -> np.ndarray:
        """Where each beam's centre crosses the on-axis beam's; NaN at 0 degrees and where the
        two are parallel. In front of the last lens it is virtual."""
        height = self.centre_mm - self.centre_mm[0]
        slope = self.slope - self.slope[0]
        with np.errstate(divide="ignore", invalid="ignore"):
            crossing = self.image_z_mm - height / slope
        crossing[~(np.abs(crossing - self.last_lens_z_mm) <= FURTHEST_IMAGE_MM)] = np.nan
        crossing[0] = np.nan
        return crossing

    @property
    def pivot_is_off_focus(self) -> bool:
        """Whether the source plane (or filled stop) of a two-lens relay is off the first F."""
        return bool(self.offsets) and not self.offsets[0].is_on_it

    @property
    def moves_noticeably(self) -> bool:
        """Whether the beam moves visibly where it is meant to stay still: on F' of a two-lens
        relay, else on the image plane."""
        if self.unavailable_reason:
            return False
        z = self.image_z_mm if self.rear_focal is None else self.rear_focal.z_mm
        return self.max_shift_mm(z) > NOTICEABLE_SHIFT * self.beam_diameter_mm(z)


def _on_vertex_plane(state: OpticalState, spot: SpotResult) -> SpotResult:
    """The spot with its rays' positions on the plane through the image's vertex."""
    x, y = on_vertex_plane(state, spot.position_x, spot.position_y, spot.slope_x, spot.slope_y)
    return replace(spot, position_x=x, position_y=y)


def compute_beam_crossing(state: OpticalState) -> BeamCrossingResult:
    """Where the beams cross behind the lenses (see the module docstring).

    It applies to beams at two or more angles that leave the system collimated; otherwise the
    result only says why not, in ``unavailable_reason``.
    """
    if not state.focusing_elements:
        return BeamCrossingResult(unavailable_reason="No lens on the bench")
    scanned = scanners.is_scanned(state, state.selected_field)
    if state.has_finite_object or (has_one_beam_angle(state) and not scanned):
        return BeamCrossingResult(unavailable_reason="It takes beams at two or more angles")
    selected = state.selected_field
    on_axis_state = replace(
        state, fields=[swung_to_angle(state, selected, 0.0)], selected_field_index=0
    )
    if not compute_collimation(on_axis_state).is_collimated:
        return BeamCrossingResult(unavailable_reason="The output is not collimated")

    largest = default_max_angle_deg(state)
    beams = [light for light in state.fields if isinstance(light, BeamField)]
    field_angles = {
        abs(chief_ray_angle_deg(state, beam))
        for beam in beams
        if chief_ray_angle_deg(state, beam) != 0.0
    }
    if len(field_angles) == 1:
        field_angles.add(largest / 2.0)
    angles = np.unique(
        [*np.linspace(0.0, largest, CURVE_POINTS), min(NEAR_AXIS_DEG, largest), *field_angles]
    )

    # One trace of every angle; the first (0 degrees) is what the others are measured from.
    optic = build_optic(state)
    pattern = quadrature_pupil()  # nothing here is drawn
    pupil_x, pupil_y = pattern.x, pattern.y
    swung = [swung_to_angle(state, selected, angle) for angle in angles]
    launched, unaimable = launch_fields_reporting(state, swung, optic, pupil_x, pupil_y)
    rays = trace_rays(optic, join_rays(launched))
    weights = [pattern.weights(state, light) for light in swung]
    spots = [
        spot_from_rays(
            rays,
            selected.wavelength_um,
            slice(number * pupil_x.size, (number + 1) * pupil_x.size),
            weights=weights[number],
            drawn=pattern.drawn,
            gaussian_radii=pattern.gaussian_radii(state, light),  # for the beam's width
            image_index=image_index(state, selected.wavelength_nm),
        )
        for number, light in enumerate(swung)
    ]
    # Everything here is about planes: carry the rays back from a curved image.
    spots = [_on_vertex_plane(state, spot) for spot in spots]
    if not spots[0].has_light or 0 in unaimable:
        return BeamCrossingResult(unavailable_reason="No light gets through on the axis")
    # A beam that cannot fill the stop is launched as typed, so it says nothing here.
    seen = np.array([spot.has_light for spot in spots])
    seen[unaimable] = False

    offsets, rear_focal = _relay_focal_points(state)
    # Along the plane of the sweep: y, unless a scanner turns the light another way.
    along_x, along_y = scanners.sweep_direction(state, selected)

    def along(spot: SpotResult, x: np.ndarray, y: np.ndarray, use: bool) -> float:
        return _mean(along_x * x + along_y * y, spot.weight, use)

    result = BeamCrossingResult(
        field_index=state.selected_field_index,
        angles_deg=angles,
        centre_mm=np.array(
            [along(spot, spot.position_x, spot.position_y, use) for spot, use in zip(spots, seen)]
        ),
        slope=np.array(
            [along(spot, spot.slope_x, spot.slope_y, use) for spot, use in zip(spots, seen)]
        ),
        share_through=np.where(
            seen,
            [spot.weight.sum() / launched.sum() for spot, launched in zip(spots, weights)],
            0.0,
        ),
        field_angles_deg=tuple(sorted(float(angle) for angle in field_angles)),
        image_z_mm=state.image_z,
        last_lens_z_mm=state.focusing_elements[-1].back_z,
        on_axis=spots[0],
        pivot_name=_pivot(state)[0],
        offsets=offsets,
        rear_focal=rear_focal,
    )
    result.least_shift_z_mm = _least_shift_z(result)
    return result


def _mean(values: np.ndarray, weights: np.ndarray, use: bool) -> float:
    """The weighted mean, or NaN for a beam that is wholly blocked or not to be used."""
    return weighted_mean(values, weights) if use else float("nan")


def _relay_focal_points(state: OpticalState) -> tuple[tuple[PlaneOffset, ...], KeyPlane | None]:
    """How far the planes of a two-lens (or two-assembly) design are from a 4f relay's, and F'
    of the second; nothing for any other design."""
    units = dict.fromkeys(lens_unit(state, index) for index in range(len(state.elements)))
    # In one section (#404): a relay of cylinders is judged by its y-z section's focal points
    planes = [one_section(focal_planes(state, unit)) for unit in units if unit]
    if len(planes) != 2 or not all(planes):
        return (), None
    (first_front, first_rear), (second_front, second_rear) = planes
    pivot_name, pivot_z = _pivot(state)
    rows = (
        (pivot_name, pivot_z, f"F of {first_front.owner}", first_front),
        (f"F of {second_front.owner}", second_front.z_mm, f"F′ of {first_rear.owner}", first_rear),
        ("Image plane", state.image_z, f"F′ of {second_rear.owner}", second_rear),
    )
    offsets = tuple(
        PlaneOffset(name, z, target, plane.z_mm, on_focus_tolerance_mm(plane.distance_mm or 0.0))
        for name, z, target, plane in rows
    )
    return offsets, second_rear


def _pivot(state: OpticalState) -> tuple[str, float]:
    """What the beams swing about, and its z (mm): the fast scanning mirror part way along the
    path (#375), the aperture stop while the fields fill it, or the source plane."""
    if scanners.is_scanned(state, state.selected_field):
        mirror = scanners.fast_mirror(state)
        return mirror.name, mirror.z
    stop = filled_stop(state)
    if stop is not None:
        return "Aperture stop", stop_z_mm(state.elements[stop.element_index])
    return "Source plane", state.source_z


def _least_shift_z(result: BeamCrossingResult) -> float:
    """The plane behind the lenses where the beam's centre moves least; NaN if that is at the
    last lens or beyond reach, as for beams that cross only virtually."""
    low = result.last_lens_z_mm
    high = low + FURTHEST_IMAGE_MM
    # The largest of several |straight line| is convex, so a bounded search finds its minimum.
    found = minimize_scalar(
        result.max_shift_mm, bounds=(low, high), method="bounded", options={"xatol": 1e-3}
    )
    z = float(found.x)
    return z if low + 0.1 < z < high - 0.1 else float("nan")
