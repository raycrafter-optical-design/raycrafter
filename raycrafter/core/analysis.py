"""Optical analyses of the bench: spots, through-focus, ray fans, MTF, field curvature, focus.

Every function takes an ``OpticalState``, builds the Optiland system from it and returns a
small result dataclass holding plain numpy arrays, so that the GUI and the HTML report can
draw the results without touching Optiland. Lengths are in mm unless the name says otherwise.

The spots and side-view rays are computed for every field (beam). The other analyses, and
autofocus, use the selected field (``OpticalState.selected_field``). Each field's rays are
launched by ``raycrafter.core.ray_launch`` and traced at the field's own wavelength.

Several analyses avoid re-tracing: after the last surface each ray is a straight line in air,
so its position at any other plane is position + slope * offset (see ``rms_through_focus``).

Rays blocked by a lens rim (see ``optic_builder``) are left out of every analysis (see
``transmitted``). If no light reaches the image plane at all, the results say so: the spot
has no rays (``SpotResult.has_light`` is False) and the curves are NaN or empty.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from optiland.mtf import FFTMTF
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import detector
from raycrafter.core.apertures import open_diameter_mm
from raycrafter.core.fields import source_to_lens_mm, swung_to_angle
from raycrafter.core.optic_builder import (
    build_optic,
    build_optic_for_beam,
    build_optic_for_object,
    is_afocal,
)
from raycrafter.core.ray_launch import (
    AimMemory,
    beam_at_first_lens,
    join_rays,
    launch_fields,
    launch_fields_reporting,
    launch_rays,
    pupil_points,
    trace_rays,
    unaimable_fields,
)
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyElement,
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedLens,
)
from raycrafter.core.stop import filled_stop

SPOT_RINGS = 6  # hexapolar rings for the spot diagram (127 rays)
MTF_RAYS = 128
FIELD_CURVATURE_MAX_ANGLE = 10.0  # degrees
FIELD_CURVATURE_POINTS = 11
FIELD_CURVATURE_FAN_RAYS = 21  # rays per fan for the field curvature estimate
RAY_FAN_RAYS = 41  # rays across the pupil in each ray fan (odd, so one is the chief ray)
PUPIL_PROBE_RAYS = 401  # rays across the beam used to find how much of it gets through
THROUGH_FOCUS_DEPTHS = 4.0  # the through-focus window spans this many depths of focus
THROUGH_FOCUS_MAX_HALF_RANGE_MM = 100.0  # ... but never more than this from the image plane


# ----------------------------------------------------------------------------- results


@dataclass
class SpotResult:
    """Spot diagram data at the image plane.

    ``x`` and ``y`` are relative to the spot centroid, for plotting. The ``position_*`` and
    ``slope_*`` arrays are the rays' absolute transverse positions and slopes (dx/dz, dy/dz)
    at the image plane. With them the rays can be propagated to other planes, which is how
    autofocus and the through-focus plot work without re-tracing. ``numerical_aperture`` is
    the sine of the half-angle of the converging cone (0 for a parallel beam), and
    ``wavelength_um`` the wavelength the rays were traced at.

    Only rays that reach the image plane are included. If none do, the arrays are empty and
    ``rms_radius`` is NaN.
    """

    x: np.ndarray
    y: np.ndarray
    rms_radius: float
    centroid_y: float
    position_x: np.ndarray
    position_y: np.ndarray
    slope_x: np.ndarray
    slope_y: np.ndarray
    numerical_aperture: float
    wavelength_um: float

    @property
    def has_light(self) -> bool:
        """True if at least one ray reaches the image plane."""
        return self.position_x.size > 0


@dataclass
class RayPaths:
    """Ray polylines for drawing: arrays of shape (n_points, n_rays) of x, y and absolute z.

    Each ray starts at the start of the axis and has a point at every surface. A ray blocked
    by a lens rim ends where it meets that lens; its later points are NaN.
    """

    z: np.ndarray
    y: np.ndarray
    x: np.ndarray  # out of the side view, which does not use it


@dataclass
class SystemSummary:
    """First-order (paraxial) properties of the whole lens train."""

    effective_focal_length: float  # mm; infinite for an afocal system
    back_focal_length: float  # mm, last lens vertex to the back focal point; likewise
    # Paraxial transverse magnification from the object plane to the image plane; None for an
    # object at infinity (beams), NaN when the object is on the first lens.
    magnification: float | None = None


@dataclass
class FNumberResult:
    """The f-number, from the part of the beam that gets through every lens.

    When a lens rim cuts the beam, the rim sets the cone of light, so the f-number uses the
    transmitted beam diameter rather than the nominal one (see agent_docs/analyses.md).
    """

    f_number: float  # |effective focal length| / transmitted beam diameter; NaN if no light
    transmitted_beam_diameter: float  # mm of the on-axis beam that gets through every lens
    beam_is_clipped: bool  # True if a lens rim cuts the beam (transmitted < nominal)


@dataclass
class DetectorLight:
    """One field's light at the detector (see ``detector``)."""

    x: np.ndarray  # mm, where each ray that reaches the image plane meets it
    y: np.ndarray
    fraction: float  # of the rays launched, those that land on the active area (0 to 1)


@dataclass
class StopSetValues:
    """What the stop sets for a field that fills it; the values of the other kind are None."""

    diameter_mm: float | None = None  # a beam: its width along y at the source plane
    offset_mm: float | None = None  # a beam: its chief ray's height at the source plane
    numerical_aperture: float | None = None  # an object point: of its cone along y


@dataclass
class FastTrace:
    """What the GUI redraws on every change: every field's spot and rays, and the summary."""

    spots: list[SpotResult]  # one per field, in the order of OpticalState.fields
    paths: list[RayPaths]  # one per field
    summary: SystemSummary | None  # None when there are no lenses
    selected_field_index: int
    # Per field, the (x, y) mm where its chief ray (the real ray through the centre of its
    # pupil) meets the image plane: the real image height. NaN if the chief ray is blocked.
    chief_ray_image_points: list[tuple[float, float]]
    # For every aperture, by element index: the diameter (mm) it is drawn with while open,
    # a little wider than the rays reaching it (see ``apertures``).
    aperture_open_diameters_mm: dict[int, float] = field(default_factory=dict)
    # Per field, its light at the detector: only if there is one and it was asked for.
    detector_light: list[DetectorLight] | None = None
    # While the fields fill the stop: per field, what the stop sets (None for a field that
    # cannot fill it, and is launched as described). Empty otherwise.
    stop_values: list[StopSetValues | None] = field(default_factory=list)

    @property
    def spot(self) -> SpotResult:
        """The selected field's spot."""
        return self.spots[self.selected_field_index]


@dataclass
class ThroughFocusResult:
    """RMS spot radius against image plane position (straight-line propagation of the rays)."""

    offsets: np.ndarray  # mm from the current image plane (positive = further from the lens)
    rms_current: np.ndarray  # mm, for the selected field
    best_offset: float  # mm, where the RMS is smallest
    airy_radius: float | None  # mm; None for a parallel beam


@dataclass
class RayFanResult:
    """Transverse ray aberration at the image plane for the selected field (mm).

    Blocked rays have NaN errors; all are NaN if the chief ray itself is blocked.
    """

    pupil: np.ndarray  # normalised pupil coordinate, -1 to +1
    tangential_error: np.ndarray  # y offset from the chief ray against pupil y
    sagittal_error: np.ndarray  # x offset from the chief ray against pupil x


@dataclass
class MtfResult:
    """MTF for the selected field, with the diffraction limit for reference.

    The arrays are empty when the MTF cannot be computed because the beam is blocked
    (see ``compute_mtf``).
    """

    frequency: np.ndarray  # cycles/mm
    tangential: np.ndarray
    sagittal: np.ndarray
    diffraction_limit: np.ndarray


@dataclass
class FieldCurvatureResult:
    """Best-focus position of tangential and sagittal fans against field angle.

    Shifts are in mm relative to the current image plane (positive = behind it). They are
    NaN at angles where too few rays get through to find a focus.
    """

    angles: np.ndarray  # degrees
    tangential_shift: np.ndarray
    sagittal_shift: np.ndarray


# ------------------------------------------------------------------------- helpers


def transmitted(rays) -> np.ndarray:
    """Boolean mask of the traced rays that reach the image plane.

    Optiland marks a ray blocked by an aperture by setting its intensity to zero; it keeps
    tracing it, and its coordinates may become NaN where it misses a surface. A ray counts
    as transmitted if its intensity is positive and its position and direction are finite.
    """
    coordinates = [np.asarray(getattr(rays, name), dtype=float) for name in "xyLMN"]
    finite = np.logical_and.reduce([np.isfinite(values) for values in coordinates])
    return (np.asarray(rays.i, dtype=float) > 0) & finite


def spot_from_rays(rays, wavelength_um: float, which: slice = slice(None)) -> SpotResult:
    """Build a SpotResult from the transmitted Optiland rays traced to the image plane.

    ``which`` picks the spot's rays out of a trace that holds others too.
    """
    keep = np.zeros(np.size(rays.x), dtype=bool)
    keep[which] = transmitted(rays)[which]
    if not keep.any():
        no_rays = np.empty(0)
        return SpotResult(
            x=no_rays,
            y=no_rays,
            rms_radius=float("nan"),
            centroid_y=0.0,
            position_x=no_rays,
            position_y=no_rays,
            slope_x=no_rays,
            slope_y=no_rays,
            numerical_aperture=0.0,
            wavelength_um=wavelength_um,
        )

    x, y = np.asarray(rays.x, dtype=float)[keep], np.asarray(rays.y, dtype=float)[keep]
    direction_x = np.asarray(rays.L, dtype=float)[keep]
    direction_y = np.asarray(rays.M, dtype=float)[keep]
    direction_z = np.asarray(rays.N, dtype=float)[keep]

    centroid_x, centroid_y = x.mean(), y.mean()
    rms_radius = float(np.sqrt(np.mean((x - centroid_x) ** 2 + (y - centroid_y) ** 2)))

    # Numerical aperture: the largest angle of any ray from the mean direction of the beam
    # (using the mean direction handles tilted beams). A parallel beam gives zero.
    cone_sine = np.hypot(direction_x - direction_x.mean(), direction_y - direction_y.mean())

    return SpotResult(
        x=x - centroid_x,
        y=y - centroid_y,
        rms_radius=rms_radius,
        centroid_y=float(centroid_y),
        position_x=x,
        position_y=y,
        slope_x=direction_x / direction_z,
        slope_y=direction_y / direction_z,
        numerical_aperture=float(cone_sine.max()),
        wavelength_um=wavelength_um,
    )


def rms_through_focus(spot: SpotResult, offsets) -> np.ndarray:
    """RMS spot radius (mm) if the image plane were moved by each of ``offsets`` (mm).

    Each ray is a straight line after the last surface, so its position at a trial plane is
    position + slope * offset. This is vectorised over offsets (rows) and rays (columns).
    All NaN if no light reaches the image plane.
    """
    if not spot.has_light:
        return np.full(len(offsets), np.nan)
    offsets = np.asarray(offsets, dtype=float)[:, None]
    xs = spot.position_x[None, :] + spot.slope_x[None, :] * offsets
    ys = spot.position_y[None, :] + spot.slope_y[None, :] * offsets
    spread = (xs - xs.mean(axis=1, keepdims=True)) ** 2 + (ys - ys.mean(axis=1, keepdims=True)) ** 2
    return np.sqrt(spread.mean(axis=1))


def airy_radius(spot: SpotResult) -> float | None:
    """Radius (mm) of the first dark ring of the spot's Airy pattern, 0.61 lambda / NA.

    Returns None if the numerical aperture is effectively zero (a parallel beam).
    """
    if spot.numerical_aperture < 1e-6:
        return None
    return 0.61 * spot.wavelength_um * 1e-3 / spot.numerical_aperture


def _trace_field(
    state: OpticalState, optic: Optic, beam: AnyField, distribution: str, ray_count: int
) -> RealRays:
    """Launch one field's rays in the given pattern (see ``ray_launch.pupil_points``), trace them."""
    pupil_x, pupil_y = pupil_points(distribution, ray_count)
    return trace_rays(optic, launch_rays(state, beam, optic, pupil_x, pupil_y))


def _trace_spot(state: OpticalState, optic: Optic, beam: AnyField) -> SpotResult:
    """Trace a hexapolar spot for one field."""
    rays = _trace_field(state, optic, beam, "hexapolar", SPOT_RINGS)
    return spot_from_rays(rays, beam.wavelength_um)


def _ray_paths(state: OpticalState, optic: Optic, which: slice) -> RayPaths:
    """x, y and absolute z along the rays ``which`` of the most recent trace, for drawing.

    Row 0 of Optiland's per-surface arrays is the (object) surface at infinity, which leaves
    the rays where they were launched, at the start of the axis; row 1 is the first lens
    surface. A ray blocked by a lens rim is drawn up to the plane of that surface's rim,
    where it would hit the lens mount, and no further.
    """
    # Optiland keeps the per-surface ray positions of the most recent trace on its surfaces.
    z_local = np.array(optic.surfaces.z[:, which], dtype=float)
    x_local = np.array(optic.surfaces.x[:, which], dtype=float)
    y_local = np.array(optic.surfaces.y[:, which], dtype=float)
    direction_z = np.asarray(optic.surfaces.N[:, which], dtype=float)
    slope_x = np.asarray(optic.surfaces.L[:, which], dtype=float) / direction_z
    slope_y = np.asarray(optic.surfaces.M[:, which], dtype=float) / direction_z
    intensity = np.asarray(optic.surfaces.intensity[:, which], dtype=float)

    # Optiland stops a blocked ray where it meets the surface's mathematical continuation
    # beyond the rim (and gives NaN if the sphere does not reach that far). Instead, end it
    # on the plane of the rim: continue its straight line from the previous surface to there.
    for ray_index in range(intensity.shape[1]):
        blocked_at = np.flatnonzero(intensity[:, ray_index] <= 0)
        if blocked_at.size == 0:
            continue
        surface_index = int(blocked_at[0])
        surface = optic.surfaces[surface_index]
        if surface.aperture is not None:  # blocked by a rim (not, say, total internal reflection)
            rim_z = float(surface.geometry.cs.z + surface.geometry.sag(0.0, surface.aperture.r_max))
            previous = surface_index - 1
            z_local[surface_index, ray_index] = rim_z
            distance_z = rim_z - z_local[previous, ray_index]
            for position, slope in ((x_local, slope_x), (y_local, slope_y)):
                position[surface_index, ray_index] = (
                    position[previous, ray_index] + slope[previous, ray_index] * distance_z
                )
        for coordinate in (z_local, x_local, y_local):
            coordinate[surface_index + 1 :, ray_index] = np.nan

    # Shift z so that the first surface sits at the first lens (or the start of the axis).
    first_vertex_z = float(optic.surfaces[1].geometry.cs.z)
    z_absolute = z_local - first_vertex_z + state.first_surface_z()
    return RayPaths(z=z_absolute, y=y_local, x=x_local)


def _aperture_open_diameters(state: OpticalState, optic: Optic) -> dict[int, float]:
    """For every aperture, the diameter (mm) it has while open, from the most recent trace.

    It follows the widest ray that reaches the aperture. After the surfaces in front of it a
    ray is a straight line, so its position there is that on the last of those surfaces plus
    slope times distance. Rays blocked before then do not count; rays the aperture itself
    blocks do, so a set aperture reports what its open size would be.
    """
    diameters = {}
    for element_index, element in enumerate(state.elements):
        if not isinstance(element, PlacedAperture):
            continue
        previous = state.surface_range(element_index)[0] - 1  # 0: the object surface
        x, y, z, direction_x, direction_y, direction_z, intensity = (
            np.asarray(getattr(optic.surfaces, name)[previous], dtype=float)
            for name in ("x", "y", "z", "L", "M", "N", "intensity")
        )
        # Optiland's local z of the aperture (see ``ray_launch._local_z``).
        first_surface_local_z = float(optic.surfaces[1].geometry.cs.z)
        aperture_z = first_surface_local_z + (element.z - state.first_surface_z())
        distance = aperture_z - z
        radius = np.hypot(
            x + direction_x / direction_z * distance, y + direction_y / direction_z * distance
        )
        reaching = radius[(intensity > 0) & np.isfinite(radius)]
        widest = float(reaching.max()) if reaching.size else float("nan")
        diameters[element_index] = open_diameter_mm(widest)
    return diameters


def _system_summary(state: OpticalState, optic: Optic) -> SystemSummary | None:
    """Effective and back focal length from Optiland's paraxial properties.

    Optiland reports the back focal point relative to the image surface, so the back focal
    length is measured from the last lens vertex using the image plane position. Both are
    at the selected field's wavelength (the primary wavelength of ``build_optic``). For a
    finite object the paraxial magnification is added; ``build_optic`` has put Optiland's
    object at the source plane for it.
    """
    if not state.lenses:
        return None
    paraxial = optic.paraxial
    # An afocal system (e.g. two lenses a typed gap apart that makes a beam expander) has no
    # focal point: both lengths are then infinite, which is the answer rather than a fault.
    # Rounding often leaves a huge finite value instead (``is_afocal``).
    # An object on the first lens has no paraxial marginal ray, so no magnification (NaN).
    with np.errstate(divide="ignore", invalid="ignore"):
        back_focal_point_z = state.image_z + float(paraxial.F2())
        effective_focal_length = float(paraxial.f2())
        magnification = float(paraxial.magnification()) if state.has_finite_object else None
    back_focal_length = float(back_focal_point_z - state.lenses[-1].back_z)
    if is_afocal(effective_focal_length):
        effective_focal_length = back_focal_length = float("inf")
    return SystemSummary(
        effective_focal_length=effective_focal_length,
        back_focal_length=back_focal_length,
        magnification=magnification,
    )


# ------------------------------------------------------------------------ analyses


def trace_fast(
    state: OpticalState, detector_ray_count: int = 0, memory: AimMemory | None = None
) -> FastTrace:
    """Trace what the GUI redraws on every change: one system build and one trace.

    Each field gets a hexapolar spot and a fan of ``state.rays_per_field`` rays for the
    side view. All of them are traced together (see ``ray_launch.join_rays``), then shared out again by field.

    With ``detector_ray_count`` above 0 and a detector on the image plane, each field also
    gets that many rays to count the light on it (``FastTrace.detector_light``).

    ``memory`` speeds up aiming the fields at the stop (see ``ray_launch.AimMemory``).
    """
    optic = build_optic(state)
    spot_x, spot_y = pupil_points("hexapolar", SPOT_RINGS)
    fan_x, fan_y = pupil_points("line_y", state.rays_per_field)
    if state.detector is None:
        detector_ray_count = 0
    detector_x, detector_y = detector.pupil_points(detector_ray_count)
    # Each field's rays are its spot's, then its fan's, then its detector's (if any).
    pupil_x = np.concatenate([spot_x, fan_x, detector_x])
    pupil_y = np.concatenate([spot_y, fan_y, detector_y])
    launched, unaimable = launch_fields_reporting(
        state, state.fields, optic, pupil_x, pupil_y, memory
    )
    rays = trace_rays(optic, join_rays(launched))
    stop_values: list[StopSetValues | None] = []
    if filled_stop(state) is not None:
        fan = slice(spot_x.size, spot_x.size + fan_x.size)
        stop_values = [
            None if number in unaimable else _stop_set_values(state, beam, launched[number], fan)
            for number, beam in enumerate(state.fields)
        ]

    getting_through = transmitted(rays)
    spots, paths, chief_ray_image_points, detector_light = [], [], [], []
    for field_number, beam in enumerate(state.fields):
        first_ray = field_number * pupil_x.size
        spot_rays = slice(first_ray, first_ray + spot_x.size)
        fan_rays = slice(spot_rays.stop, spot_rays.stop + fan_x.size)
        if detector_ray_count:
            detector_rays = slice(fan_rays.stop, first_ray + pupil_x.size)
            detector_light.append(_detector_light(state, rays, getting_through, detector_rays))
        spots.append(spot_from_rays(rays, beam.wavelength_um, spot_rays))
        paths.append(_ray_paths(state, optic, fan_rays))
        chief_ray = spot_rays.stop + state.rays_per_field // 2  # the middle of the fan
        if getting_through[chief_ray]:
            chief_ray_image_points.append((float(rays.x[chief_ray]), float(rays.y[chief_ray])))
        else:
            chief_ray_image_points.append((float("nan"), float("nan")))
    return FastTrace(
        spots,
        paths,
        _system_summary(state, optic),
        state.selected_field_index,
        chief_ray_image_points,
        _aperture_open_diameters(state, optic),
        detector_light if detector_ray_count else None,
        stop_values,
    )


def _stop_set_values(
    state: OpticalState, light: AnyField, launched: RealRays, fan: slice
) -> StopSetValues:
    """What the stop has set for a field, read from the fan along y of its launched rays:
    the fan's ends cross the bottom and top of the stop, its middle the centre."""
    y = np.asarray(launched.y, dtype=float)[fan]
    directions = np.column_stack(
        [np.asarray(getattr(launched, name), dtype=float)[fan] for name in "LMN"]
    )
    if isinstance(light, ObjectPoint):
        # The sine of half the angle between the two outermost rays.
        cosine = float(np.clip(directions[0] @ directions[-1], -1.0, 1.0))
        return StopSetValues(numerical_aperture=float(np.sin(0.5 * np.arccos(cosine))))
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    crossing = y + distance_mm * directions[:, 1] / directions[:, 2]
    return StopSetValues(
        diameter_mm=float(abs(crossing[-1] - crossing[0])),
        offset_mm=float(crossing[crossing.size // 2]),
    )


def _detector_light(
    state: OpticalState, rays, getting_through: np.ndarray, which: slice
) -> DetectorLight:
    """The light of the rays ``which`` picks out of a trace to the image plane."""
    assert state.detector is not None  # such rays are only launched when there is one
    arrived = getting_through[which]
    x = np.asarray(rays.x, dtype=float)[which][arrived]
    y = np.asarray(rays.y, dtype=float)[which][arrived]
    on_it = np.count_nonzero(detector.contains(state.detector, x, y))
    return DetectorLight(x=x, y=y, fraction=float(on_it) / arrived.size)


def compute_detector(
    state: OpticalState, ray_count: int = detector.DETECTOR_RAYS
) -> list[DetectorLight]:
    """Each field's light at the detector, in the order of the fields.

    Raises
    ------
    ValueError
        If there is no detector.
    """
    if state.detector is None:
        raise ValueError("There is no detector")
    optic = build_optic(state)
    pupil_x, pupil_y = detector.pupil_points(ray_count)
    rays = trace_rays(optic, join_rays(launch_fields(state, state.fields, optic, pupil_x, pupil_y)))
    getting_through = transmitted(rays)
    return [
        _detector_light(
            state,
            rays,
            getting_through,
            slice(field_number * ray_count, (field_number + 1) * ray_count),
        )
        for field_number in range(len(state.fields))
    ]


def trace_ray_bundles(state: OpticalState, rings: int) -> list[RayPaths]:
    """Every field's rays in a hexapolar pattern of ``rings`` rings, as paths in 3D.

    For the 3D views (``raycrafter.core.scene``), which show the whole width of each beam,
    not just the fan in the plane of the side view.
    """
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    trace_rays(optic, join_rays(launch_fields(state, state.fields, optic, pupil_x, pupil_y)))
    return [
        _ray_paths(state, optic, slice(start, start + pupil_x.size))
        for start in range(0, len(state.fields) * pupil_x.size, pupil_x.size)
    ]


def trace_spot(state: OpticalState) -> SpotResult:
    """Trace the spot of the selected field only."""
    return _trace_spot(state, build_optic(state), state.selected_field)


def compute_through_focus(state: OpticalState, fast_trace: FastTrace) -> ThroughFocusResult:
    """RMS spot radius of the selected field for image planes either side of the current one.

    The window is a few depths of focus (lambda / NA^2) wide, spans both the current image
    plane and the best focus so both are always visible, and cannot reach back into the
    last lens.
    """
    spot = fast_trace.spot
    if not spot.has_light:
        offsets = np.linspace(-1.0, 1.0, 161)
        return ThroughFocusResult(
            offsets=offsets,
            rms_current=np.full(offsets.size, np.nan),
            best_offset=0.0,
            airy_radius=None,
        )
    max_offset = THROUGH_FOCUS_MAX_HALF_RANGE_MM
    min_offset = max(state.last_back_z() - state.image_z + 0.5, -max_offset)

    # A wide, coarse scan finds the best focus wherever it is; a fine scan then refines it.
    coarse_offsets = np.linspace(min_offset, max_offset, 400)
    coarse_best = coarse_offsets[np.argmin(rms_through_focus(spot, coarse_offsets))]
    coarse_step = coarse_offsets[1] - coarse_offsets[0]
    fine_offsets = np.linspace(coarse_best - coarse_step, coarse_best + coarse_step, 201)
    best_offset = float(fine_offsets[np.argmin(rms_through_focus(spot, fine_offsets))])

    wavelength_mm = spot.wavelength_um * 1e-3
    if spot.numerical_aperture > 1e-4:
        half_range = THROUGH_FOCUS_DEPTHS * wavelength_mm / spot.numerical_aperture**2
    else:
        half_range = max_offset
    half_range = float(np.clip(half_range, 0.5, max_offset))

    low = max(min(0.0, best_offset) - half_range, min_offset)
    high = min(max(0.0, best_offset) + half_range, max_offset)
    offsets = np.linspace(low, high, 161)
    return ThroughFocusResult(
        offsets=offsets,
        rms_current=rms_through_focus(spot, offsets),
        best_offset=best_offset,
        airy_radius=airy_radius(spot),
    )


def compute_ray_fan(state: OpticalState) -> RayFanResult:
    """Transverse ray aberration of the selected field at the image plane.

    Two fans of rays across the beam are traced: one along y (tangential) and one along x
    (sagittal). For each ray the error is its image-plane position minus that of the chief
    ray, which is the middle ray of the fan. The fans run from -1 to +1 in the normalised
    pupil coordinate.
    """
    optic = build_optic(state)
    beam = state.selected_field
    fans = {
        distribution: _trace_field(state, optic, beam, distribution, RAY_FAN_RAYS)
        for distribution in ("line_y", "line_x")
    }

    def errors_from_chief_ray(fan, coordinate: str) -> np.ndarray:
        """Image-plane position minus the chief ray's, NaN for blocked rays."""
        position = np.where(
            transmitted(fan), np.asarray(getattr(fan, coordinate), dtype=float), np.nan
        )
        return position - position[RAY_FAN_RAYS // 2]

    return RayFanResult(
        pupil=np.linspace(-1.0, 1.0, RAY_FAN_RAYS),
        tangential_error=errors_from_chief_ray(fans["line_y"], "y"),
        sagittal_error=errors_from_chief_ray(fans["line_x"], "x"),
    )


def compute_f_number(state: OpticalState) -> FNumberResult | None:
    """The f-number from the transmitted beam diameter; None without lenses or beams, or for
    an afocal system.

    The beam is the selected field, put on axis (see ``transmitted_beam_diameter``). This
    needs an extra trace, so it is not part of ``trace_fast``: the GUI computes it only
    once nothing is being dragged. A finite object has no beam diameter, so it gets None;
    its image-side NA is in the spot (``SpotResult.numerical_aperture``).
    """
    beam = state.selected_field
    if not state.lenses or not isinstance(beam, BeamField):
        return None
    optic = build_optic(state)
    transmitted_diameter_mm, launched_diameter_mm = _measure_transmitted_diameter(state, optic)
    with np.errstate(divide="ignore", invalid="ignore"):  # as in ``_system_summary``
        effective_focal_length = float(optic.paraxial.f2())
    if is_afocal(effective_focal_length):
        return None  # an afocal system, such as a 4f relay, has no f-number
    if transmitted_diameter_mm > 0.0:
        f_number = abs(effective_focal_length) / transmitted_diameter_mm
    else:
        f_number = float("nan")
    return FNumberResult(
        f_number=f_number,
        transmitted_beam_diameter=transmitted_diameter_mm,
        beam_is_clipped=transmitted_diameter_mm < launched_diameter_mm * (1.0 - 1e-9),
    )


def transmitted_beam_diameter(state: OpticalState) -> float:
    """Diameter (mm) of the part of the selected field's beam that gets through every lens.

    The beam is taken on axis (no angle or offset), so this measures what the lens rims
    allow, not vignetting. See ``_measure_transmitted_diameter``.
    """
    return _measure_transmitted_diameter(state, build_optic(state))[0]


def _measure_transmitted_diameter(state: OpticalState, optic: Optic) -> tuple[float, float]:
    """The on-axis beam's diameter (mm) that gets through, and the diameter launched.

    A dense fan of rays across the selected field's beam, put on axis, is traced, and the
    widest ray that gets through sets the transmitted diameter (0 if none does). Widths are
    measured where the rays cross the source plane, from the middle (chief) ray, so they
    are right whether the beam is launched as described or to fill the stop. Only a beam
    has a diameter.

    Raises
    ------
    TypeError
        If the selected field is an object point.
    """
    beam = state.selected_field
    if not isinstance(beam, BeamField):
        raise TypeError("Only a beam has a transmitted diameter; this field is an object point")
    on_axis_beam = replace(beam, angle_deg=0.0, offset_mm=0.0)
    pupil_x, pupil_y = pupil_points("line_y", PUPIL_PROBE_RAYS)
    rays = launch_rays(state, on_axis_beam, optic, pupil_x, pupil_y)
    # Where each ray crosses the source plane, read before the trace moves the rays on.
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    crossing = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    half_widths = np.abs(crossing - crossing[PUPIL_PROBE_RAYS // 2])
    launched = np.asarray(rays.i, dtype=float) > 0  # all, unless some could not be aimed
    getting_through = transmitted(trace_rays(optic, rays))
    nominal = 2.0 * float(half_widths[launched].max(initial=0.0))
    return 2.0 * float(half_widths[getting_through].max(initial=0.0)), nominal


@dataclass(frozen=True)
class StopClipper:
    """What cuts the light before the aperture stop does: an element or a mount.

    Attributes
    ----------
    element_index : int or None
        The element, if it is one.
    mount_index : int or None
        The mount whose bore it is, if it is one.
    """

    element_index: int | None = None
    mount_index: int | None = None


def stop_clipped_by(state: OpticalState) -> StopClipper | None:
    """What cuts the selected field's on-axis light before the stop does.

    Only while the fields fill the stop: the on-axis field is aimed to fill it, and an
    element or a mount's bore in front that blocks any of those rays means the stop is not
    what limits them. Off-axis clipping is ordinary vignetting and is not reported. The first
    in the light's path is named; None if nothing clips.
    """
    stop = filled_stop(state)
    if stop is None:
        return None
    selected = state.selected_field
    on_axis: AnyField
    if isinstance(selected, ObjectPoint):
        on_axis = replace(selected, height_x_mm=0.0, height_y_mm=0.0)
    else:
        on_axis = replace(selected, angle_deg=0.0)
    optic = build_optic(state)
    _trace_field(state, optic, on_axis, "line_y", PUPIL_PROBE_RAYS)
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)  # one row for each surface
    stop_surface = state.surface_range(stop.element_index)[0]

    surface = 0  # the object surface
    for item in state.surface_sequence():
        for _number in range(item.surface_count):
            surface += 1
            if surface >= stop_surface:
                return None
            # A ray dies here only if it was alive before: one that could not be aimed, or
            # was blocked earlier, is not counted.
            lost = (intensity[surface] <= 0) & (intensity[surface - 1] > 0)
            if lost.any():
                return clipper_of(state, optic, item, surface, lost)
    return None


def clipper_of(
    state: OpticalState, optic: Optic, item: AnyElement, surface: int, lost: np.ndarray
) -> StopClipper:
    """Who blocked the rays ``lost`` at ``surface``, which belongs to ``item``: an element,
    or a mount, whose bore is a surface of its own or narrows a lens face."""
    for element_index, element in enumerate(state.elements):
        if element is not item:
            continue
        if isinstance(element, PlacedLens):
            x, y = (
                np.asarray(getattr(optic.surfaces, name)[surface], dtype=float)[lost]
                for name in ("x", "y")
            )
            if np.all(np.hypot(x, y) <= element.semi_aperture):  # inside the lens's own rim
                for z, diameter_mm, mount_index in state.bore_ends():
                    inside = element.z <= z <= element.back_z
                    if inside and diameter_mm / 2.0 < element.semi_aperture:
                        return StopClipper(mount_index=mount_index)
        return StopClipper(element_index=element_index)
    assert isinstance(item, PlacedAperture)  # a bore's end, which is no element
    return StopClipper(
        mount_index=next(
            mount_index
            for z, diameter_mm, mount_index in state.bore_ends()
            if z == item.z and diameter_mm == item.diameter_mm
        )
    )


def open_aperture_diameter_mm(state: OpticalState, element_index: int) -> float:
    """The diameter (mm) an open aperture is drawn with now, to two decimals."""
    return round(trace_fast(state).aperture_open_diameters_mm[element_index], 2)


def compute_mtf(state: OpticalState) -> MtfResult:
    """Diffraction MTF (FFT method) of the selected field, up to the cutoff frequency.

    Returns tangential and sagittal curves plus the ideal diffraction-limited curve for the
    same cutoff, so the user can see how far the system is from perfect.

    This uses Optiland's own object and pupil model (``build_optic_for_beam``), which cannot
    describe a field's offset: the MTF is for the beam centred on the first lens. A source
    plane in front of the first lens is allowed for by carrying the beam forward to the lens
    (``ray_launch.beam_at_first_lens``). An object point is described exactly, by its height
    and object-space NA (``build_optic_for_object``); its chief ray is aimed at the centre of
    the first lens there too.

    Optiland's MTF needs the ray through the edge of the pupil, so when a lens rim cuts the
    beam the MTF is computed for the part of the beam that gets through on axis (which is
    what the lens actually transmits). If the beam is cut further at the field's angle
    (vignetting), or a rim cuts an object point's cone, Optiland cannot compute the MTF and
    the result is empty.
    """
    no_result = MtfResult(np.empty(0), np.empty(0), np.empty(0), np.empty(0))
    try:
        # A stop imaged to infinity (telecentric) makes Optiland's pupil position divide by
        # zero; such a result is not finite, and is dropped below.
        with np.errstate(divide="ignore", invalid="ignore"):
            optic = _optic_for_mtf(state)
            if optic is None:
                return no_result
            mtf = FFTMTF(optic, num_rays=MTF_RAYS)
    except ValueError:
        # Optiland raises "Working F/# could not be calculated due to raytrace errors" when
        # the edge-of-pupil ray is blocked at this field angle.
        return no_result
    cutoff = float(mtf.max_freq)
    if not (np.isfinite(cutoff) and np.isfinite(np.asarray(mtf.mtf[0], dtype=float)).all()):
        return no_result
    frequency = np.asarray(mtf.freq_tang[0], dtype=float)
    keep = frequency <= cutoff

    # MTF of an aberration-free circular pupil.
    ratio = np.clip(frequency[keep] / cutoff, 0.0, 1.0)
    ideal = (2 / np.pi) * (np.arccos(ratio) - ratio * np.sqrt(1 - ratio**2))
    return MtfResult(
        frequency=frequency[keep],
        tangential=np.asarray(mtf.mtf[0][0], dtype=float)[keep],
        sagittal=np.asarray(mtf.mtf[0][1], dtype=float)[keep],
        diffraction_limit=ideal,
    )


def _optic_for_mtf(state: OpticalState) -> Optic | None:
    """The system with Optiland's object and pupil set for the selected field's MTF.

    None if no part of the selected beam gets through on axis (see ``compute_mtf``).
    """
    stop = filled_stop(state)
    if stop is not None:
        optic = build_optic(state)
        if state.selected_field_index in unaimable_fields(state, optic):
            state = replace(state, fields_fill_stop=False)  # it is launched as typed
    light = state.selected_field
    if isinstance(light, ObjectPoint):
        return build_optic_for_object(state, light)
    beam_at_lens = beam_at_first_lens(state, light)
    # Both diameters are at the source plane; the beam's width scales the same way to the lens.
    width_scale = beam_at_lens.diameter_mm / light.diameter_mm
    beam_diameter_mm = min(light.diameter_mm, transmitted_beam_diameter(state)) * width_scale
    if beam_diameter_mm <= 0.0:
        return None
    return build_optic_for_beam(state, beam_at_lens, beam_diameter_mm=beam_diameter_mm)


def _best_focus_offset(position: np.ndarray, slope: np.ndarray) -> float:
    """Offset along z that minimises the variance of position + slope * offset.

    Setting the derivative of var(position + slope * t) to zero gives the closed form
    t = -cov(position, slope) / var(slope). NaN if fewer than three rays are given (too few
    to define a focus; blocked rays are left out by the caller).
    """
    if position.size < 3:
        return float("nan")
    slope_variance = np.var(slope)
    if slope_variance < 1e-18:
        return 0.0
    return float(-np.cov(position, slope, bias=True)[0, 1] / slope_variance)


def compute_field_curvature(state: OpticalState) -> FieldCurvatureResult:
    """Best-focus shift of the tangential and sagittal fans for field angles 0 to 10 degrees.

    The selected field's beam is swung through the angles. At each angle a fan of rays
    across the beam is traced to the image plane (a line in y for tangential, in x for
    sagittal), and its best focus found in closed form (see ``_best_focus_offset``). Zero
    means the image plane is in focus. This is used instead of Optiland's
    ``FieldCurvature`` class (see agent_docs/analyses.md).

    An object point is moved instead, below the axis, so that its chief ray rises through
    the same angles (see ``fields.swung_to_angle``). With the object on the first lens every
    shift is NaN.
    """
    angles = np.linspace(0.0, FIELD_CURVATURE_MAX_ANGLE, FIELD_CURVATURE_POINTS)
    optic = build_optic(state)
    selected = state.selected_field
    if isinstance(selected, ObjectPoint) and source_to_lens_mm(state) <= 0.0:
        no_focus = np.full(angles.size, np.nan)
        return FieldCurvatureResult(angles, no_focus, no_focus.copy())

    swung_fields = [swung_to_angle(state, selected, angle) for angle in angles]

    # Every angle's two fans (along y, then along x) in one launch and one trace.
    count = FIELD_CURVATURE_FAN_RAYS
    along_y, along_x = pupil_points("line_y", count), pupil_points("line_x", count)
    pupil_x = np.concatenate([along_y[0], along_x[0]])
    pupil_y = np.concatenate([along_y[1], along_x[1]])
    rays = trace_rays(optic, join_rays(launch_fields(state, swung_fields, optic, pupil_x, pupil_y)))
    through = transmitted(rays)
    x, y = np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)
    direction_z = np.asarray(rays.N, dtype=float)
    slope_x = np.asarray(rays.L, dtype=float) / direction_z
    slope_y = np.asarray(rays.M, dtype=float) / direction_z

    tangential: list[float] = []
    sagittal: list[float] = []
    for number in range(angles.size):
        first = number * pupil_x.size
        for positions, slopes, shifts, start in (
            (y, slope_y, tangential, first),
            (x, slope_x, sagittal, first + count),
        ):
            fan = slice(start, start + count)
            keep = through[fan]
            shifts.append(_best_focus_offset(positions[fan][keep], slopes[fan][keep]))

    return FieldCurvatureResult(angles, np.array(tangential), np.array(sagittal))
