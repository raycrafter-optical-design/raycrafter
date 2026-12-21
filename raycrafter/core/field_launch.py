"""The rays of one field as it is described, whatever the stop (``ray_launch`` says which
launch a field gets).

There are two kinds of field, each with its own launcher; ``launch_as_described`` picks the
right one.

A beam (``BeamField``, ``launch_beam``) starts at the start of the axis (``AXIS_START_Z``),
so the side view can draw it from there. Each ray's height and slope are worked out from
where it crosses the beam's reference plane (the source plane, ``OpticalState.source_z``):

- a ray at pupil point (px, py), normalised to the beam radius r, crosses the reference
  plane at x = offset_x + px r, y = offset + py r;
- its slope is the beam angle plus the vergence: dy/dz = tan(angle) - V py r and
  dx/dz = tan(angle_x) - V px r, with V in 1/mm. A converging
  beam (V > 0) thus aims at a point 1000/V mm beyond the reference plane, which is how a
  real point object would light the lens.

An object point (``ObjectPoint``, ``launch_from_point``) is a point on the source plane, and
its rays start there and run to the entrance pupil, as in Zemax (see ``launch_from_point``).

A beam's vignetting factors (``BeamField.vignetting``, Zemax's VDX VDY VCX VCY VAN) change which
part of the pupil its pupil points mean: ``vignetted_pupil``. It is applied before anything
else, here and in the aiming at a stop.

A beam with ``round_across_beam`` fills an ellipse there, ``diameter`` wide and ``diameter`` /
cos(angle to the axis) long along the projection of its tilt (``_section_offsets``): a laser
beam is round across itself, and a mirror does not change that.

With the scan mirror on (``raycrafter.core.scan_mirror``), a beam's rays instead fill the face
of the mirror turned for its angle: (px, py) says where on the face a ray leaves it. The
beam's offset, always 0 for the mirror's own beams, moves the mirror across the axis (a
tolerance analysis's scanner placed off it, #254).

``beam_at_first_lens`` gives a beam described at the first lens instead, for the analyses
that use Optiland's own object and pupil there.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
from optiland.distribution import create_distribution
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import scan_mirror, scanners
from raycrafter.core.media import medium_index
from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.scanner_optiland import SCAN_ANGLES_ATTRIBUTE
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyField,
    BeamField,
    GuideRays,
    ObjectPoint,
    OpticalState,
)


def beam_slope_x(beam: BeamField) -> float:
    """dx/dz of a beam's central ray."""
    return float(np.tan(np.radians(beam.angle_x_deg)))


def beam_slope_y(beam: BeamField) -> float:
    """dy/dz of a beam's central ray."""
    return float(np.tan(np.radians(beam.angle_deg)))


def vignetted_pupil(
    beam: BeamField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """The pupil points a beam's rays really go to, once its vignetting factors are applied.

    Zemax's vignetting factors (``VignettingFactors``) take the rays of a field from a window of
    the pupil instead of all of it: compressed about the pupil's centre by (1 - VCX, 1 - VCY),
    turned by VAN, then shifted by (VDX, VDY), in pupil radii. Without factors the points are
    returned as they are. The launch (``launch_beam``) and the aiming at a stop
    (``Aim._targets``) both use it, so every analysis does.
    """
    factors = beam.vignetting
    if factors.is_default:
        return pupil_x, pupil_y
    compressed_x = (1.0 - factors.compress_x) * pupil_x
    compressed_y = (1.0 - factors.compress_y) * pupil_y
    angle = math.radians(factors.angle_deg)
    cosine, sine = math.cos(angle), math.sin(angle)
    turned_x = cosine * compressed_x - sine * compressed_y
    turned_y = sine * compressed_x + cosine * compressed_y
    return factors.decenter_x + turned_x, factors.decenter_y + turned_y


def _section_offsets(
    beam: BeamField, pupil_x: np.ndarray, pupil_y: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Where each ray crosses the source plane, from the beam's centre there (x, y, mm).

    A beam round in the source plane: pupil point times radius. A beam round across itself
    (``round_across_beam``) cuts the plane in an ellipse, 1 / cos(angle to the axis) longer
    along the projection of its direction on the plane (a tilt in y alone: along y) and as
    wide across it as the beam is, so the circle of pupil points is stretched along that
    direction.
    """
    radius_mm = beam.diameter_mm / 2.0
    offset_x, offset_y = pupil_x * radius_mm, pupil_y * radius_mm
    if not beam.round_across_beam:
        return offset_x, offset_y
    slope = float(np.hypot(beam_slope_x(beam), beam_slope_y(beam)))
    if slope == 0.0:
        return offset_x, offset_y
    along_x, along_y = beam_slope_x(beam) / slope, beam_slope_y(beam) / slope
    extra = (np.sqrt(1.0 + slope**2) - 1.0) * (along_x * offset_x + along_y * offset_y)
    return offset_x + extra * along_x, offset_y + extra * along_y


def transmitted(rays) -> np.ndarray:
    """Boolean mask of the traced rays that reach the image plane.

    Optiland marks a ray blocked by an aperture by setting its intensity to zero; it keeps
    tracing it, and its coordinates may become NaN where it misses a surface. A ray counts
    as transmitted if its intensity is positive and its position and direction are finite.
    """
    coordinates = [np.asarray(getattr(rays, name), dtype=float) for name in "xyLMN"]
    finite = np.logical_and.reduce([np.isfinite(values) for values in coordinates])
    return (np.asarray(rays.i, dtype=float) > 0) & finite


def pupil_points(distribution: str, ray_count: int) -> tuple[np.ndarray, np.ndarray]:
    """Normalised pupil coordinates (each from -1 to 1) of a pattern of rays across a beam.

    Parameters
    ----------
    distribution : str
        ``"hexapolar"`` (rings, for spot diagrams), ``"line_y"`` (a fan in the plane of the
        side view) or ``"line_x"`` (a fan across it).
    ray_count : int
        Number of rings for ``"hexapolar"``; number of rays for a line. Lines are ordered
        from -1 to +1, so with an odd count the middle ray is the beam's central ray.

    Returns
    -------
    tuple of numpy.ndarray
        The x and y pupil coordinates.
    """
    if distribution == "line_y":
        return np.zeros(ray_count), np.linspace(-1.0, 1.0, ray_count)
    if distribution == "line_x":
        return np.linspace(-1.0, 1.0, ray_count), np.zeros(ray_count)
    points = create_distribution(distribution)
    points.generate_points(ray_count)
    return np.asarray(points.x, dtype=float), np.asarray(points.y, dtype=float)


def launch_as_described(
    state: OpticalState,
    light: AnyField,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    draw_guide_beams: bool = False,
) -> RealRays:
    """One field's rays as the field describes them, whatever the stop, with the field's scan
    angles (``give_scan_angles``)."""
    if isinstance(light, ObjectPoint):
        rays = launch_from_point(state, light, optic, pupil_x, pupil_y, draw_guide_beams)
    else:
        rays = launch_beam(state, light, optic, pupil_x, pupil_y)
    give_scan_angles(rays, state, [light], np.zeros(np.size(rays.x), dtype=int))
    return rays


def give_scan_angles(
    rays: RealRays, state: OpticalState, lights: list[AnyField], rows: np.ndarray
) -> None:
    """Give launched rays the scan angles of their fields (#375): ``rows`` says which of
    ``lights`` each ray belongs to. A scanning mirror reads them while the rays are traced
    (``scanner_optiland``); fields with none leave the rays without them."""
    angles = scanners.ray_angles_by_mirror(state, lights, rows)
    if angles:
        setattr(rays, SCAN_ANGLES_ATTRIBUTE, angles)


def launch_beam(
    state: OpticalState,
    beam: BeamField,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
) -> RealRays:
    """Optiland rays for one beam, starting at the start of the axis.

    Parameters
    ----------
    state : OpticalState
        The bench; it gives the position of the beam's reference plane.
    beam : BeamField
        The beam to launch.
    optic : optiland.optic.Optic
        The system built from ``state`` (``optic_builder.build_optic``). Optiland's local z
        has its own origin, so the first surface's local z is used to place the rays.
    pupil_x, pupil_y : numpy.ndarray
        Normalised pupil coordinates of the rays (see ``pupil_points``).

    Returns
    -------
    optiland.rays.RealRays
        Rays ready for ``optic.surfaces.trace``.
    """
    vergence_per_mm = beam.vergence_dioptres / 1000.0
    pupil_x, pupil_y = vignetted_pupil(beam, pupil_x, pupil_y)
    # A laser wider than the first scanner's face is cut by it: launch across what is left.
    pupil_x, pupil_y = scanners.windowed_pupil(state, beam, pupil_x, pupil_y)

    # Where each ray crosses the reference plane, and its slopes there.
    missed_mirror = None  # rays of an underfilled laser that miss the mirror's face
    if state.scan_mirror.enabled:  # the mirror sets the beam, not its description
        reflected = scan_mirror.mirror_rays(
            state, pupil_x, pupil_y, beam.angle_deg, vergence_per_mm, beam.angle_x_deg
        )
        # The mirror's own beams have no offset; a tolerance analysis gives one to move the
        # scanner across the axis (``perturbation.moved_light``, #254).
        x_at_reference = reflected.x + beam.offset_x_mm
        y_at_reference = reflected.y + beam.offset_mm
        slope_x, slope_y = reflected.slope_x, reflected.slope_y
        missed_mirror = ~reflected.hits_face
    else:
        # A beam round across itself is longer where it crosses the plane (a circle at right
        # angles to the beam, cut by the plane: ``_section_offsets``). The vergence aims every
        # ray at the same point 1/V beyond the plane, so it works from the ray's height there.
        from_centre_x, from_centre_y = _section_offsets(beam, pupil_x, pupil_y)
        x_at_reference = beam.offset_x_mm + from_centre_x
        y_at_reference = beam.offset_mm + from_centre_y
        slope_x = beam_slope_x(beam) - vergence_per_mm * from_centre_x
        slope_y = beam_slope_y(beam) - vergence_per_mm * from_centre_y

    wavelengths_um = np.full(pupil_x.size, beam.wavelength_um)
    rays = rays_through_reference(
        state, optic, x_at_reference, y_at_reference, slope_x, slope_y, wavelengths_um
    )
    if missed_mirror is not None and missed_mirror.any():
        rays.i = np.where(missed_mirror, 0.0, rays.i)  # blocked, as Optiland marks them
    return rays


def rays_through_reference(
    state: OpticalState,
    optic: Optic,
    x_at_reference: np.ndarray,
    y_at_reference: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    wavelengths_um: np.ndarray,
) -> RealRays:
    """Rays that cross the reference plane at the given points with the given slopes, starting
    at the start of the axis."""
    # Step back along each ray to the start of the axis.
    distance_back_mm = state.beam_reference_z() - AXIS_START_Z
    start_x = x_at_reference - slope_x * distance_back_mm
    start_y = y_at_reference - slope_y * distance_back_mm
    start_z = np.full(x_at_reference.shape, local_z(state, optic, AXIS_START_Z))

    # Direction cosines: the slope vector (dx/dz, dy/dz, 1), normalised.
    length = np.sqrt(slope_x**2 + slope_y**2 + 1.0)
    return RealRays(
        x=start_x,
        y=start_y,
        z=start_z,
        L=slope_x / length,
        M=slope_y / length,
        N=1.0 / length,
        intensity=np.ones(x_at_reference.size),
        wavelength=wavelengths_um,
    )


def launch_from_point(
    state: OpticalState,
    point: ObjectPoint,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    draw_guide_beams: bool = False,
) -> RealRays:
    """Optiland rays for one object point, starting at the point on the source plane.

    The rays are launched as Zemax launches them with ray aiming off: the entrance pupil is
    the plane of the first lens's front vertex, and the ray at normalised pupil point (px, py)
    runs from the object point to (px R, py R) on that plane, centred on the axis, with
    R = d tan(asin(NA / n)), d the distance from the object plane to the pupil plane and NA / n
    the sine of the half-angle of the cone on axis. The pupil is filled evenly in height, so the
    on-axis marginal ray has sine of its angle NA / n (as an object-space NA is defined) but
    tan(angle), not sin(angle), is even in px. The chief ray (0, 0) goes to the pupil's centre
    (straight along the axis if the point is on the pupil plane or behind it). An off-axis
    point sees the pupil disc obliquely, so its cone is not round.

    A light guide's points (#330) send their cones about the normal to the guide's face, the
    axis, as a fibre does, not towards the first lens: the disc on the pupil plane is centred
    in front of the point, so the chief ray runs parallel to the axis (object space telecentric).

    A point on or behind the pupil plane (a virtual object) has no pupil plane to launch to,
    and is given a circular cone about its chief ray, even in the sine of the angle:
    direction cosines (NA / n px, NA / n py) about the chief ray.

    Parameters
    ----------
    state : OpticalState
        The bench; it gives the position of the source (object) plane and the first lens.
    point : ObjectPoint
        The object point to launch from.
    optic : optiland.optic.Optic
        The system built from ``state`` (``optic_builder.build_optic``).
    pupil_x, pupil_y : numpy.ndarray
        Normalised pupil coordinates of the rays (see ``pupil_points``).
    draw_guide_beams : bool
        For drawing only: a light guide set to ``GuideRays.DIRECTIONS`` launches its beams
        (``_launch_guide_beam``) instead of the points' cones. Off, so that no analysis gets them.

    Returns
    -------
    optiland.rays.RealRays
        Rays ready for ``optic.surfaces.trace``.
    """
    # The NA is n sin(theta) in the medium the point is in (``media``).
    index = medium_index(state.medium_at_source(), point.wavelength_nm)
    sine = point.numerical_aperture / index
    if draw_guide_beams and draws_guide_beams(state):
        return _launch_guide_beam(state, point, optic, pupil_x, pupil_y, sine)
    distance_to_lens_mm = state.first_lens_z() - state.source_z
    if distance_to_lens_mm > 0.0:
        # Zemax's pupil: from the point to (px R, py R) on the entrance pupil plane.
        pupil_radius_mm = distance_to_lens_mm * sine / np.sqrt(1.0 - sine**2)
        # The disc's centre: the axis, or straight in front of a light guide's point
        if state.light_guide is None:
            centre_x, centre_y = 0.0, 0.0
        else:
            centre_x, centre_y = point.height_x_mm, point.height_y_mm
        slope_x = (pupil_x * pupil_radius_mm + centre_x - point.height_x_mm) / distance_to_lens_mm
        slope_y = (pupil_y * pupil_radius_mm + centre_y - point.height_y_mm) / distance_to_lens_mm
        length = np.sqrt(slope_x**2 + slope_y**2 + 1.0)
        direction_x, direction_y, direction_z = slope_x / length, slope_y / length, 1.0 / length
    else:
        direction_x, direction_y = sine * pupil_x, sine * pupil_y
        direction_z = np.sqrt(1.0 - direction_x**2 - direction_y**2)

    ray_count = pupil_x.size
    return RealRays(
        x=np.full(ray_count, point.height_x_mm),
        y=np.full(ray_count, point.height_y_mm),
        z=np.full(ray_count, local_z(state, optic, state.source_z)),
        L=direction_x,
        M=direction_y,
        N=direction_z,
        intensity=np.ones(ray_count),
        wavelength=np.full(ray_count, point.wavelength_um),
    )


def draws_guide_beams(state: OpticalState) -> bool:
    """Whether the state's light guide is to be drawn as beams (``GuideRays.DIRECTIONS``)."""
    return state.light_guide is not None and state.light_guide.rays == GuideRays.DIRECTIONS


def _launch_guide_beam(
    state: OpticalState,
    point: ObjectPoint,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    sine: float,
) -> RealRays:
    """One of a light guide's three beams (``GuideRays.DIRECTIONS``), for the object point
    that stands for it: the point on the axis gives the beam straight ahead, the point above it
    the beam at the cone's edge leaning up, the one below it the beam leaning down.

    The rays start across the whole core: the pupil point (px, py) is at (px R, py R) on the
    source plane, R the core's radius, so that the beam fills the core, and run parallel, at
    the angle of the cone's edge (sine ``sine``) in y. Rays of one beam from different points
    of the core therefore meet where the lenses focus that direction.
    """
    assert state.light_guide is not None
    radius_mm = state.light_guide.diameter_mm / 2.0
    lean = float(np.sign(point.height_y_mm))
    ray_count = pupil_x.size
    return RealRays(
        x=pupil_x * radius_mm,
        y=pupil_y * radius_mm,
        z=np.full(ray_count, local_z(state, optic, state.source_z)),
        L=np.zeros(ray_count),
        M=np.full(ray_count, lean * sine),
        N=np.full(ray_count, np.sqrt(1.0 - sine**2)),
        intensity=np.ones(ray_count),
        wavelength=np.full(ray_count, point.wavelength_um),
    )


def local_z(state: OpticalState, optic: Optic, bench_z: float) -> float:
    """Optiland's local z of a plane at ``bench_z`` on the bench.

    Optiland's z has its own origin, anchored on its first surface, which is at
    ``state.first_surface_z()`` on the bench.
    """
    first_surface_local_z = first_vertex_local_z(state, optic)
    return first_surface_local_z - (state.first_surface_z() - bench_z)


def beam_at_first_lens(state: OpticalState, beam: BeamField) -> BeamField:
    """The same beam, described where it reaches the first lens instead of the source plane.

    Over the distance d from the source plane to the lens, a ray at pupil height p r rises
    by its slope, tan(a) - V p r, times d. So at the lens the centre is d tan(a) higher, the
    beam is |1 - V d| times as wide, and its vergence is V / (1 - V d): a beam converging on
    a point 1/V beyond the source is converging on one 1/V - d beyond the lens. A beam
    focused exactly on the lens has no width there.

    Returns
    -------
    BeamField
        A copy of ``beam`` with its diameter, vergence and offset at the first lens (the
        beam itself if the source plane is at the first lens).
    """
    distance_mm = state.first_lens_z() - state.source_z
    if distance_mm == 0.0:
        return beam
    vergence_per_mm = beam.vergence_dioptres / 1000.0
    width_factor = 1.0 - vergence_per_mm * distance_mm
    if width_factor == 0.0:
        return replace(beam, diameter_mm=0.0)
    return replace(
        beam,
        diameter_mm=beam.diameter_mm * abs(width_factor),
        vergence_dioptres=beam.vergence_dioptres / width_factor,
        offset_mm=beam.offset_mm + distance_mm * beam_slope_y(beam),
        offset_x_mm=beam.offset_x_mm + distance_mm * beam_slope_x(beam),
    )
