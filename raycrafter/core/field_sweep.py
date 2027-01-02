"""What happens across the field of view: the footprint at the image plane and on the back
aperture, and spot size against field angle.

All swing the selected field through a range of angles (``fields.swung_to_angle``), so a
beam keeps its width, offset and vergence and pivots where it crosses the source plane (put
the source plane at a scanner), or at the aperture stop while the fields fill it. An object
point is moved up and down instead. The footprint and RMS are traced to the current image
plane with the spot diagram's pattern of rays, so the numbers agree with the spot diagram.

On the back aperture (``raycrafter.core.back_aperture``) the beam's centre and the share of
light inside are measured with rays spread evenly over the area of the pupil, as for the
detector; its outline is that of a ring of rays round the rim of the pupil.

A field has one angle, in y, so the spots and RMS are swept along y. The footprint also
makes a two-dimensional scan, of the chief ray over a square grid of x and y angles (each
the angle of the ray's slope in that direction, as Zemax's field angles are).

With scanning mirrors part way along the path (#375) the sweeps turn the fast scanner
(``scanners.with_swept_angle``), and the two-dimensional scan is of the fast and the slow
scanner's angles (rows the fast, columns the slow); with one scanner there is none. As elsewhere,
a field that cannot fill the stop is launched as described; the results say where that
happened.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field, replace

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import detector, scanners
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.analysis import transmitted
from raycrafter.core.back_aperture import (
    back_aperture_index,
    back_aperture_problem,
    clear_radius_mm,
    clear_rectangle_half_sides_mm,
    inside_opening,
)
from raycrafter.core.beam_profile import (
    airy_note,
    ray_weights,
    share,
    weighted_mean,
)
from raycrafter.core.field_names import scan_line
from raycrafter.core.fields import chief_ray_angle_deg, source_to_lens_mm, swung_to_angle
from raycrafter.core.focal_bow import FocalSheet, focal_sheet
from raycrafter.core.image_surface import (
    image_shape,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.own_focus import OTHER_SIDE, asks_for_sheet, ignores_field_curvature
from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields_reporting,
    reference_copy,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import (
    SpotResult,
    drawn_rays_launched,
    refit_sparse_spots,
    rms_through_focus,
    single_airy_radius,
    spot_from_rays,
)
from raycrafter.core.state import AnyElement, AnyField, BeamField, OpticalState, PlacedLens
from raycrafter.core.stop import stop_z_mm

# The largest angle swept when none is asked for and every field is on the axis (degrees).
DEFAULT_MAX_ANGLE_DEG = 10.0
FOOTPRINT_POINTS = 11  # angles from -max to +max; odd, so that one is on the axis
FOOTPRINT_GRID_POINTS = 11  # x and y angles of the two-dimensional scan; odd likewise
# Planes tried for the one at which the largest of several spots is smallest
COMMON_FOCUS_PLACES = 401
RMS_VS_FIELD_POINTS = 21  # angles from 0 to max
MAX_SWEEP_POINTS = 201
PARALLEL_SPOT_REASON = "No spot to judge: the light leaves parallel, so see its wavefront error"
BACK_APERTURE_RAYS = 500  # spread over the pupil's area, for each field on the back aperture
# Round the pupil's rim, for the footprint's outline; a multiple of 4, to reach its extremes.
BACK_APERTURE_RIM_RAYS = 120

# ----------------------------------------------------------------------------- results


@dataclass
class FootprintResult:
    """Where the light lands on the image plane: the design's fields, and a scan of angles.

    All positions are in mm from the axis, as they really are (a spot diagram centres each
    field on itself). A chief ray is the central ray of a field: of its beam or cone, or the
    ray through the centre of the stop while the fields fill it. Its point is NaN if the ray
    is blocked.

    With nothing to scan, the scan is empty and ``unavailable_reason`` says why; the
    design's own fields are still given.
    """

    field_spots: list[SpotResult]  # one per field of the design, in order
    field_chief_ray_points: np.ndarray  # (fields, 2): x, y
    field_index: int  # the field that was scanned
    angles_deg: np.ndarray  # of the scan, from -max to +max
    scan_spots: list[SpotResult]  # one per angle
    scan_chief_ray_points: np.ndarray  # (angles, 2): x, y
    # The angles of the two-dimensional scan, used for x and for y.
    grid_angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    # (n, n, 2): the chief ray's (x, y) for y angle [row] and x angle [column] (with scanners,
    # the fast one's and the slow one's); NaN if blocked.
    grid_chief_ray_points: np.ndarray = field(default_factory=lambda: np.empty((0, 0, 2)))
    # Angles whose light could not fill the stop, and so was launched as described.
    unaimable_angles_deg: list[float] = field(default_factory=list)
    unaimable_grid_points: int = 0  # likewise, of the two-dimensional scan
    unavailable_reason: str = ""
    # The unit (x, y) direction in which the scan moves the light: y, or the fast scanner's.
    scan_direction: tuple[float, float] = (0.0, 1.0)

    @property
    def max_angle_deg(self) -> float:
        """The largest angle of the scan (degrees); NaN if there is no scan."""
        return float(self.angles_deg[-1]) if self.angles_deg.size else float("nan")

    @property
    def field_of_view_y_mm(self) -> float:
        """The length (mm) of the line the chief ray draws over the scan along y; of two
        scanners turned by an odd angle, over that of the one that moves the light more along y.

        With one scanner, how far its line reaches along y. NaN if it does not scan that way, or
        the chief ray is blocked at either end: the field of view then ends somewhere inside the
        angles asked for.
        """
        return self._size_mm(1)

    @property
    def field_of_view_x_mm(self) -> float:
        """As ``field_of_view_y_mm``, along x."""
        return self._size_mm(0)

    def _size_mm(self, axis: int) -> float:
        """The field of view along x (``axis`` 0) or y (1)."""
        shares = [abs(share) for share in self.scan_direction]
        is_odd = min(shares) > NOT_THAT_WAY
        if self.grid_angles_deg.size == 0:
            if shares[axis] <= NOT_THAT_WAY:
                return float("nan")
            return _extent_mm(self.scan_chief_ray_points[:, axis])
        if axis == int(shares[1] >= shares[0]):  # the scan itself, else the row across it
            line = self.scan_chief_ray_points
        else:
            line = self.grid_chief_ray_points[self.grid_angles_deg.size // 2]
        if is_odd:  # neither x nor y runs along the line
            return float(np.hypot(_extent_mm(line[:, 0]), _extent_mm(line[:, 1])))
        return _extent_mm(line[:, axis])

    @property
    def corner_chief_ray_mm(self) -> tuple[float, float]:
        """Where the chief ray lands at the largest x and y angles together; NaN if blocked."""
        if self.grid_angles_deg.size == 0:
            return float("nan"), float("nan")
        x, y = self.grid_chief_ray_points[-1, -1]
        return float(x), float(y)

    @property
    def max_radius_mm(self) -> float:
        """The farthest from the axis (mm) that any ray of the scan lands; NaN if none does."""
        radii = [np.hypot(spot.position_x, spot.position_y) for spot in self.scan_spots]
        reaching = np.concatenate([np.empty(0), *radii])
        return float(reaching.max()) if reaching.size else float("nan")


@dataclass
class RmsVsFieldResult:
    """RMS spot radius against field angle at the image plane, for each wavelength.

    The arrays ``rms_radius``, ``vignetted`` and ``through`` have one row per wavelength and one
    column per angle. With nothing to sweep, all are empty and ``unavailable_reason`` says why.
    """

    field_index: int  # the field that was swept
    angles_deg: np.ndarray  # from 0 to the largest
    wavelengths_nm: list[float]  # those of the design's fields, shortest first
    rms_radius: np.ndarray  # mm, about each spot's centroid; NaN where no light gets through
    vignetted: np.ndarray  # True where a lens rim or aperture cuts off some of the rays
    # mm per wavelength, from the cone of the on-axis light; NaN where that leaves parallel.
    airy_radius: np.ndarray
    unaimable_angles_deg: list[float] = field(default_factory=list)  # as in FootprintResult
    unavailable_reason: str = ""
    airy_note: str = ""  # see ``beam_profile.airy_note``
    angle_label: str = scanners.FIELD_ANGLE_LABEL  # the angle axis (``sweep_angle_label``)
    scan_line: str = ""  # which line of a scan it follows (``field_names.scan_line``)
    # The share of the launched rays that arrive: below 1 where ``vignetted``
    through: np.ndarray = field(default_factory=lambda: np.empty((0, 0)))
    # Where field curvature and tilt are not counted: the sheet the foci lie on (#646); else None
    sheet: FocalSheet | None = None


@dataclass
class PlaneFootprint:
    """One field's light on a plane across the axis; positions in mm from the axis.

    Every ray that reaches the plane counts, including those the element there then cuts off.
    """

    x: np.ndarray  # of the rays spread over the pupil's area that reach the plane
    y: np.ndarray
    rim_x: np.ndarray  # round the pupil's rim, in order and closed; NaN for a ray lost earlier
    rim_y: np.ndarray
    chief_ray_point: tuple[float, float]  # NaN if the chief ray is lost earlier
    # Of the light launched, the share inside the element's clear aperture (for an open
    # aperture, which has none, the share that reaches the plane).
    fraction_inside: float
    weight: np.ndarray  # the brightness of each of the rays at x, y (``beam_profile``)
    # Where the light starts (the source plane), as launched: its weighted standard deviations
    # across (x, y, mm) and in direction (the direction cosines L, M), and its chief ray
    # (x, y, L, M). None where it was not recorded. The alignment card works out the
    # diffraction the rays leave out from them (``alignment_card``).
    source_spread: tuple[float, float, float, float] | None = None
    source_chief: tuple[float, float, float, float] | None = None

    @property
    def centre(self) -> tuple[float, float]:
        """The centroid of the light that reaches the plane; NaN if none does."""
        return weighted_mean(self.x, self.weight), weighted_mean(self.y, self.weight)


@dataclass
class BackApertureResult:
    """The beams on the back aperture: the design's fields, and a scan of the selected field.

    With no plane to look at, or nothing to scan, the lists are empty as far as they have to
    be and ``unavailable_reason`` says why.
    """

    element_index: int | None
    element_name: str
    z_mm: float  # of the element's front vertex
    radius_mm: float | None  # its clear radius; None for an open aperture
    field_footprints: list[PlaneFootprint]  # one per field of the design
    field_index: int  # the field that was scanned
    angles_deg: np.ndarray  # of the scan, from -max to +max
    scan_footprints: list[PlaneFootprint]
    unaimable_angles_deg: list[float] = field(default_factory=list)
    unavailable_reason: str = ""
    # A rectangular lens's opening (#365), half its sides along x and y: the clear opening in
    # place of ``radius_mm`` (``back_aperture.clear_rectangle_half_sides_mm``).
    rectangle_half_sides_mm: tuple[float, float] | None = None
    # The share of the whole laser that comes off the scanners at each of these angles
    # (``_scanner_power_shares``): empty without scanners. It needs no back aperture.
    mirror_angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))
    mirror_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The share of the laser's power that the launched rays carry, at the same angles: what the
    # first face passes (the rays are launched across it; later scanners clip them in the trace,
    # so ``share_inside`` counts those already).
    launched_share: np.ndarray = field(default_factory=lambda: np.empty(0))
    # The name of ``mirror_share``'s curve: off the mirror, or off two or more scanners.
    mirror_name: str = "off the mirror"
    # Which line of a scan the sweep follows (``field_names.scan_line``)
    scan_line: str = ""

    @property
    def share_of_launched(self) -> np.ndarray:
        """What each ray's share of the laser's power is scaled by (``launched_share``)."""
        return self.launched_share

    @property
    def share_inside(self) -> np.ndarray:
        """At each angle of the scan, the share of the beam's light inside the element."""
        return np.array([footprint.fraction_inside for footprint in self.scan_footprints])

    @property
    def scan_centres(self) -> np.ndarray:
        """(angles, 2): the centre of the beam (x, y, mm) at each angle of the scan."""
        return np.array([footprint.centre for footprint in self.scan_footprints]).reshape(-1, 2)

    @property
    def walk_mm(self) -> np.ndarray:
        """How far (mm) the beam's centre is at each angle from where it is on the axis.

        All zero when the scanner is imaged onto the plane. NaN where no light arrives, and
        everywhere if none arrives on the axis.
        """
        centres = self.scan_centres
        if centres.size == 0:
            return np.empty(0)
        shift = centres - centres[self.angles_deg.size // 2]  # the middle angle is 0
        return np.hypot(shift[:, 0], shift[:, 1])

    @property
    def max_walk_mm(self) -> float:
        """The largest of ``walk_mm``; NaN if it is NaN at an end of the scan."""
        walk = self.walk_mm
        if walk.size == 0 or not np.isfinite(walk[[0, -1]]).all():
            return float("nan")
        return float(np.nanmax(walk))


# ----------------------------------------------------------------------------- helpers


# A scanner whose direction has no more than this share along x or y does not scan that way.
NOT_THAT_WAY = 1e-6


def _extent_mm(positions: np.ndarray) -> float:
    """How far (mm) a line of chief ray positions reaches; NaN if empty or either end is."""
    if positions.size == 0 or not np.isfinite(positions[[0, -1]]).all():
        return float("nan")
    return float(np.nanmax(positions) - np.nanmin(positions))


def default_max_angle_deg(state: OpticalState) -> float:
    """The largest angle of the design's fields, or DEFAULT_MAX_ANGLE_DEG if all are on axis."""
    largest = max(abs(chief_ray_angle_deg(state, light)) for light in state.fields)
    return largest if largest > 0.0 else DEFAULT_MAX_ANGLE_DEG


def checked_max_angle(state: OpticalState, max_angle_deg: float | None, points: int) -> float:
    """The largest angle to sweep to; ValueError if it or the number of angles is no good."""
    if not 2 <= points <= MAX_SWEEP_POINTS:
        raise ValueError(f"The number of angles must be from 2 to {MAX_SWEEP_POINTS}, not {points}")
    if max_angle_deg is None:
        return default_max_angle_deg(state)
    if not 0.0 < max_angle_deg < 90.0:
        raise ValueError(
            f"The largest angle must be above 0 and below 90 degrees, not {max_angle_deg!r}"
        )
    return float(max_angle_deg)


def _scanner_power_shares(
    state: OpticalState, angles_deg: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """With scanners, the share of the beam's power that comes off them at each angle of the
    selected beam's sweep. Returns what the launched rays carry (``scanners.launched_power_share``:
    what the first face passes, #492, or the beam within its launch, #494), then what comes off
    the scanners: that times the traced share left past the last, where the faces clip the rays
    in the trace (#493, #494). Both empty without scanners, or where they do not set the launch
    (fields filling the stop)."""
    if not angles_deg.size or not scanners.has_scanners(state):
        return np.empty(0), np.empty(0)
    lights = [swung_to_angle(state, state.selected_field, angle) for angle in angles_deg]
    shares = [scanners.launched_power_share(state, light) for light in lights]
    if any(launched is None for launched in shares):
        return np.empty(0), np.empty(0)
    launched = np.array(shares, dtype=float)
    across_first_face = all(scanners.face_window(state, light) is not None for light in lights)
    if across_first_face and len(scanners.scanning_mirrors(state)) == 1:
        return launched, launched  # launched across the only face: nothing more is clipped
    return launched, launched * _share_past_scanners(state, lights)


def _share_past_scanners(state: OpticalState, lights: list[AnyField]) -> np.ndarray:
    """For each light, the share of its launched power still there past the last scanner.

    The rays are launched across the first scanner's face (``scanners.face_window``), whose
    loss ``scanners.face_power_share`` counts; a later scanner (the second of a pair, met off its
    centre by a beam the first has turned, its face seen at its own angle) clips them in the
    trace (``scanner_optiland``), as does anything between them (#493).
    """
    optic = build_optic(state)
    # The rays ``trace_to_surface`` spreads over the pupil's area, so that a back aperture that
    # loses nothing more has exactly this share inside.
    half_x, half_y = detector.pupil_points(BACK_APERTURE_RAYS // 2)
    pupil_x, pupil_y = np.concatenate([half_x, -half_x]), np.concatenate([half_y, -half_y])
    launched, _unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y)
    trace_rays(optic, join_rays(launched))
    last = state.elements.index(scanners.scanning_mirrors(state)[-1])
    surface = state.surface_range(last)[1]
    still_there = np.asarray(optic.surfaces.intensity, dtype=float)[surface] > 0.0
    return np.array(
        [
            share(
                still_there[number * pupil_x.size : (number + 1) * pupil_x.size],
                ray_weights(state, light, pupil_x, pupil_y),
            )
            for number, light in enumerate(lights)
        ]
    )


def why_no_sweep(state: OpticalState) -> str:
    """Why the selected field cannot be swung through angles ("" if it can)."""
    if state.has_finite_object and source_to_lens_mm(state) <= 0.0:
        return "The object is on the first lens"
    return ""


def _grid_lights(state: OpticalState, light: AnyField, angles_deg: np.ndarray) -> list[AnyField]:
    """The field at every pair of x and y angles: row by row, y angle changing last. A scanned
    field takes the fast scanner's angle for y and the slow one's for x."""
    lights: list[AnyField] = []
    for angle_y in angles_deg:
        swung = swung_to_angle(state, light, angle_y)
        for angle_x in angles_deg:
            if scanners.is_scanned(state, swung):
                lights.append(scanners.with_slow_angle(state, swung, angle_x))
            elif isinstance(swung, BeamField):
                lights.append(replace(swung, angle_x_deg=float(angle_x)))
            else:  # an object point moves in x as it does in y
                height_x_mm = -source_to_lens_mm(state) * float(np.tan(np.radians(angle_x)))
                lights.append(replace(swung, height_x_mm=height_x_mm))
    return lights


def _trace_chief_rays(
    state: OpticalState, optic: Optic, lights: list[AnyField]
) -> tuple[np.ndarray, list[int]]:
    """Trace only each light's chief ray: their (x, y) at the image plane (NaN where
    blocked), and the numbers of the lights that could not fill the stop."""
    centre = np.zeros(1)
    launched, unaimable = launch_fields_reporting(state, lights, optic, centre, centre)
    rays = trace_reference_rays(optic, join_rays(launched))  # obstructions do not count (#374)
    arrived = transmitted(rays)[:, None]
    positions = np.column_stack([np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)])
    return np.where(arrived, positions, np.nan), unaimable


def _trace_spots(
    state: OpticalState, optic: Optic, lights: list[AnyField]
) -> tuple[list[SpotResult], np.ndarray, list[int]]:
    """Trace every light's chief ray and spot together.

    Returns the spots, the chief rays' (x, y) at the image plane (NaN where blocked), and
    the numbers of the lights that could not fill the stop.
    """
    pattern = spot_pupil()
    spot_x, spot_y = pattern.x, pattern.y
    # The chief ray (pupil point 0, 0) goes first, then the spot's rays. The memory keeps each
    # light's aiming map, which the cut spots' refitting starts from (``aim_maps``).
    pupil_x, pupil_y = np.append(0.0, spot_x), np.append(0.0, spot_y)
    memory = AimMemory()
    launched, unaimable = launch_fields_reporting(state, lights, optic, pupil_x, pupil_y, memory)
    joined = join_rays(launched)
    chiefs = np.arange(len(lights)) * pupil_x.size
    # The chief rays are references: an obstruction does not stop them (#374).
    reference = reference_copy(state, joined, chiefs)
    rays = trace_rays(optic, joined)
    getting_through = transmitted(rays)
    chief_x, chief_y = np.asarray(rays.x)[chiefs], np.asarray(rays.y)[chiefs]
    chief_through = getting_through[chiefs]
    if reference is not None:
        trace_reference_rays(optic, reference)
        chief_x, chief_y, chief_through = reference.x, reference.y, transmitted(reference)

    spots, chief_points = [], np.full((len(lights), 2), np.nan)
    for number, light in enumerate(lights):
        chief = number * pupil_x.size
        spot_rays = slice(chief + 1, chief + pupil_x.size)
        index = image_index(state, light.wavelength_nm)
        spots.append(
            spot_from_rays(
                rays,
                light.wavelength_um,
                spot_rays,
                weights=pattern.weights(state, light),
                drawn=pattern.drawn,
                gaussian_radii=pattern.gaussian_radii(state, light),
                image_index=index,
                image_shape=image_shape(state),
                pupil_points=(spot_x, spot_y),
            )
        )
        if chief_through[number]:
            chief_points[number] = float(chief_x[number]), float(chief_y[number])
    return refit_sparse_spots(state, optic, lights, spots, memory=memory), chief_points, unaimable


# ---------------------------------------------------------------------------- analyses


def compute_footprint(
    state: OpticalState, max_angle_deg: float | None = None, points: int = FOOTPRINT_POINTS
) -> FootprintResult:
    """Where the design's fields land on the image plane, and scans of the selected field.

    The scan swings the selected field from -``max_angle_deg`` to +``max_angle_deg`` (see the
    module docstring); its chief ray's path across the image plane measures the field of
    view there. The two-dimensional scan takes the chief ray over FOOTPRINT_GRID_POINTS x
    and y angles of the same range, for the field of view in x and the corners. For a scanner
    and relay in front of an objective, with the image plane at the objective's focal plane,
    this is the field of view of the microscope.

    Parameters
    ----------
    state : OpticalState
        The bench.
    max_angle_deg : float, optional
        The scan's largest angle in front of the first lens. If not given, that of the
        design's most oblique field, or DEFAULT_MAX_ANGLE_DEG if all are on the axis.
    points : int
        Angles in the scan, from 2 to MAX_SWEEP_POINTS.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = why_no_sweep(state)
    angles = np.empty(0) if reason else np.linspace(-max_angle, max_angle, points)
    scanned = [swung_to_angle(state, state.selected_field, angle) for angle in angles]
    field_count = len(state.fields)
    optic = build_optic(state)
    spots, chief_points, unaimable = _trace_spots(state, optic, [*state.fields, *scanned])

    # One scanning mirror scans a line only: no two-dimensional scan (#375).
    one_scanner = len(scanners.scanning_mirrors(state)) == 1
    grid_angles = (
        np.empty(0)
        if reason or one_scanner
        else np.linspace(-max_angle, max_angle, FOOTPRINT_GRID_POINTS)
    )
    grid_points = np.empty((0, 0, 2))
    unaimable_grid: list[int] = []
    if grid_angles.size:
        grid = _grid_lights(state, state.selected_field, grid_angles)
        flat_points, unaimable_grid = _trace_chief_rays(state, optic, grid)
        grid_points = flat_points.reshape(grid_angles.size, grid_angles.size, 2)
    return FootprintResult(
        field_spots=spots[:field_count],
        field_chief_ray_points=chief_points[:field_count],
        field_index=state.selected_field_index,
        angles_deg=angles,
        scan_spots=spots[field_count:],
        scan_chief_ray_points=chief_points[field_count:],
        grid_angles_deg=grid_angles,
        grid_chief_ray_points=grid_points,
        scan_direction=scanners.sweep_direction(state, state.selected_field),
        unaimable_grid_points=len(unaimable_grid),
        unaimable_angles_deg=[
            float(angles[number - field_count]) for number in unaimable if number >= field_count
        ],
        unavailable_reason=reason,
    )


def compute_rms_vs_field(
    state: OpticalState, max_angle_deg: float | None = None, points: int = RMS_VS_FIELD_POINTS
) -> RmsVsFieldResult:
    """RMS spot radius at the image plane for field angles from 0 to the largest.

    The selected field is swung through the angles (see the module docstring) at each
    wavelength that any field of the design has. The image plane stays where it is: focus
    it first to compare designs. The Airy radius of each wavelength is that of the swung
    field on the axis. Light that leaves parallel at every wavelength has no spot: the result is
    empty and says so.

    Parameters
    ----------
    state : OpticalState
        The bench.
    max_angle_deg : float, optional
        The largest angle in front of the first lens; the default is as for
        ``compute_footprint``.
    points : int
        Angles from 0 to the largest, from 2 to MAX_SWEEP_POINTS.

    Raises
    ------
    ValueError
        If the angle or the number of points is out of range.
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    reason = light_guide_reason(state, "rms_vs_field") or why_no_sweep(state)
    angles = np.empty(0) if reason else np.linspace(0.0, max_angle, points)
    wavelengths = [] if reason else sorted({light.wavelength_nm for light in state.fields})
    shape = (len(wavelengths), angles.size)
    result = RmsVsFieldResult(
        field_index=state.selected_field_index,
        angles_deg=angles,
        wavelengths_nm=wavelengths,
        rms_radius=np.full(shape, np.nan),
        vignetted=np.zeros(shape, dtype=bool),
        airy_radius=np.full(len(wavelengths), np.nan),
        unavailable_reason=reason,
        airy_note=airy_note(state),
        angle_label=scanners.sweep_angle_label(state),
        scan_line=scan_line(state, state.selected_field_index),
    )
    if reason:
        return result

    swept = [
        replace(swung_to_angle(state, state.selected_field, angle), wavelength_nm=wavelength)
        for wavelength in wavelengths
        for angle in angles
    ]
    parallel, has_image = _leave_parallel(state, swept[:: angles.size])
    if all(parallel):
        empty = np.empty((0, 0))
        return replace(
            result,
            angles_deg=np.empty(0),
            wavelengths_nm=[],
            rms_radius=empty,
            vignetted=empty.astype(bool),
            airy_radius=np.empty(0),
            unavailable_reason=PARALLEL_SPOT_REASON,
        )
    spots, _chief_points, unaimable = _trace_spots(state, build_optic(state), swept)
    result.rms_radius[:] = np.reshape([spot.rms_radius for spot in spots], shape)
    at_own_foci = ignores_field_curvature(state) and has_image
    if has_image and asks_for_sheet(state):
        shifts_mm = np.full(angles.size, np.nan)
        # One that leaves parallel has no focus to share
        rows_with_focus = [row for row in range(len(wavelengths)) if not parallel[row]]
        for column in range(angles.size):  # its wavelengths share a focus
            rows = rows_with_focus
            those = [spots[row * angles.size + column] for row in rows]
            shifts_mm[column], radii = smallest_common_spot(those)
            if at_own_foci:
                result.rms_radius[rows, column] = radii
        others = [  # a tilted focal plane is as far off on the other side, the other way
            replace(
                swung_to_angle(state, state.selected_field, share * max_angle),
                wavelength_nm=wavelengths[row],
            )
            for share in OTHER_SIDE
            for row in rows_with_focus
        ]
        other_spots, _points, _unaimable = _trace_spots(state, build_optic(state), others)
        count = len(rows_with_focus)
        more_mm = [
            smallest_common_spot(other_spots[start : start + count])[0]
            for start in range(0, len(others), count)
        ]
        shifts_mm = np.concatenate([shifts_mm, more_mm])
        result.sheet = focal_sheet(state, shifts_mm, is_counted=not at_own_foci)
    result.through = np.reshape(
        [
            spot.pattern_rays_through / drawn_rays_launched(state, light)
            for spot, light in zip(spots, swept, strict=True)
        ],
        shape,
    )
    result.vignetted[:] = result.through < 1.0
    for row in range(len(wavelengths)):
        # On the axis; None with no light, or a cylinder's (an ellipse, #477)
        airy = single_airy_radius(state, spots[row * angles.size])
        if airy is not None and not parallel[row]:
            result.airy_radius[row] = airy
    result.unaimable_angles_deg = sorted({float(angles[n % angles.size]) for n in unaimable})
    return result


def smallest_common_spot(spots: Sequence[SpotResult]) -> tuple[float, np.ndarray]:
    """How far to move one image plane (mm) so that the largest RMS radius of several spots is
    smallest, and their radii there (mm); NaN for a spot with no light, and for the move if none
    has any. For a flat image; for a curved one it is as near as its slopes are those of the axis."""
    lit = [spot for spot in spots if spot.has_light and spot.numerical_aperture > 0.0]
    if not lit:
        return float("nan"), np.array([spot.rms_radius for spot in spots])
    # The square of the radius is a parabola of the move: three places give it exactly.
    step = max(spot.depth_of_focus_mm for spot in lit)
    squares = [rms_through_focus(spot, [-step, 0.0, step]) ** 2 for spot in lit]
    best = []
    for before, here, behind in squares:
        bend = before - 2.0 * here + behind
        best.append(0.5 * step * (before - behind) / bend if bend > 0.0 else 0.0)
    shifts = np.linspace(min(best), max(best), COMMON_FOCUS_PLACES if len(lit) > 1 else 1)
    largest = np.max([rms_through_focus(spot, shifts) for spot in lit], axis=0)
    shift = float(shifts[int(np.argmin(largest))])
    return shift, np.array([float(rms_through_focus(spot, [shift])[0]) for spot in spots])


def _leave_parallel(state: OpticalState, lights: list[AnyField]) -> tuple[list[bool], bool]:
    """For each light, whether it leaves the design parallel and makes no image, as the PSF judges
    it: its size on the image plane is then the beam's, and its cone gives no Airy radius. And whether
    any makes an image on the plane: far from any focus there is none to judge each spot at."""
    from raycrafter.core import wavefront  # it imports this module

    waves = wavefront.trace_wavefronts(state, lights, wavefront.SWEEP_PUPIL_SAMPLES)
    return [wavefront.leaves_parallel(wave) for wave in waves], any(
        wave.has_image for wave in waves if not wave.unavailable_reason
    )


def is_objective_to_sample(element: AnyElement | None) -> bool:
    """True for a datasheet objective that sends the light to the sample: its back aperture is in
    front of its surface."""
    return isinstance(element, PlacedLens) and element.is_objective_to_sample


def trace_to_surface(
    state: OpticalState,
    element_index: int | None,
    lights: list[AnyField],
    surface_number: int = 0,
    area_rays: int = BACK_APERTURE_RAYS,
    rim_rays: int = BACK_APERTURE_RIM_RAYS,
) -> tuple[list[PlaneFootprint], list[int]]:
    """Every light's footprint on one surface, from a single trace, and the numbers of the
    lights that could not fill the stop.

    The surface is number ``surface_number`` of the element (counted from its front, 0 the
    front; of an objective that sends the light to the sample its back aperture), or the image surface if
    ``element_index`` is None, whose clear opening is the
    image's (none if unset). ``area_rays`` rays of each light are spread over its pupil's area
    and ``rim_rays`` round its rim (none for 0: ``PlaneFootprint.rim_x`` is then empty).

    Not for a fold mirror, whose face is tilted: the callers refuse what they cannot look at
    (``compute_back_aperture`` by ``back_aperture.back_aperture_problem``, the footprint
    diagram a fold mirror alone, as it shows an off-axis parabola's face too).
    """
    optic = build_optic(state)
    # Half the points and their reflections through the centre, so that an even beam's
    # centroid is exactly its centre.
    half_x, half_y = detector.pupil_points(area_rays // 2)
    area_x, area_y = np.concatenate([half_x, -half_x]), np.concatenate([half_y, -half_y])
    # Closed: the first point again at the end.
    rim_angle = np.linspace(0.0, 2.0 * np.pi, rim_rays + 1) if rim_rays else np.empty(0)
    # Each light's rays: its chief ray, those over the pupil's area, then the rim's.
    pupil_x = np.concatenate([[0.0], area_x, np.cos(rim_angle)])
    pupil_y = np.concatenate([[0.0], area_y, np.sin(rim_angle)])
    rim = slice(1 + area_x.size, None)
    launched, unaimable = launch_fields_reporting(
        state, lights, optic, pupil_x, pupil_y, drawn_in=rim
    )
    trace_rays(optic, join_rays(launched))

    records = {
        name: np.asarray(getattr(optic.surfaces, name), dtype=float)
        for name in ("x", "y", "z", "L", "M", "N", "intensity")
    }
    rectangle_half_sides_mm = None
    if element_index is None:
        element = None
        surface = records["x"].shape[0] - 1  # the image surface is the last
        radius_mm = state.image_semi_aperture_mm
    else:
        element = state.elements[element_index]
        surface = state.surface_range(element_index)[0] + surface_number
        radius_mm = clear_radius_mm(element, surface_number)
        rectangle_half_sides_mm = clear_rectangle_half_sides_mm(element)
    previous = surface - 1  # 0: the object surface, where the rays start
    arrives = records["intensity"][previous] > 0
    at_pupil = is_objective_to_sample(element)
    if element is None or (element.surface_count and not at_pupil):  # where the rays meet it
        x, y = records["x"][surface], records["y"][surface]
    else:  # an open aperture has no surface, and an objective's back aperture is in front of its
        # own: carry the rays straight to it
        first_surface_local_z = first_vertex_local_z(state, optic)
        plane_z = first_surface_local_z + (stop_z_mm(element) - state.first_surface_z())
        distance = plane_z - records["z"][previous]
        x, y = (
            records[name][previous]
            + records[direction][previous] / records["N"][previous] * distance
            for name, direction in (("x", "L"), ("y", "M"))
        )
    arrives = arrives & np.isfinite(x) & np.isfinite(y)
    inside = arrives & inside_opening(x, y, radius_mm, rectangle_half_sides_mm)

    footprints = []
    for number in range(len(lights)):
        chief = number * pupil_x.size
        area = slice(chief + 1, chief + 1 + area_x.size)
        rim = slice(area.stop, chief + pupil_x.size)
        weights = ray_weights(state, lights[number], area_x, area_y)
        start = launched[number]
        footprints.append(
            PlaneFootprint(
                weight=weights[arrives[area]],
                x=x[area][arrives[area]],
                y=y[area][arrives[area]],
                rim_x=np.where(arrives[rim], x[rim], np.nan),
                rim_y=np.where(arrives[rim], y[rim], np.nan),
                chief_ray_point=(float(x[chief]), float(y[chief]))
                if arrives[chief]
                else (float("nan"), float("nan")),
                fraction_inside=share(inside[area], weights),
                source_spread=_source_spread(start, weights),
                source_chief=tuple(  # type: ignore[arg-type]
                    float(np.asarray(getattr(start, name))[0]) for name in ("x", "y", "L", "M")
                ),
            )
        )
    return footprints, unaimable


def _source_spread(launched: RealRays, weights: np.ndarray) -> tuple[float, float, float, float]:
    """The weighted standard deviations of launched rays over the pupil's area (all but the
    first, the chief ray, and the rim's, which ``weights`` leaves out): across, in x and y (mm),
    and in direction, of L and M."""
    count = weights.size
    spreads = []
    for name in ("x", "y", "L", "M"):
        values = np.asarray(getattr(launched, name), dtype=float)[1 : 1 + count]
        finite = np.isfinite(values)
        if not finite.any() or weights[finite].sum() <= 0:
            spreads.append(0.0)
            continue
        mean = np.average(values[finite], weights=weights[finite])
        variance = np.average((values[finite] - mean) ** 2, weights=weights[finite])
        spreads.append(float(np.sqrt(max(variance, 0.0))))
    return spreads[0], spreads[1], spreads[2], spreads[3]


def compute_back_aperture(
    state: OpticalState,
    element_index: int | None = None,
    max_angle_deg: float | None = None,
    points: int = FOOTPRINT_POINTS,
) -> BackApertureResult:
    """The beams on the back aperture, and how far the beam moves as it is scanned.

    The selected field is swung from -``max_angle_deg`` to +``max_angle_deg`` (see the
    module docstring). An odd number of angles includes 0, from which ``walk_mm`` is
    measured, so an even number is refused.

    Parameters
    ----------
    state : OpticalState
        The bench.
    element_index : int, optional
        The lens or aperture to look at; if not given, the one marked as the back aperture
        (with none marked, the result only says so).
    max_angle_deg : float, optional
        As for ``compute_footprint``.
    points : int
        Angles in the scan: odd, from 3 to MAX_SWEEP_POINTS.

    Raises
    ------
    IndexError
        If there is no element ``element_index``.
    ValueError
        If the angle or the number of points is out of range, or the element cannot be the
        back aperture (``back_aperture.back_aperture_problem``).
    """
    max_angle = checked_max_angle(state, max_angle_deg, points)
    if points % 2 == 0:
        raise ValueError(f"The number of angles must be odd, so that one is 0, not {points}")
    if element_index is None:
        element_index = back_aperture_index(state)
    elif not 0 <= element_index < len(state.elements):
        raise IndexError(f"There is no element {element_index}")
    elif problem := back_aperture_problem(state.elements[element_index]):
        raise ValueError(problem)
    # A light guide has no field to scan: its points are not swung (#331).
    reason = light_guide_reason(state, "pupil_walk") or why_no_sweep(state)
    angles = np.empty(0) if reason else np.linspace(-max_angle, max_angle, points)
    launched_share, mirror_share = _scanner_power_shares(state, angles)
    mirror_angles = angles if mirror_share.size else np.empty(0)
    several = len(scanners.scanning_mirrors(state)) > 1 and launched_share.size > 0
    mirror_name = "off the scanners" if several else "off the mirror"
    if element_index is None:
        return BackApertureResult(
            mirror_angles_deg=mirror_angles,
            mirror_share=mirror_share,
            launched_share=launched_share,
            mirror_name=mirror_name,
            scan_line=scan_line(state, state.selected_field_index),
            element_index=None,
            element_name="",
            z_mm=float("nan"),
            radius_mm=None,
            field_footprints=[],
            field_index=state.selected_field_index,
            angles_deg=np.empty(0),
            scan_footprints=[],
            unavailable_reason="No element is marked as the back aperture",
        )

    element = state.elements[element_index]
    scanned = [swung_to_angle(state, state.selected_field, angle) for angle in angles]
    field_count = len(state.fields)
    footprints, unaimable = trace_to_surface(state, element_index, [*state.fields, *scanned])
    return BackApertureResult(
        mirror_angles_deg=mirror_angles,
        mirror_share=mirror_share,
        launched_share=launched_share,
        mirror_name=mirror_name,
        scan_line=scan_line(state, state.selected_field_index),
        element_index=element_index,
        element_name=element.name,
        z_mm=stop_z_mm(element) if is_objective_to_sample(element) else element.z,
        radius_mm=clear_radius_mm(element),
        rectangle_half_sides_mm=clear_rectangle_half_sides_mm(element),
        field_footprints=footprints[:field_count],
        field_index=state.selected_field_index,
        angles_deg=angles,
        scan_footprints=footprints[field_count:],
        unaimable_angles_deg=[
            float(angles[number - field_count]) for number in unaimable if number >= field_count
        ],
        unavailable_reason=reason,
    )
