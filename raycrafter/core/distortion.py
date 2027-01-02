"""Distortion: how far the image of a square grid is from a scaled copy of it.

For a **finite object** (object points) the grid is a square of points on the source plane,
and the ideal image of a point is the magnification times the point. For **beams** (an object
at infinity, e.g. a scanned beam) it is a square grid of x and y field angles, and the ideal
image of a pair of angles is a focal length times their projection:

- ``"f-tan"``: f tan(angle), the rule of an ideal camera lens;
- ``"f-theta"``: f angle, the rule of an ideal scan lens (angles in radians).

The grid's field of view is set by the design's fields: its corners are as far out as the
farthest object point, or the most oblique beam (as in Zemax and Optiland). A beam's angle in
x or y is that of its slope in that direction (``BeamField.angle_x_deg`` and ``angle_deg``), and
the grid has equal steps of angle. The distortion of a point, in percent, is

    100 (r_image - r_ideal) / r_ideal

with r the distance from the axis, so it is positive for pincushion and negative for barrel
distortion. For beams, distances are from where the beam on the axis lands.

The scale of the ideal grid (the magnification, or the focal length) is that of a point very
close to the axis, measured on the image plane itself (as Zemax and Optiland do). At the
paraxial focus this is the paraxial value. Elsewhere it is not, and using the paraxial one
would report a defocused image as distorted all over, even next to the axis.

Where a point's image is can be taken from its chief ray or from the centroid of its spot.

With **scanning mirrors** part way along the path (#375) the grid is of scan angles: the
fast scanner's angle along the plane it scans in (``scanners.scan_direction``) and the
slow one's along its own, each from -max to +max of its scan (the scan square; with one scanner
a single line). The ideal image of a pair of angles is f times the sum of their projections,
each along its scanner's direction, so the pincushion of two mirrors a distance apart shows
as distortion. The curve runs along the fast scanner, and the scale is measured on it.

If the **output is afocal** (``availability.has_afocal_output``), there is no image plane
position to measure: the image plane is wherever the rays cross, and the chief rays of all
angles cross there. That is so for a beam collimated in and out of lenses whose powers cancel,
as from a relay or beam expander, and for a finite object imaged at infinity, as by an
infinity-corrected objective (#166). Distortion is then measured on the
**direction** of the rays leaving the system, as Zemax does with "Afocal Image Space" (agreed
to 2e-6 % on the 4f scan system, #124). The coordinate of a ray is the slope of its direction
(L/N, M/N, the tangent of the leaving angle) for both rules, and the scale of the ideal
grid is the angular magnification, with no unit. ``"f-theta"`` compares that slope with
m times the field angle in radians, which is what Zemax does (tan(leaving angle) /
(m angle) - 1, #211); it is not the leaving angle itself, so it differs from the angle-based
f-theta by the tangent's third-order term. For a finite object the slope is compared
with the object height, so the ideal is slope = height / f (the tangent rule of an
undistorted objective) and the scale is that slope per mm of height, 1/f (not yet checked
against Zemax).
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core import scanners
from raycrafter.core.analysis import transmitted
from raycrafter.core.availability import has_afocal_output
from raycrafter.core.cylinders import cylinder_reason, has_cylinders
from raycrafter.core.field_names import scan_line
from raycrafter.core.fields import (
    field_height_mm,
    largest_field_angle_deg,
    pivoted,
    source_to_lens_mm,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.spot_pupil import quadrature_pupil
from raycrafter.core.state import AnyField, BeamField, ObjectPoint, OpticalState

DISTORTION_REFERENCES = ("chief_ray", "centroid")  # how an image point is located
ANGLE_MAPPINGS = ("f-tan", "f-theta")  # the ideal rules for beams
GRID_POINTS = 11  # object points (or angles) along each side of the grid
HEIGHT_CURVE_POINTS = 21  # heights or angles of the distortion curve, from the axis outwards
# The reference magnification is measured at this fraction of the field of view. Distortion
# grows as the square of the height, so there it is about 1e-8 of that at the edge.
NEAR_AXIS_FRACTION = 1e-4
SMALLEST_IMAGE_MM = 1e-6  # beams whose images all lie this close together have no scale
SMALLEST_SLOPE = 1e-9  # the same for the slopes of a collimated output


@dataclass
class DistortionResult:
    """The image of a grid of object points or field angles, and the distortion against
    object height or field angle.

    The grid arrays have shape (n, n), with y changing along the first axis and x along the
    second (with scanning mirrors: the fast scanner's angle, then the slow one's; (n, 1) for
    one scanner). Image points are NaN where no light gets through. For a finite object the curve
    is ``heights`` and ``height_distortion_percent``; for beams it is ``angles_deg`` with
    ``f_tan_percent`` and ``f_theta_percent``; the other kind's arrays are empty. With
    nothing to image all are empty, and ``unavailable_reason`` says why.
    """

    reference: str  # "chief_ray" or "centroid": how the image points were located
    # Of the ideal grid, measured next to the axis: image over object position; for beams
    # the focal length (mm), or with a collimated output the angular magnification; for a
    # finite object with a collimated output, output slope per mm of object height (1/f).
    magnification: float
    # The grid: mm on the object (source) plane; for beams, field angles in degrees.
    object_x: np.ndarray
    object_y: np.ndarray
    # mm on the image plane; with a collimated output (``output_angles``) the slope or angle
    # of the rays leaving the system, by ``mapping``.
    image_x: np.ndarray
    image_y: np.ndarray
    heights: np.ndarray  # object heights (mm) of the curve, from 0 to the grid's corners
    height_distortion_percent: np.ndarray  # at each of ``heights``
    unavailable_reason: str = ""
    # The rule of the ideal grid: "linear" for a finite object, else one of ANGLE_MAPPINGS.
    mapping: str = "linear"
    angles_deg: np.ndarray = field(default_factory=lambda: np.empty(0))  # of a beam's curve
    f_tan_percent: np.ndarray = field(default_factory=lambda: np.empty(0))
    f_theta_percent: np.ndarray = field(default_factory=lambda: np.empty(0))
    # True if the output is collimated and the image was measured on the rays' directions.
    output_angles: bool = False
    # The name of a beam curve's angle axis (``scanners.sweep_angle_label``).
    angle_label: str = scanners.FIELD_ANGLE_LABEL
    scan_line: str = ""  # which line of a scan it follows (``field_names.scan_line``)
    # With a cylindrical lens the x section has its own scale (#401), measured next to the axis
    # in x as ``magnification`` is in y, which the ideal grid takes along x (as Zemax's Grid
    # Distortion's predicted x); None: the same as ``magnification``.
    magnification_x: float | None = None

    @property
    def image_axis_labels(self) -> tuple[str, str]:
        """The names (with units) of the x and y axes of the image grid."""
        if not self.output_angles:
            return "image x (mm)", "image y (mm)"
        return "output slope x (tan θ)", "output slope y (tan θ)"

    @property
    def curve_label(self) -> str:
        """The name (with unit) of what the curve is plotted against."""
        return self.angle_label if self.is_angle_field else "object height (mm)"

    @property
    def is_angle_field(self) -> bool:
        """True for the distortion of beams, against field angle."""
        return self.mapping in ANGLE_MAPPINGS

    @property
    def curve_values(self) -> np.ndarray:
        """What the curve is plotted against: field angles (deg) or object heights (mm)."""
        return self.angles_deg if self.is_angle_field else self.heights

    @property
    def curve_percent(self) -> np.ndarray:
        """The distortion (%) along the curve, by the same rule as the grid's."""
        if self.mapping == "f-tan":
            return self.f_tan_percent
        if self.mapping == "f-theta":
            return self.f_theta_percent
        return self.height_distortion_percent

    @property
    def has_grid(self) -> bool:
        """True if there is a grid to show (even if its light is blocked)."""
        return self.object_x.size > 0

    @property
    def ideal_x(self) -> np.ndarray:
        """x (mm) of the undistorted image of each grid point."""
        scale = self.magnification if self.magnification_x is None else self.magnification_x
        return scale * _projected(self.object_x, self.mapping)

    @property
    def ideal_y(self) -> np.ndarray:
        """y (mm) of the undistorted image of each grid point."""
        return self.magnification * _projected(self.object_y, self.mapping)

    @property
    def grid_distortion_percent(self) -> np.ndarray:
        """Distortion (%) of each grid point: the change in its distance from the axis over the
        ideal distance; 0 on the axis, NaN where blocked.

        With a cylindrical lens (``magnification_x`` given) a point also moves across its radius,
        and this is instead Zemax's Grid Distortion: how far it is from the ideal point, over
        the ideal distance, with the sign of the change in distance (#401). The two are the
        same in a design of revolution, where points move along their radius only. (A scan
        grid keeps the radial measure: its rows need not run along the ideal grid's.)
        """
        ideal_radius = np.hypot(self.ideal_x, self.ideal_y)
        radial = _distortion_percent(np.hypot(self.image_x, self.image_y), ideal_radius)
        if self.magnification_x is None:
            return radial
        moved = np.hypot(self.image_x - self.ideal_x, self.image_y - self.ideal_y)
        across = _distortion_percent(ideal_radius + moved, ideal_radius)  # 100 moved / ideal
        return np.where(radial < 0.0, -across, across)

    @property
    def max_distortion_percent(self) -> float:
        """The distortion (%) of largest size, with its sign; NaN if there is none.

        Both the grid and the curve are searched, so a maximum part way out is found too.
        """
        values = np.concatenate([self.grid_distortion_percent.ravel(), self.curve_percent])
        values = values[np.isfinite(values)]
        if values.size == 0:
            return float("nan")
        return float(values[np.argmax(np.abs(values))])

    @property
    def blocked_point_count(self) -> int:
        """How many grid points have no image because their light is blocked."""
        return int(np.count_nonzero(~np.isfinite(self.image_y)))


def compute_distortion(
    state: OpticalState,
    reference: str = "chief_ray",
    grid_points: int = GRID_POINTS,
    mapping: str = "f-tan",
) -> DistortionResult:
    """Image a square grid of object points, or of beam angles, and measure its distortion.

    The selected field gives the wavelength, the NA used for centroids, and for beams the
    width and pivot: they pivot where the selected beam does (``BeamField.pivot_z_mm``, #490),
    else where they cross the source plane, or at a filled stop.
    All the points are traced together, one ray each for chief rays and a spot's worth each
    for centroids.

    Parameters
    ----------
    state : OpticalState
        The bench. At least one field must be off the axis.
    reference : str
        ``"chief_ray"`` (default) or ``"centroid"``, the centroid of the point's spot.
    grid_points : int
        Points along each side of the grid, at least 2.
    mapping : str
        For beams, the rule of the ideal grid: ``"f-tan"`` (default) or ``"f-theta"``. The
        curves against angle are given for both. A finite object takes no notice of it.

    Returns
    -------
    DistortionResult
        With empty arrays and an ``unavailable_reason`` if there is no grid to image.

    Raises
    ------
    ValueError
        If ``reference``, ``grid_points`` or ``mapping`` is not allowed.
    """
    if reference not in DISTORTION_REFERENCES:
        raise ValueError(
            f"Unknown reference {reference!r}; choose one of: {', '.join(DISTORTION_REFERENCES)}"
        )
    if grid_points < 2:
        raise ValueError("A grid needs at least 2 points along each side")
    if mapping not in ANGLE_MAPPINGS:
        raise ValueError(f"Unknown mapping {mapping!r}; choose one of: {', '.join(ANGLE_MAPPINGS)}")
    reason = _why_unavailable(state)
    if reason:
        return _no_result(reference, reason)
    if not state.has_finite_object:
        return _beam_distortion(state, reference, grid_points, mapping)

    field_radius_mm = _field_of_view_radius_mm(state)
    # The square whose corners are on the circle of that radius.
    half_width_mm = field_radius_mm / np.sqrt(2.0)
    side = np.linspace(-half_width_mm, half_width_mm, grid_points)
    object_x, object_y = np.meshgrid(side, side)
    heights = np.linspace(0.0, field_radius_mm, HEIGHT_CURVE_POINTS)
    near_axis_mm = NEAR_AXIS_FRACTION * field_radius_mm

    # One trace for the near-axis point, then the curve's points (up the y axis), then the grid,
    # then a near-axis point in x (the x section's scale, with a cylinder).
    all_x = np.concatenate([[0.0], np.zeros(heights.size), object_x.ravel(), [near_axis_mm]])
    all_y = np.concatenate([[near_axis_mm], heights, object_y.ravel(), [0.0]])
    selected = state.selected_field
    assert isinstance(selected, ObjectPoint)  # a finite object's fields are all points
    points: list[AnyField] = [
        replace(selected, height_x_mm=float(x), height_y_mm=float(y)) for x, y in zip(all_x, all_y)
    ]
    optic = build_optic(state)
    output_angles = has_afocal_output(state, optic)
    quantity = _slopes if output_angles else _positions
    image_x, image_y = _averaged(state, optic, points, reference, quantity)

    # Image over object height: mm per mm, or with a collimated output slope per mm.
    magnification = float(image_y[0] / near_axis_mm)
    curve = slice(1, 1 + heights.size)
    grid = slice(curve.stop, -1)
    return DistortionResult(
        reference=reference,
        magnification=magnification,
        magnification_x=float(image_x[-1] / near_axis_mm) if has_cylinders(state) else None,
        object_x=object_x,
        object_y=object_y,
        image_x=image_x[grid].reshape(object_x.shape),
        image_y=image_y[grid].reshape(object_y.shape),
        heights=heights,
        height_distortion_percent=_distortion_percent(
            np.hypot(image_x[curve], image_y[curve]), np.abs(magnification) * heights
        ),
        output_angles=output_angles,
    )


def _beam_distortion(
    state: OpticalState, reference: str, grid_points: int, mapping: str
) -> DistortionResult:
    """``compute_distortion`` for beams: the grid and the curves against field angle.

    Where the output is collimated the image is the direction the rays leave in; otherwise it
    is where they land on the image plane.
    """
    selected = state.selected_field
    assert isinstance(selected, BeamField)
    # The grid has angles u along its rows (first axis) and v along its columns, which move
    # the image along the directions u_direction and v_direction (unit x, y).
    scan_grid = _ScanGrid(state, selected) if scanners.is_scanned(state, selected) else None
    if scan_grid is None:
        max_angle_deg = _field_of_view_angle_deg(state)
        # Equal steps of angle in x and y, the corners about as far out as the most oblique beam.
        side_u = side_v = np.linspace(-1.0, 1.0, grid_points) * max_angle_deg / np.sqrt(2.0)
        u_direction, v_direction = (0.0, 1.0), (1.0, 0.0)  # u is the angle in y, v in x

        def beam_at(u: float, v: float) -> AnyField:
            # Each angle gets the offset that keeps the selected beam's pivot (#490).
            return pivoted(state, replace(selected, angle_deg=u, angle_x_deg=v))

    else:
        max_angle_deg = scan_grid.max_angles_deg[0]
        side_u = np.linspace(-1.0, 1.0, grid_points) * scan_grid.max_angles_deg[0]
        # With one scanner the grid is a single line of angles along it.
        side_v = (
            np.linspace(-1.0, 1.0, grid_points) * scan_grid.max_angles_deg[1]
            if scan_grid.has_second
            else np.zeros(1)
        )
        u_direction, v_direction = scan_grid.directions
        beam_at = scan_grid.beam_at
    grid_v, grid_u = np.meshgrid(side_v, side_u)
    angle_x = grid_u * u_direction[0] + grid_v * v_direction[0]
    angle_y = grid_u * u_direction[1] + grid_v * v_direction[1]
    angles = np.linspace(0.0, max_angle_deg, HEIGHT_CURVE_POINTS)
    near_axis_deg = NEAR_AXIS_FRACTION * max_angle_deg

    # One trace for the near-axis beam, then the curve's (from 0, along u), then the grid, then
    # a near-axis beam along v (the x section's scale, with a cylinder; scanners need none).
    extra_u, extra_v = (0.0, near_axis_deg) if scan_grid is None else (near_axis_deg, 0.0)
    all_u = np.concatenate([[near_axis_deg], angles, grid_u.ravel(), [extra_u]])
    all_v = np.concatenate([[0.0], np.zeros(angles.size), grid_v.ravel(), [extra_v]])
    beams = [beam_at(float(u), float(v)) for u, v in zip(all_u, all_v)]
    optic = build_optic(state)
    output_angles = has_afocal_output(state, optic)
    if output_angles:
        image_x, image_y = _averaged(state, optic, beams, reference, _slopes)
    else:
        image_x, image_y = _averaged(state, optic, beams, reference, _positions)
    # Measured from where the beam on the axis lands (the curve's first point).
    origin_x, origin_y = image_x[1], image_y[1]
    if not np.isfinite([origin_x, origin_y]).all():
        return _no_result(reference, "The beam on the axis is blocked")
    image_x, image_y = image_x - origin_x, image_y - origin_y
    # Where the pivot of the beams is imaged onto the image plane, every angle lands on one
    # point: there is no scale to compare with, only rounding noise.
    if np.nanmax(np.hypot(image_x, image_y)) < (
        SMALLEST_SLOPE if output_angles else SMALLEST_IMAGE_MM
    ):
        return _no_result(reference, "All angles land on one point: the beams' pivot is imaged")

    curve = slice(1, 1 + angles.size)
    grid = slice(curve.stop, -1)
    scales, curves, coordinates = {}, {}, {}
    scales_v = {}
    for rule in ANGLE_MAPPINGS:
        # For a collimated output the coordinate is the slope (tan of the leaving angle) for
        # both rules, as Zemax's "Real Cosine"; f-theta then compares it with m * angle (#211).
        rule_x, rule_y = image_x, image_y
        coordinates[rule] = (rule_x, rule_y)
        # The near-axis beam's image along u's direction (y, for beams), with its sign.
        along_u = rule_x[0] * u_direction[0] + rule_y[0] * u_direction[1]
        scales[rule] = float(along_u / _projected(near_axis_deg, rule))
        along_v = rule_x[-1] * v_direction[0] + rule_y[-1] * v_direction[1]
        scales_v[rule] = float(along_v / _projected(near_axis_deg, rule))
        curves[rule] = _distortion_percent(
            np.hypot(rule_x[curve], rule_y[curve]),
            np.abs(scales[rule] * _projected(angles, rule)),
        )
    chosen_x, chosen_y = coordinates[mapping]
    empty = np.empty(0)
    return DistortionResult(
        reference=reference,
        magnification=scales[mapping],
        object_x=angle_x,
        object_y=angle_y,
        image_x=chosen_x[grid].reshape(angle_x.shape),
        image_y=chosen_y[grid].reshape(angle_y.shape),
        heights=empty,
        height_distortion_percent=empty,
        mapping=mapping,
        angles_deg=angles,
        f_tan_percent=curves["f-tan"],
        f_theta_percent=curves["f-theta"],
        output_angles=output_angles,
        angle_label=scanners.sweep_angle_label(state),
        scan_line=scan_line(state, state.selected_field_index),
        # Along v is along x but for scanners, which have no cylinder's two scales
        magnification_x=scales_v[mapping] if has_cylinders(state) and scan_grid is None else None,
    )


class _ScanGrid:
    """The distortion grid of scanning mirrors (#375): the fast scanner's angle u and the
    slow one's v (0 with one scanner), each scanner moving the image along its own direction."""

    def __init__(self, state: OpticalState, selected: BeamField) -> None:
        mirrors = scanners.scanning_mirrors(state)
        self.state = state
        self.selected = selected
        slow_number = scanners.slow_number(state)
        self.has_second = slow_number is not None
        fast = mirrors[scanners.fast_number(state)]
        first_direction = scanners.scan_direction(fast)
        if slow_number is not None:
            slow = mirrors[slow_number]
            second_direction = scanners.scan_direction(slow)
            slow_max_deg = slow.scan.max_angle_deg if slow.scan is not None else 0.0
        else:  # no slow scanner: the grid is a line, and v (always 0) goes across it
            second_direction = (-first_direction[1], first_direction[0])
            slow_max_deg = 0.0
        self.directions = (first_direction, second_direction)
        fast_max_deg = fast.scan.max_angle_deg if fast.scan is not None else 0.0
        self.max_angles_deg = (fast_max_deg, slow_max_deg, 0.0)

    def beam_at(self, u: float, v: float) -> AnyField:
        """The selected beam with the fast scanner at u and the slow one at v (degrees)."""
        beam = scanners.with_swept_angle(self.state, self.selected, u)
        return scanners.with_slow_angle(self.state, beam, v) if self.has_second else beam


def _projected(values, mapping: str):
    """What the ideal image position is proportional to: the object coordinate itself, or
    for a field angle (degrees) its tangent ("f-tan") or its radians ("f-theta")."""
    if mapping == "f-tan":
        return np.tan(np.radians(values))
    if mapping == "f-theta":
        return np.radians(values)
    return values


def _field_of_view_radius_mm(state: OpticalState) -> float:
    """How far from the axis (mm) the farthest of the design's object points is."""
    return max(field_height_mm(light) for light in state.fields)


def _field_of_view_angle_deg(state: OpticalState) -> float:
    """The angle to the axis (degrees) of the design's most oblique beam."""
    return largest_field_angle_deg(state)


def _why_unavailable(state: OpticalState) -> str:
    """Why the design has no grid to image, in a few words for a plot title ("" if it has)."""
    reason = light_guide_reason(state, "distortion") or cylinder_reason(state, "distortion")
    if reason:
        return reason
    if not state.focusing_elements:
        return "No lens on the bench"
    if not state.has_finite_object:
        return "" if _field_of_view_angle_deg(state) > 0.0 else "Tilt a beam off the axis"
    if scanners.has_scanners(state):
        return "Not yet for an object behind scanning mirrors"
    if source_to_lens_mm(state) <= 0.0:
        return "The object is on the first lens"
    if _field_of_view_radius_mm(state) == 0.0:
        return "Move an object point off the axis"
    return ""


def _no_result(reference: str, reason: str) -> DistortionResult:
    """A result with nothing in it but the reason why."""
    no_grid = np.empty((0, 0))
    return DistortionResult(
        reference=reference,
        magnification=float("nan"),
        object_x=no_grid,
        object_y=no_grid,
        image_x=no_grid,
        image_y=no_grid,
        heights=np.empty(0),
        height_distortion_percent=np.empty(0),
        unavailable_reason=reason,
    )


def _positions(rays) -> tuple[np.ndarray, np.ndarray]:
    """Where each ray is: x and y (mm)."""
    return np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)


def _slopes(rays) -> tuple[np.ndarray, np.ndarray]:
    """Which way each ray is going: its slopes in x and y (L/N and M/N)."""
    direction_n = np.asarray(rays.N, dtype=float)
    return np.asarray(rays.L, dtype=float) / direction_n, np.asarray(
        rays.M, dtype=float
    ) / direction_n


def _averaged(
    state: OpticalState, optic: Optic, lights: list[AnyField], reference: str, quantity
) -> tuple[np.ndarray, np.ndarray]:
    """Two numbers for each light, NaN if none of it gets through.

    Each light sends out either its chief ray or a spot's pattern of rays, and the numbers
    are ``quantity`` (``_positions`` or ``_slopes``, taken after the trace) of the rays that
    reach the image plane, averaged over the light that gets through (for one ray, just its
    own).
    """
    if reference == "chief_ray":
        pupil_x, pupil_y = np.zeros(1), np.zeros(1)
    else:
        pattern = quadrature_pupil()
        pupil_x, pupil_y = pattern.x, pattern.y
    launched = join_rays(launch_fields(state, lights, optic, pupil_x, pupil_y))
    # A chief ray is a reference: an obstruction in front of it does not count (#374).
    trace = trace_reference_rays if reference == "chief_ray" else trace_rays
    rays = trace(optic, launched)

    # One row for each object point, one column for each of its rays.
    shape = (len(lights), pupil_x.size)
    getting_through = transmitted(rays).reshape(shape)
    weights = np.array(
        [
            np.ones(1) if reference == "chief_ray" else pattern.weights(state, light)
            for light in lights
        ]
    )
    weights = np.where(getting_through, weights, 0.0)
    light_through = weights.sum(axis=1)
    averages = []
    for values in quantity(rays):
        values = np.where(getting_through, values.reshape(shape), 0.0)
        with np.errstate(invalid="ignore"):  # 0 / 0, giving NaN, where no ray gets through
            averages.append((values * weights).sum(axis=1) / light_through)
    return averages[0], averages[1]


def _distortion_percent(image_radius: np.ndarray, ideal_radius: np.ndarray) -> np.ndarray:
    """100 (image - ideal) / ideal, for distances from the axis (mm).

    On the axis this is 0 / 0; its limit there, 0, is given (unless the point is blocked).
    """
    with np.errstate(divide="ignore", invalid="ignore"):
        percent = 100.0 * (image_radius - ideal_radius) / ideal_radius
    on_axis = (ideal_radius == 0.0) & np.isfinite(image_radius)
    return np.where(on_axis, 0.0, percent)
