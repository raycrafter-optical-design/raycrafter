"""Optical analyses of the bench: spots, ray fans, f-number, light at the detector.

Every function takes an ``OpticalState``, builds the Optiland system from it and returns a
small result dataclass holding plain numpy arrays, so that the GUI and the HTML report can
draw the results without touching Optiland. Lengths are in mm unless the name says otherwise.

The spots and side-view rays are computed for every field (beam). The other analyses, and
autofocus, use the selected field (``OpticalState.selected_field``). Through-focus and field
curvature are in ``focus_curves``, the MTF in ``mtf``. Each field's rays are
launched by ``raycrafter.core.ray_launch`` and traced at the field's own wavelength.

Several analyses avoid re-tracing: after the last surface each ray is a straight line in air,
so its position at any other plane is position + slope * offset (see ``spots.rms_through_focus``).

Rays blocked by a lens rim (see ``optic_builder``) are left out of every analysis (see
``transmitted``). If no light reaches the image plane at all, the results say so: the spot
has no rays (``SpotResult.has_light`` is False) and the curves are NaN or empty.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field, replace
from typing import NamedTuple

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays
from optiland.surfaces import Surface

from raycrafter.core import (
    aiming,
    detector,
    grid_trace,
    obstructions,
    pupil_fit,
    ray_fan_vanes,
    scanners,
)
from raycrafter.core.aim_memory import (
    AimMemory,
)
from raycrafter.core.apertures import open_diameter_mm
from raycrafter.core.back_aperture import clear_rectangle_half_sides_mm
from raycrafter.core.beam_profile import (
    ray_weights,
)
from raycrafter.core.clear_aperture import lenses_lit_outside
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.detector_parts import clears_housing
from raycrafter.core.field_launch import (
    draws_guide_beams,
    pupil_points,
    transmitted,
    vignetted_pupil,
)
from raycrafter.core.fold_mirrors import face_sag_mm, rim_points
from raycrafter.core.image_surface import (
    image_shape,
    inside_image_aperture,
)
from raycrafter.core.light_guide import light_guide_reason
from raycrafter.core.media import image_index
from raycrafter.core.optic_apertures import obstructions_seen_through, rectangles_seen_through
from raycrafter.core.optic_builder import build_optic, is_afocal
from raycrafter.core.plate_tilt import as_centred, first_vertex_local_z, has_tilted_mirror
from raycrafter.core.ray_launch import (
    join_rays,
    launch_fields,
    launch_fields_reporting,
    launch_rays,
    reference_copy,
    trace_rays,
    trace_reference_rays,
)
from raycrafter.core.spot_pupil import SPOT_RINGS, spot_pupil
from raycrafter.core.spots import (
    SpotResult,
    pattern_is_cut,
    quickly_refit_spots,
    refit_sparse_spots,
    spot_from_rays,
)
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
    PlacedAperture,
    PlacedCubeSection,
    PlacedMirror,
    VignettingFactors,
    is_fold_mirror,
    is_plain_fold,
)
from raycrafter.core.stop import filled_stop

RAY_FAN_RAYS = 41  # rays across the pupil in each ray fan (odd, so one is the chief ray)
PUPIL_PROBE_RAYS = 401  # rays across the beam used to find how much of it gets through
# With an outline that clips differently in each direction (a fold mirror's or a rectangle), so
# many lines through the beam's middle, of so many rays, are used instead.
OUTLINE_PROBE_SPOKES = 36
OUTLINE_PROBE_RAYS = 201


# ----------------------------------------------------------------------------- results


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
    # True if a lens rim, aperture or fold mirror cuts the beam; the diameter is then that of the
    # round beam with the area that gets through
    beam_is_clipped: bool


@dataclass
class DetectorLight:
    """One field's light at the detector (see ``detector``)."""

    x: np.ndarray  # mm, where each ray that reaches the image plane meets it
    y: np.ndarray
    fraction: float  # of the light launched, that which lands on the active area (0 to 1)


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
    # The lenses (element indices) that some ray meets outside the clear aperture their vendor
    # states: whether there is a warning to work out (``clear_aperture.light_outside``, #145).
    lit_outside_clear: list[int] = field(default_factory=list)
    # Whether the spots of cut beams were left as their pattern over the whole beam shows them,
    # to save time (``trace_fast``'s ``spots_within_s``): they are to be measured afterwards.
    spots_held_back: bool = False
    # Whether the fields were aimed at the stop from what earlier traces left in the ``memory``:
    # which rays are found can then, rarely, differ from the design opened afresh.
    aimed_from_memory: bool = False

    @property
    def spot(self) -> SpotResult:
        """The selected field's spot."""
        return self.spots[self.selected_field_index]


@dataclass
class RayFanResult:
    """Transverse ray aberration at the image plane for the selected field (mm).

    Blocked rays have NaN errors; all are NaN if the chief ray itself is blocked.
    """

    # Where each fan ray is in the entrance pupil, as a fraction of its radius: -1 to +1 unless
    # the field's vignetting factors take its rays from a window of the pupil, which is then the
    # fan's range, as in Zemax's plot. ``pupil`` is the tangential (y) fan's, ``sagittal_pupil``
    # the sagittal (x) fan's.
    pupil: np.ndarray
    tangential_error: np.ndarray  # y offset from the chief ray against pupil y
    sagittal_error: np.ndarray  # x offset from the chief ray against pupil x
    sagittal_pupil: np.ndarray | None = None  # None: the same as ``pupil``
    unavailable_reason: str = ""  # with a reason the arrays are empty
    note: str = ""  # one line for the plot: a fan moved off a spider vane (#394)


# ------------------------------------------------------------------------- helpers


def _trace_spot(state: OpticalState, optic: Optic, beam: AnyField) -> SpotResult:
    """Trace the spot of one field (``spot_pupil``)."""
    pattern = spot_pupil()
    rays = trace_rays(optic, launch_rays(state, beam, optic, pattern.x, pattern.y))
    index = image_index(state, beam.wavelength_nm)
    spot = spot_from_rays(
        rays,
        beam.wavelength_um,
        weights=pattern.weights(state, beam),
        drawn=pattern.drawn,
        gaussian_radii=pattern.gaussian_radii(state, beam),
        image_index=index,
        image_shape=image_shape(state),
        pupil_points=(pattern.x, pattern.y),
    )
    return refit_sparse_spots(state, optic, [beam], [spot])[0]


def _guide_beam_paths(
    state: OpticalState, optic: Optic, fan_x: np.ndarray, fan_y: np.ndarray
) -> list[RayPaths] | None:
    """Each field's drawn fan as the light guide's beams (``GuideRays.DIRECTIONS``, #96), or
    None if the guide is not drawn as beams. One extra trace, which the analyses never see."""
    if not draws_guide_beams(state):
        return None
    launched, _ = launch_fields_reporting(
        state, state.fields, optic, fan_x, fan_y, draw_guide_beams=True
    )
    trace_rays(optic, join_rays(launched))
    return [
        _ray_paths(state, optic, slice(n * fan_x.size, (n + 1) * fan_x.size))
        for n in range(len(state.fields))
    ]


def _rim_sag(surface: Surface) -> float:
    """How far (mm) a lens surface's rim is from its vertex along the axis, at its edge in the
    y-z section: round, or a rectangle turned with its lens by 0 or 90 degrees (#365), whose
    edge in that section is along its own y or its own x."""
    aperture = surface.aperture
    if hasattr(aperture, "r_max"):
        return float(surface.geometry.sag(0.0, aperture.r_max))
    if abs(math.sin(float(surface.geometry.cs.rz))) > 0.5:  # turned a quarter turn
        return float(surface.geometry.sag(aperture.x_max, 0.0))
    return float(surface.geometry.sag(0.0, aperture.y_max))


def _ray_paths(state: OpticalState, optic: Optic, which: slice) -> RayPaths:
    """x, y and absolute z along the rays ``which`` of the most recent trace, for drawing.

    Row 0 of Optiland's per-surface arrays is the (object) surface at infinity, which leaves
    the rays where they were launched, at the start of the axis; row 1 is the first lens
    surface. A ray blocked by a lens rim is drawn up to the plane of that surface's rim,
    where it would hit the lens mount, and no further. One that misses a fold mirror is drawn up
    to the plane of the mirror's face, but not outside the stretch of path the face takes up.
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
    mirror_surfaces = {
        state.surface_range(index)[0]: rim_points(element)[:, 2] - element.z
        for index, element in enumerate(state.elements)
        # An off-axis parabola's rim (recorded unfolded, ``fold_mirrors.rim_points``) too.
        if isinstance(element, PlacedMirror) and (not element.is_curved or element.is_off_axis)
    }
    # A curved mirror's rays are recorded unfolded, on the mirror image of its face: its rim
    # is a sag behind the vertex, not in front of it as Optiland's own geometry has it.
    curved_mirror_rims = {
        state.surface_range(index)[0]: float(face_sag_mm(element, element.half_width_mm))
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedMirror) and element.is_curved and not element.is_off_axis
    }
    for ray_index in range(intensity.shape[1]):
        blocked_at = np.flatnonzero(intensity[:, ray_index] <= 0)
        if blocked_at.size == 0:
            continue
        surface_index = int(blocked_at[0])
        surface = optic.surfaces[surface_index]
        if surface.aperture is not None:  # blocked by a rim (not, say, total internal reflection)
            previous = surface_index - 1
            vertex_z = float(surface.geometry.cs.z)
            if surface_index in mirror_surfaces:
                # On the face's plane, which far from the axis is far from the mirror: so no
                # further than the face reaches. NaN if the ray would meet its back.
                rim = mirror_surfaces[surface_index]
                face_z = z_local[surface_index, ray_index] - vertex_z
                end_z = vertex_z + float(
                    np.clip(face_z if np.isfinite(face_z) else 0.0, rim.min(), rim.max())
                )
            elif surface_index in curved_mirror_rims:
                end_z = vertex_z + curved_mirror_rims[surface_index]
            else:
                end_z = vertex_z + _rim_sag(surface)
            z_local[surface_index, ray_index] = end_z
            distance_z = end_z - z_local[previous, ray_index]
            for position, slope in ((x_local, slope_x), (y_local, slope_y)):
                position[surface_index, ray_index] = (
                    position[previous, ray_index] + slope[previous, ray_index] * distance_z
                )
        for coordinate in (z_local, x_local, y_local):
            coordinate[surface_index + 1 :, ray_index] = np.nan

    _skip_planes_out_of_order(state, z_local, x_local, y_local)

    # Shift z so that the first surface sits at the first lens (or the start of the axis).
    first_vertex_z = first_vertex_local_z(state, optic)
    z_absolute = z_local - first_vertex_z + state.first_surface_z()
    return RayPaths(z=z_absolute, y=y_local, x=x_local)


def _skip_planes_out_of_order(
    state: OpticalState, z: np.ndarray, x: np.ndarray, y: np.ndarray
) -> None:
    """Keep drawn rays running forwards past the opening planes of cage cubes, in place.

    A cube's dichroic at 45 degrees reaches along the axis across some of the flat planes of
    the cube's openings, which Optiland still traces in list order. Where the plate is met
    beyond the next plane, or behind the last one, the ray steps back to it along its line,
    and would be drawn as a second, shifted ray beside itself. Such a plane's point is moved
    onto the plate's point, in the arrays of ``_ray_paths`` (one row per surface).
    """
    cube_rows: list[int] = []
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedCubeSection):
            first, last = state.surface_range(index)
            cube_rows.extend(range(first, last + 1))

    other_rows = [row for row in range(z.shape[0]) if row not in cube_rows]
    for row in cube_rows:
        before = max(other for other in other_rows if other < row)  # at least the object
        after = min(other for other in other_rows if other > row)  # at least the image
        for neighbour, out_of_order in ((before, z[row] < z[before]), (after, z[row] > z[after])):
            # A NaN (the ray is blocked there) compares False: such points stay as they are.
            for coordinate in (z, x, y):
                coordinate[row, out_of_order] = coordinate[neighbour, out_of_order]


def _aperture_open_diameters(
    state: OpticalState, optic: Optic, ignored_rays: np.ndarray | None = None
) -> dict[int, float]:
    """For every aperture, the diameter (mm) it has while open, from the most recent trace.

    It follows the widest ray that reaches the aperture, leaving out the rays at the indices
    ``ignored_rays``: ``trace_fast`` gives it the lit-pupil grid's, which only a settled trace
    has, so that the drawn size is the same while dragging and after (#415). After the surfaces in front of it a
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
        # Optiland's local z of the aperture (see ``field_launch.local_z``).
        first_surface_local_z = first_vertex_local_z(state, optic)
        aperture_z = first_surface_local_z + (element.z - state.first_surface_z())
        distance = aperture_z - z
        radius = np.hypot(
            x + direction_x / direction_z * distance, y + direction_y / direction_z * distance
        )
        counted = (intensity > 0) & np.isfinite(radius)
        if ignored_rays is not None:
            counted[ignored_rays] = False
        reaching = radius[counted]
        widest = float(reaching.max()) if reaching.size else float("nan")
        diameters[element_index] = open_diameter_mm(widest)
    return diameters


def system_summary(state: OpticalState, optic: Optic) -> SystemSummary | None:
    """Effective and back focal length from Optiland's paraxial properties.

    Optiland reports the back focal point relative to the image surface, so the back focal
    length is measured from the last lens vertex using the image plane position. Both are
    at the selected field's wavelength (the primary wavelength of ``build_optic``). For a
    finite object the paraxial magnification is added; ``build_optic`` has put Optiland's
    object at the source plane for it.

    The effective focal length is 1/power, as in air: with the image in a medium of index n'
    Optiland's ``f2`` is the image-side focal length n'/power, so it is divided by n' (#188).
    The back focal length is a distance, wherever the focus is.

    Tilted plates and misaligned lenses count as centred (``plate_tilt.as_centred``), which
    takes a system of its own instead of ``optic``.
    """
    if not state.focusing_elements:
        return None
    centred = as_centred(state)
    if centred is not state:
        optic = build_optic(centred)
    paraxial = optic.paraxial
    # An afocal system (e.g. two lenses a typed gap apart that makes a beam expander) has no
    # focal point: both lengths are then infinite, which is the answer rather than a fault.
    # Rounding often leaves a huge finite value instead (``is_afocal``).
    # An object on the first lens has no paraxial marginal ray, so no magnification (NaN).
    with np.errstate(divide="ignore", invalid="ignore"):
        back_focal_point_z = state.image_z + float(paraxial.F2())
        effective_focal_length = float(paraxial.f2()) / image_index(
            state, state.selected_field.wavelength_nm
        )
        magnification = float(paraxial.magnification()) if state.has_finite_object else None
    back_focal_length = float(back_focal_point_z - state.focusing_elements[-1].back_z)
    if is_afocal(effective_focal_length):
        effective_focal_length = back_focal_length = float("inf")
    return SystemSummary(
        effective_focal_length=effective_focal_length,
        back_focal_length=back_focal_length,
        magnification=magnification,
    )


# ------------------------------------------------------------------------ analyses


def trace_fast(
    state: OpticalState,
    detector_ray_count: int = 0,
    memory: AimMemory | None = None,
    spot_rings: int = SPOT_RINGS,
    ray_count: int | None = None,
    exact_lit_pupil: bool = True,
    fan_along: str = "y",
    spots_within_s: float | None = None,
) -> FastTrace:
    """Trace what the GUI redraws on every change: one system build and one trace.

    Each field gets a spot (``spot_pupil``) and a fan of ``state.rays_per_field`` rays for the
    side view, or of ``ray_count`` if given (an odd number; "Colour by height", #360), across
    the pupil along y, or along x with ``fan_along`` "x" (the side view from above, #449). All of
    them are traced together (see ``ray_launch.join_rays``), then shared out again by field.
    With obstructions, each field also launches the grid of ``grid_trace``, traced with
    them and the rims seen through, which measures its spot (``refit_sparse_spots``, #410).

    ``exact_lit_pupil`` False is for while something is dragged (``MainWindow.is_dragging``):
    the spots of cut beams are then measured the quicker way of before #410 and #412
    (``quickly_refit_spots``), to within about 1 %, and no grid is traced.

    ``spots_within_s`` is for the window (``gui.redraw_budget``): where the rays have taken longer
    than this already (0: always), the spots of cut beams are not searched for their light at
    all. They keep the pattern over the whole beam, and ``FastTrace.spots_held_back`` says so.

    With ``detector_ray_count`` above 0 and a detector on the image plane, each field also
    gets that many rays to count the light on it (``FastTrace.detector_light``).

    ``memory`` speeds up aiming the fields at the stop (see ``aim_memory.AimMemory``); without
    one, or with an empty one, they are aimed afresh.
    ``spot_rings`` is the number of hexapolar rings of the drawn spot; the spot's numbers
    (RMS, centroid) come from other rays and do not depend on it.
    """
    start = time.perf_counter()
    dragging = not exact_lit_pupil
    # With none given, an empty one: a script's numbers are then those of the window with the
    # design opened afresh, which can differ where almost none of the beam gets through.
    memory = AimMemory() if memory is None else memory
    launches_before = memory.launches
    if spots_within_s is not None and spots_within_s <= 0.0:
        exact_lit_pupil = False  # no grid, whose spots would not be measured
    optic = build_optic(state)
    pattern = spot_pupil(spot_rings)
    spot_x, spot_y = pattern.x, pattern.y
    fan_ray_count = state.rays_per_field if ray_count is None else ray_count
    fan_x, fan_y = pupil_points(f"line_{fan_along}", fan_ray_count)
    # What the stop sets and how wide an open aperture is are read from a fan along y. A fan
    # drawn along x brings the ends and middle of one with it, so that no number depends on
    # the section shown (#576).
    ends_x, ends_y = (np.empty(0), np.empty(0)) if fan_along == "y" else pupil_points("line_y", 3)
    if state.detector is None:
        detector_ray_count = 0
    detector_x, detector_y = detector.pupil_points(detector_ray_count)
    # A light guide drawn as beams (#96): they are traced first, for the paths only; everything
    # else comes from the trace below, whose rays are the points' as for any analysis.
    beam_paths = _guide_beam_paths(state, optic, fan_x, fan_y)
    # With obstructions, the grid whose rays measure the spot where they cut it (#410).
    grid_x, grid_y = np.empty(0), np.empty(0)
    if exact_lit_pupil and obstructions.has_obstructions(state):
        grid_x, grid_y = grid_trace.grid_pupil()
    # Each field's rays are its spot's, then its fan's, the ends of one along y (if the fan is
    # not), its detector's (if any), its grid's.
    pupil_x = np.concatenate([spot_x, fan_x, ends_x, detector_x, grid_x])
    pupil_y = np.concatenate([spot_y, fan_y, ends_y, detector_y, grid_y])
    fan_end = spot_x.size + fan_x.size
    y_fan = slice(fan_end, fan_end + ends_x.size) if ends_x.size else slice(spot_x.size, fan_end)
    launched, unaimable = launch_fields_reporting(
        state,
        state.fields,
        optic,
        pupil_x,
        pupil_y,
        memory,
        drawn_in=slice(spot_x.size, fan_end + ends_x.size),
        effort=aiming.WHILE_DRAGGING if dragging else aiming.EXACT,
    )
    joined = join_rays(launched)
    # Each field's chief ray, the middle of its fan, which an obstruction does not stop (#374);
    # and its grid rays, which nothing must stop (``grid_trace``).
    field_starts = np.arange(len(state.fields)) * pupil_x.size
    chief_rays = field_starts + spot_x.size + fan_ray_count // 2
    grid_start = pupil_x.size - grid_x.size
    grid_rays = (field_starts[:, None] + grid_start + np.arange(grid_x.size)[None, :]).ravel()
    # And its drawn spot rays, to see whether only obstructions cut them (both paths alike, #546).
    drawn_rays = (field_starts[:, None] + np.flatnonzero(pattern.drawn)[None, :]).ravel()
    reference = reference_copy(
        state, joined, np.concatenate([chief_rays, grid_rays, drawn_rays]).astype(int)
    )
    rays = trace_rays(optic, joined)
    lit_outside_clear = lenses_lit_outside(state, optic)  # of this trace, not a later one
    keep_pattern = [False] * len(state.fields)
    only_obstructed = [False] * len(state.fields)  # no rim cuts the drawn rays (#546)
    if not exact_lit_pupil:  # read from this trace, before anything traces again
        drawn = field_starts[:, None] + np.flatnonzero(pattern.drawn)[None, :]
        keep_pattern = pupil_fit.cut_only_inside_oap_stop(state, optic, drawn)
    stop_values: list[StopSetValues | None] = []
    if filled_stop(state) is not None:
        stop_values = [
            None if number in unaimable else _stop_set_values(state, beam, launched[number], y_fan)
            for number, beam in enumerate(state.fields)
        ]

    getting_through = transmitted(rays)
    spots, paths, chief_ray_image_points, detector_light = [], [], [], []
    for field_number, beam in enumerate(state.fields):
        first_ray = field_number * pupil_x.size
        spot_rays = slice(first_ray, first_ray + spot_x.size)
        fan_rays = slice(spot_rays.stop, spot_rays.stop + fan_x.size)
        if detector_ray_count:
            first_detector_ray = fan_rays.stop + ends_x.size
            detector_rays = slice(first_detector_ray, first_detector_ray + detector_x.size)
            detector_weights = ray_weights(state, beam, detector_x, detector_y)
            detector_light.append(
                _detector_light(state, rays, getting_through, detector_rays, detector_weights)
            )
        index = image_index(state, beam.wavelength_nm)
        spots.append(
            spot_from_rays(
                rays,
                beam.wavelength_um,
                spot_rays,
                weights=pattern.weights(state, beam),
                drawn=pattern.drawn,
                gaussian_radii=pattern.gaussian_radii(state, beam),
                image_index=index,
                image_shape=image_shape(state),
                pupil_radius=np.hypot(spot_x, spot_y),
                pupil_points=(spot_x, spot_y),
            )
        )
        if beam_paths is None:
            paths.append(_ray_paths(state, optic, fan_rays))
        else:
            paths.append(beam_paths[field_number])
        chief_ray = spot_rays.stop + fan_ray_count // 2  # the middle of the fan
        if getting_through[chief_ray]:
            chief_ray_image_points.append((float(rays.x[chief_ray]), float(rays.y[chief_ray])))
        else:
            chief_ray_image_points.append((float("nan"), float("nan")))
    summary = system_summary(state, optic)
    open_diameters = _aperture_open_diameters(state, optic, grid_rays)
    grids = None
    if reference is not None:  # read after the paths and diameters above, as it traces again
        # Traced with the rims seen through as well, for the grids; the chief rays are still
        # stopped by them, as an ordinary reference trace would (``trace_reference_rays``).
        with grid_trace.apertures_seen_through(optic) as crossings:
            optic.surfaces.trace(reference)
        field_count = len(state.fields)
        reference_through = transmitted(reference)
        reference_through &= ~grid_trace.stopped_by_rims(crossings, reference_through.size)
        chief_ray_image_points = [
            (float(x), float(y)) if through else (float("nan"), float("nan"))
            for x, y, through in zip(
                reference.x[:field_count],
                reference.y[:field_count],
                reference_through[:field_count],
                strict=True,
            )
        ]
        drawn_through = reference_through[field_count + grid_rays.size :].reshape(field_count, -1)
        only_obstructed = [bool(row.all()) for row in drawn_through]
        if exact_lit_pupil:
            grids = grid_trace.grid_traces(reference, crossings, field_count, field_count)
        else:
            keep_pattern = [
                keep or obstructed for keep, obstructed in zip(keep_pattern, only_obstructed)
            ]
    # Last: it traces again, and the paths and diameters above are read from the trace above.
    too_long = spots_within_s is not None and time.perf_counter() - start > spots_within_s
    held_back = too_long and (
        obstructions.has_obstructions(state)
        or any(pattern_is_cut(spot.pattern_rays_through, spot_rings) for spot in spots)
    )
    if held_back:
        keep_pattern, exact_lit_pupil = [True] * len(spots), False
    if exact_lit_pupil:
        spots = refit_sparse_spots(
            state, optic, state.fields, spots, spot_rings, grids, memory, only_obstructed
        )
    else:
        spots = quickly_refit_spots(
            state, optic, state.fields, spots, spot_rings, keep_pattern, memory, only_obstructed
        )
    return FastTrace(
        spots,
        paths,
        summary,
        state.selected_field_index,
        chief_ray_image_points,
        open_diameters,
        detector_light if detector_ray_count else None,
        stop_values,
        lit_outside_clear,
        held_back,
        aimed_from_memory=0 < launches_before < memory.launches,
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
    state: OpticalState, rays, getting_through: np.ndarray, which: slice, weights: np.ndarray
) -> DetectorLight:
    """The light of the rays ``which`` picks out of a trace to the image plane, whose
    brightness is ``weights``."""
    assert state.detector is not None  # such rays are only launched when there is one
    arrived = getting_through[which].copy()
    if state.detector.part_number is not None:  # what its housing stops never lands
        directions = np.array(
            [np.asarray(getattr(rays, name), dtype=float)[which] for name in "LMN"]
        )
        arrived &= clears_housing(
            state,
            np.asarray(rays.x, dtype=float)[which],
            np.asarray(rays.y, dtype=float)[which],
            directions,
        )
    x = np.asarray(rays.x, dtype=float)[which][arrived]
    y = np.asarray(rays.y, dtype=float)[which][arrived]
    direction_z = np.asarray(rays.N, dtype=float)[which][arrived]
    wavelength_nm = 1000.0 * float(np.asarray(rays.w, dtype=float)[which][0])  # one field's
    index = image_index(state, wavelength_nm)
    on_it = detector.accepted(state.detector, x, y, direction_z, index)
    fraction = float(np.sum(weights[arrived][on_it]) / np.sum(weights))
    return DetectorLight(x=x, y=y, fraction=fraction)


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
            ray_weights(state, light, pupil_x, pupil_y),
        )
        for field_number, light in enumerate(state.fields)
    ]


def trace_ray_bundles(state: OpticalState, rings: int) -> list[RayPaths]:
    """Every field's rays in a hexapolar pattern of ``rings`` rings, as paths in 3D.

    For the 3D views (``raycrafter.core.scene``), which show the whole width of each beam,
    not just the fan in the plane of the side view.
    """
    optic = build_optic(state)
    pupil_x, pupil_y = pupil_points("hexapolar", rings)
    launched, _ = launch_fields_reporting(
        state,
        state.fields,
        optic,
        pupil_x,
        pupil_y,
        draw_guide_beams=True,
        drawn_in=slice(None),
    )
    trace_rays(optic, join_rays(launched))
    paths = []
    for number in range(len(state.fields)):
        first = number * pupil_x.size
        paths.append(_ray_paths(state, optic, slice(first, first + pupil_x.size)))
    return paths


def trace_spot(
    state: OpticalState, light: AnyField | None = None, optic: Optic | None = None
) -> SpotResult:
    """Trace the spot of one field (default: the selected one), which need not be a field of
    the bench. ``optic`` is the system of ``build_optic``, if the caller has it (for many
    spots of one system)."""
    return _trace_spot(state, optic or build_optic(state), light or state.selected_field)


def compute_ray_fan(state: OpticalState) -> RayFanResult:
    """Transverse ray aberration of the selected field at the image plane.

    Two fans of rays across the beam are traced: one along y (tangential) and one along x
    (sagittal). For each ray the error is its image-plane position minus that of the chief
    ray, which is the middle ray of the fan, even where an aperture blocks that ray (Zemax
    takes the chief ray's place the same way: at a field where the axis ray of the pupil is
    cut, the fan of the rays that get through is still drawn against it, #228). The fans run
    from -1 to +1 in the normalised pupil coordinate, or over the window the field's
    vignetting factors choose (``RayFanResult.pupil``). Where a scanner's face cuts the beam to its
    own outline, they run to the edge of the face along each line
    (``scanners.fan_across_light``). A fan along a spider vane is moved just off it, and ``note``
    says so (``ray_fan_vanes``, #394).

    A ray that lands outside the image surface's clear opening (``OpticalState.
    image_semi_aperture_mm``) is left out of the fan, as Zemax's ray fan leaves it out (its
    tangential fans of twinkle_collection end at the rays landing at the opening's edge, to
    0.3 um, #228). The spots and the other analyses keep such rays; see
    ``image_surface.inside_image_aperture``. A light guide has no ray fan
    (``light_guide.light_guide_reason``): the arrays are then empty and ``unavailable_reason``
    says why.
    """
    reason = light_guide_reason(state, "ray_fan")
    if reason:
        return RayFanResult(np.empty(0), np.empty(0), np.empty(0), unavailable_reason=reason)
    optic = build_optic(state)
    beam = state.selected_field
    nominal = np.linspace(-1.0, 1.0, RAY_FAN_RAYS)
    launched_y, shown_y = scanners.fan_across_light(state, beam, nominal, "y")
    launched_x, shown_x = scanners.fan_across_light(state, beam, nominal, "x")
    # A fan along a spider vane runs just beside it instead (#394; nothing for no vanes).
    offsets = ray_fan_vanes.fan_offsets(state, optic, beam, nominal)
    fans = {
        distribution: trace_rays(optic, launch_rays(state, beam, optic, *points))
        for distribution, points in zip(
            ("line_y", "line_x"), offsets.pupil_points(launched_y, launched_x)
        )
    }

    def errors_from_chief_ray(fan, coordinate: str) -> np.ndarray:
        """Image-plane position minus the chief ray's, NaN for blocked rays. The chief ray's
        position counts if it is finite, whether or not it is blocked (an aperture only sets
        its intensity to zero; a ray that misses a surface has no position)."""
        all_positions = np.asarray(getattr(fan, coordinate), dtype=float)
        through = transmitted(fan) & inside_image_aperture(state, fan.x, fan.y)
        position = np.where(through, all_positions, np.nan)
        return position - all_positions[RAY_FAN_RAYS // 2]

    pupil, sagittal_pupil = shown_y, shown_x
    if isinstance(beam, BeamField):  # the places in the pupil the vignetting factors take them to
        pupil = vignetted_pupil(beam, np.zeros_like(nominal), shown_y)[1]
        sagittal_pupil = vignetted_pupil(beam, shown_x, np.zeros_like(nominal))[0]
    return RayFanResult(
        pupil=pupil,
        tangential_error=errors_from_chief_ray(fans["line_y"], "y"),
        sagittal_error=errors_from_chief_ray(fans["line_x"], "x"),
        sagittal_pupil=sagittal_pupil,
        note=offsets.note,
    )


def compute_f_number(state: OpticalState) -> FNumberResult | None:
    """The f-number from the transmitted beam diameter; None without lenses or beams, or for
    an afocal system.

    The beam is the selected field, put on axis (see ``transmitted_beam_diameter``). This
    needs an extra trace, so it is not part of ``trace_fast``: the GUI computes it only
    once nothing is being dragged. A finite object has no beam diameter, so it gets None;
    its image-side NA is in the spot (``SpotResult.numerical_aperture``).

    The f-number is the effective focal length over the transmitted beam's diameter (the
    entrance pupil the light fills): Zemax's image-space F/#, for an object at infinity. It
    is not the working F/#, 1 / (2 n' sin theta') of the real marginal ray, which differs
    from it for a beam with vergence and at large apertures. The focal length is 1/power, so
    with the image in a medium Optiland's image-side ``f2`` is divided by its index (#188).
    """
    beam = state.selected_field
    if not state.focusing_elements or not isinstance(beam, BeamField):
        return None
    optic = build_optic(state)
    probe = _probe_transmitted_beam(state, optic)
    with np.errstate(divide="ignore", invalid="ignore"):  # as in ``system_summary``
        effective_focal_length = float(optic.paraxial.f2()) / image_index(state, beam.wavelength_nm)
    if is_afocal(effective_focal_length):
        return None  # an afocal system, such as a 4f relay, has no f-number
    if probe.equal_area_diameter_mm > 0.0:
        f_number = abs(effective_focal_length) / probe.equal_area_diameter_mm
    else:
        f_number = float("nan")
    return FNumberResult(
        f_number=f_number,
        transmitted_beam_diameter=probe.equal_area_diameter_mm,
        beam_is_clipped=probe.is_clipped,
    )


def transmitted_beam_diameter(state: OpticalState) -> float:
    """Diameter (mm) of the smallest circle about the chief ray that holds the part of the
    selected field's beam that gets through every lens.

    The beam is taken on axis (no angle or offset), so this measures what the lens rims
    allow, not vignetting. For a round clip it is the diameter of what gets through; a fold
    mirror or a rectangle may clip more along one direction, and then it is the longest extent
    (a rectangle's diagonal). See
    ``_probe_transmitted_beam``.
    """
    return _probe_transmitted_beam(state, build_optic(state)).widest_diameter_mm


class _BeamProbe(NamedTuple):
    """What ``_probe_transmitted_beam`` finds, as diameters at the source plane (mm)."""

    widest_diameter_mm: float  # of the smallest circle about the chief ray holding what passes
    equal_area_diameter_mm: float  # of the circle with the area of what passes
    launched_diameter_mm: float  # of the beam as launched
    is_clipped: bool  # whether any of the beam is cut off


def _probe_transmitted_beam(state: OpticalState, optic: Optic) -> _BeamProbe:
    """How much of the on-axis beam gets through (see ``_BeamProbe``).

    A dense fan of rays across the selected field's beam, put on axis, is traced, and the
    widest ray that gets through sets the transmitted diameter (0 if none does). Widths are
    measured where the rays cross the source plane, from the middle (chief) ray, so they
    are right whether the beam is launched as described or to fill the stop. Only a beam
    has a diameter.

    Where every rim that cuts the beam is round, one fan along y says it all. Obstructions
    (#374) do not count: the f-number is the aperture's, as in Zemax.

    Two kinds of edge are not round, and leave light that is not round: a fold mirror's
    outline, which clips differently along and across its tilt, and a rectangular lens, window
    or aperture (#23). Whether one of them cuts some of the beam is found by tracing
    ``OUTLINE_PROBE_SPOKES`` fans through the beam's middle with and without the mirrors, or the rectangles.
    If so, the beam that gets through is described by those fans instead: by its farthest ray
    (``widest_diameter_mm``) and by the circle of equal area, the root mean square of the
    extents along them (``equal_area_diameter_mm``). Both are the same however the mirror or
    the rectangle is turned about the axis, and a beam clipped in x alone is found to be
    clipped. Where none cuts any of it, the result is that of the bench without the mirrors.

    A design with a cylindrical lens has an f-number in each of its two sections
    (``cylinder_focus.section_summaries``), so a rectangle there keeps the one fan along y: the
    width in the section asked for.

    Raises
    ------
    TypeError
        If the selected field is an object point.
    """
    beam = state.selected_field
    if not isinstance(beam, BeamField):
        raise TypeError("Only a beam has a transmitted diameter; this field is an object point")
    # The system's own clipping, not a window the file chose: no vignetting factors.
    on_axis_beam = replace(
        beam,
        angle_deg=0.0,
        angle_x_deg=0.0,
        offset_mm=0.0,
        offset_x_mm=0.0,
        vignetting=VignettingFactors(),
    )
    if any(is_fold_mirror(element) for element in state.elements):
        spokes = _trace_spokes(state, optic, on_axis_beam)
        bare_state = replace(state, elements=[e for e in state.elements if not is_plain_fold(e)])
        bare = _trace_spokes(bare_state, build_optic(bare_state), on_axis_beam)
        # A scanner's face with corners shapes the beam: its spokes are drawn in to the face (#507).
        # One that sends it back tilted (#588) puts it off the middle of the lenses it meets again.
        shaped = scanners.is_cut_to_outline(state, on_axis_beam) or has_tilted_mirror(state)
        if shaped or np.any(spokes.getting_through != bare.getting_through):
            return _probe_of_spokes(spokes)
        # No mirror cuts any of the light: as on a bench with no mirror.
    if _has_rectangles(state) and not has_cylinders(state):
        spokes = _trace_spokes(state, optic, on_axis_beam)
        with rectangles_seen_through(optic):
            uncut = _trace_spokes(state, optic, on_axis_beam)
        if np.any(spokes.getting_through != uncut.getting_through):
            return _probe_of_spokes(spokes)

    pupil_x, pupil_y = pupil_points("line_y", PUPIL_PROBE_RAYS)
    rays = launch_rays(state, on_axis_beam, optic, pupil_x, pupil_y)
    # Where each ray crosses the source plane, read before the trace moves the rays on.
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    crossing = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    half_widths = np.abs(crossing - crossing[PUPIL_PROBE_RAYS // 2])
    launched = np.asarray(rays.i, dtype=float) > 0  # all, unless some could not be aimed
    # The f-number is the aperture's: an obstruction in the beam does not count (#374).
    getting_through = transmitted(trace_reference_rays(optic, rays))
    nominal = 2.0 * float(half_widths[launched].max(initial=0.0))
    widest = 2.0 * float(half_widths[getting_through].max(initial=0.0))
    return _BeamProbe(widest, widest, nominal, widest < nominal * (1.0 - 1e-9))


def _has_rectangles(state: OpticalState) -> bool:
    """True if a lens, window or aperture on the bench has a rectangular opening."""
    return any(clear_rectangle_half_sides_mm(element) is not None for element in state.elements)


class _Spokes(NamedTuple):
    """The rays of ``_spoke_points`` traced: for each, whether it was launched and gets
    through, and how far (mm) it crossed the source plane from the chief ray (the first)."""

    launched: np.ndarray
    getting_through: np.ndarray
    half_widths: np.ndarray


def _trace_spokes(state: OpticalState, optic: Optic, beam: BeamField) -> _Spokes:
    """Trace ``_spoke_points`` of a beam through the system (see ``_probe_transmitted_beam``)."""
    pupil_x, pupil_y = _spoke_points()
    (rays,), _ = launch_fields_reporting(
        state, [beam], optic, pupil_x, pupil_y, drawn_in=slice(None)
    )
    # Where each ray crosses the source plane, read before the trace moves the rays on.
    distance_mm = state.beam_reference_z() - AXIS_START_Z
    crossing_x = np.asarray(rays.x + distance_mm * rays.L / rays.N, dtype=float)
    crossing_y = np.asarray(rays.y + distance_mm * rays.M / rays.N, dtype=float)
    launched = np.asarray(rays.i, dtype=float) > 0
    getting_through = transmitted(trace_reference_rays(optic, rays))  # as above (#374)
    half_widths = np.hypot(crossing_x - crossing_x[0], crossing_y - crossing_y[0])
    return _Spokes(launched, getting_through, half_widths)


def _probe_of_spokes(spokes: _Spokes) -> _BeamProbe:
    """The transmitted beam from the traced spokes: how far along each of them (both halves
    of every line) a ray gets through, as the circle holding them all and the circle of equal
    area (twice the root mean square of those reaches)."""
    lines = (OUTLINE_PROBE_SPOKES, OUTLINE_PROBE_RAYS)
    through_on_line = spokes.getting_through[1:].reshape(lines)
    reach_on_line = np.where(through_on_line, spokes.half_widths[1:].reshape(lines), 0.0)
    middle = OUTLINE_PROBE_RAYS // 2
    reach = np.concatenate(
        [reach_on_line[:, middle + 1 :].max(axis=1), reach_on_line[:, :middle].max(axis=1)]
    )
    if not spokes.getting_through[0]:
        reach = np.zeros_like(reach)
    nominal = 2.0 * float(spokes.half_widths[spokes.launched].max(initial=0.0))
    is_clipped = bool(spokes.getting_through[spokes.launched].sum() < spokes.launched.sum())
    return _BeamProbe(
        2.0 * float(reach.max()), 2.0 * float(np.sqrt(np.mean(reach**2))), nominal, is_clipped
    )


def _spoke_points() -> tuple[np.ndarray, np.ndarray]:
    """Pupil places for finding how much of the beam gets through edges that are not round: the
    middle first, then ``OUTLINE_PROBE_SPOKES`` straight lines of ``OUTLINE_PROBE_RAYS`` (an odd
    number) places each across the pupil through its middle, in directions evenly spread over half a turn."""
    angle = np.pi * np.arange(OUTLINE_PROBE_SPOKES) / OUTLINE_PROBE_SPOKES
    along = np.linspace(-1.0, 1.0, OUTLINE_PROBE_RAYS)
    pupil_x = np.append(0.0, np.outer(np.cos(angle), along).ravel())
    pupil_y = np.append(0.0, np.outer(np.sin(angle), along).ravel())
    return pupil_x, pupil_y


def stop_clipped_by(state: OpticalState) -> int | None:
    """The element that cuts the selected field's on-axis light before the stop does.

    Only while the fields fill the stop: the on-axis field is aimed to fill it, and a surface
    in front that blocks any of those rays (of an element in front, or of the stop's own lens
    ahead of its stop) means the stop is not what limits them.
    Off-axis clipping is ordinary vignetting and is not reported, nor are obstructions. None
    if nothing clips.
    """
    stop = filled_stop(state)
    if stop is None:
        return None
    selected = state.selected_field
    on_axis: AnyField
    if isinstance(selected, ObjectPoint):
        on_axis = replace(selected, height_x_mm=0.0, height_y_mm=0.0)
    else:
        on_axis = replace(selected, angle_deg=0.0, angle_x_deg=0.0, vignetting=VignettingFactors())
    optic = build_optic(state)
    # An obstruction (#374) is not an edge that limits the light: it does not count.
    pupil_x, pupil_y = pupil_points("line_y", PUPIL_PROBE_RAYS)
    if _has_rectangles(state) and not has_cylinders(state):
        # A rectangle may cut the light in x alone, or at its corners alone (#23).
        spokes_x, spokes_y = _spoke_points()
        pupil_x, pupil_y = np.append(pupil_x, spokes_x), np.append(pupil_y, spokes_y)
    with obstructions_seen_through(optic):
        trace_rays(optic, launch_rays(state, on_axis, optic, pupil_x, pupil_y))
    intensity = np.asarray(optic.surfaces.intensity, dtype=float)  # one row for each surface
    for element_index in range(stop.element_index + 1):
        first, last = state.surface_range(element_index)
        last = min(last, stop.surface_index - 1)  # only what the light meets before the stop
        # A ray that could not be aimed is dead from the start (surface 0): not counted.
        if np.any((intensity[first : last + 1] <= 0) & (intensity[0] > 0)):
            return element_index
    return None


def open_aperture_diameter_mm(state: OpticalState, element_index: int) -> float:
    """The diameter (mm) an open aperture is drawn with now, to two decimals."""
    return round(trace_fast(state).aperture_open_diameters_mm[element_index], 2)
