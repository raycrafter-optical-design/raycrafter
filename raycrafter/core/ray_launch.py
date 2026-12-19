"""The rays of each field (beam), generated here and handed to Optiland to trace.

Optiland can generate rays itself from an object, an entrance pupil and a list of field
angles, but all of those belong to the whole system. Our fields each have their own
diameter, angle, vergence, offset and wavelength, so instead we build the Optiland system
once and launch every field's rays ourselves. This is also fast: all the fields can be traced
together (see ``join_rays``). The MTF is the exception: it needs Optiland's own pupil model
(see ``optic_builder.build_optic_for_beam``).

There are two kinds of field, each with its own launcher; ``launch_rays`` picks the right one.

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

When the fields fill the aperture stop (``raycrafter.core.stop``), a ray's pupil point says
instead where it crosses the stop (for an off-axis parabola, the plane across the path at the
point the axis meets it, #406): (px, py) times the stop's radius, times
``OpticalState.stop_fill_fraction``; turned round (-px, -py) where the stop is an inverted
image of the entrance pupil, so that a pupil point stays at the entrance, as in Zemax
(``_pupil_signs``). The ray that does so is
found by real ray aiming (``raycrafter.core.aiming``). A beam keeps its angle and vergence:
the chief ray, aimed through the centre of the stop, gives its offset, and the vergence is
about that ray. An object point keeps its position: its rays' directions are found. Rays
that cannot be aimed (they miss a surface) count as blocked. A field that cannot be aimed at
all, e.g. because the source is imaged onto the stop, is launched as described
(``unaimable_fields``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import cast

import numpy as np
from optiland.distribution import create_distribution
from optiland.optic import Optic
from optiland.rays import RealRays

from raycrafter.core import aiming, obstructions, scan_mirror, scanners
from raycrafter.core.aim_maps import AimMap, fit_map
from raycrafter.core.media import medium_index
from raycrafter.core.optic_builder import build_optic, obstructions_seen_through
from raycrafter.core.plate_tilt import first_vertex_local_z
from raycrafter.core.scanner_optiland import SCAN_ANGLES_ATTRIBUTE
from raycrafter.core.state import (
    AXIS_START_Z,
    AnyField,
    BeamField,
    EvaluatedState,
    GuideRays,
    ObjectPoint,
    OpticalState,
    PlacedMirror,
)
from raycrafter.core.stop import STOP_FILL_FRACTION, FilledStop, aiming_design, filled_stop

# A field is not aimed if filling the stop would need a beam wider than this at the source
# plane, or rays from an object point steeper than this slope (dy/dz; 5 is 79 degrees). The
# radius is more than the Hubble's 1.2 m stop (#422).
MAX_AIMED_BEAM_RADIUS_MM = 2000.0
MAX_AIMED_SLOPE = 5.0
REACHING_SCAN_SPAN_MM = 200.0  # a beam's offset is searched this far either way ...
REACHING_SCAN_POINTS = 801  # ... in this many steps, for a start that is not blocked
BEAM_PROBE_STEP_MM = 1e-3  # finite difference steps of the aiming's two unknowns
POINT_PROBE_STEP_SLOPE = 1e-5
# How near its target a ray is aimed, as a fraction of the stop's radius. Each must stay well
# inside the rim inset ``stop.STOP_FILL_FRACTION``, or rim rays are blocked.
AIM_TOLERANCE = 1e-8
WARM_AIM_TOLERANCE = 3e-8  # a little coarser when starting from the last solution ...
MAX_KEPT_MAPS = 64  # aiming maps an ``AimMemory`` keeps (``keep_maps``)
MIN_AIM_TOLERANCE_MM = 1e-8  # ... but no finer than this, e.g. for a closed aperture
# An entrance pupil further than this from an object point is at infinity (telecentric), as
# for the pupils drawn on the bench (``overlays.LARGEST_PUPIL_DISTANCE_MM``).
LARGEST_PUPIL_DISTANCE_MM = 1e5


def _slope_x(beam: BeamField) -> float:
    """dx/dz of a beam's central ray."""
    return float(np.tan(np.radians(beam.angle_x_deg)))


def _slope_y(beam: BeamField) -> float:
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
    (``_Aim._targets``) both use it, so every analysis does.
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
    slope = float(np.hypot(_slope_x(beam), _slope_y(beam)))
    if slope == 0.0:
        return offset_x, offset_y
    along_x, along_y = _slope_x(beam) / slope, _slope_y(beam) / slope
    extra = (np.sqrt(1.0 + slope**2) - 1.0) * (along_x * offset_x + along_y * offset_y)
    return offset_x + extra * along_x, offset_y + extra * along_y


@dataclass
class _Solution:
    """One aiming's result, from which the next can start."""

    pupil_x: np.ndarray
    pupil_y: np.ndarray
    radius_mm: float  # of the stop
    chiefs: np.ndarray  # fields x 2: each chief ray's unknowns
    chief_slopes: np.ndarray  # fields x 2 x 2: for finding the chief ray
    unknowns: np.ndarray  # rays x 2
    slopes: np.ndarray  # rays x 2 x 2
    on_target: np.ndarray  # rays: False for those that could not get there
    signs: np.ndarray  # 2: -1 where the stop is inverted (``_Aim.signs``)


class AimMemory:
    """Remembers aimed rays, so that the next aiming starts close to its answer.

    Between two redraws of a drag the rays hardly move, so starting from the last solution
    takes far fewer traces than starting afresh. What is remembered is only a first guess:
    the result is solved to the same targets either way.
    """

    def __init__(self) -> None:
        self.solutions: dict[tuple, _Solution] = {}
        # Each field's aiming map (``aim_maps``) from its last fresh aiming, by
        # ``_light_key``: a start for aiming it again, at any pupil points.
        self.maps: dict[tuple, AimMap] = {}
        # Each field's chief ray, by ``_light_key``, with the Optiland system it was solved on:
        # taken as found only by a launch on that very system (``_Aim.launch``).
        self.chief_rays: dict[tuple, tuple[Optic, _OneChief]] = {}

    def keep_maps(self, maps: dict[tuple, AimMap]) -> None:
        """Keep these fields' maps (by ``_light_key``), with at most ``MAX_KEPT_MAPS``: the
        oldest go first, as fields edited step by step leave one behind at each step."""
        for key, fitted in maps.items():
            self.maps.pop(key, None)  # to the end, as the newest
            self.maps[key] = fitted
        while len(self.maps) > MAX_KEPT_MAPS:
            del self.maps[next(iter(self.maps))]

    def recall(self, key: tuple, pupil_x: np.ndarray, pupil_y: np.ndarray) -> _Solution | None:
        """The last solution for this kind of launch, if it was for the same pupil points."""
        solution = self.solutions.get(key)
        if solution is None:
            return None
        same = np.array_equal(solution.pupil_x, pupil_x) and np.array_equal(
            solution.pupil_y, pupil_y
        )
        return solution if same else None


@dataclass
class _Chiefs:
    """The chief rays of some fields, as ``_Aim.find_chiefs`` found them."""

    chiefs: np.ndarray  # fields x 2
    chief_slopes: np.ndarray  # fields x 2 x 2
    slopes: np.ndarray  # fields x 2 x 2: about each chief ray
    aimable: np.ndarray  # fields
    centres: np.ndarray | None
    signs: np.ndarray  # 2


@dataclass
class _OneChief:
    """One field's share of a ``_Chiefs``: what a launch of that field alone can start from."""

    chief: np.ndarray  # 2
    chief_slopes: np.ndarray  # 2 x 2
    slopes: np.ndarray  # 2 x 2
    aimable: bool
    centre: np.ndarray | None  # 2, a beam's only
    signs: np.ndarray  # 2: those found with the other fields of its launch


class ChiefMemory:
    """Keeps the chief rays found for one launch, for more launches of the same fields at
    other pupil points, on the same system (#293), and each field's aiming map
    (``aim_maps``), from which their other rays start.

    Each launch at a filled stop first solves every field's chief ray, which does not depend
    on the pupil points. Probing a cut beam's pupil (``pupil_fit``) launches one field many
    times over: with this, its chief ray is solved once. The result is the same as solving
    it each time. Use a memory only while the bench, the system and the fields stay the same.
    """

    def __init__(
        self, memory: AimMemory | None = None, effort: aiming.AimingEffort = aiming.EXACT
    ) -> None:
        self.found: _Chiefs | None = None
        # How hard the launches that use this memory try for a ray that will not aim (#447).
        self.effort = effort
        self.maps: dict[int, AimMap] = {}  # by field number; the first fitted is kept
        # Where to find a map for a field this memory has none for yet: one from a launch of
        # the same field on (nearly) the same system, such as the redraw it is part of.
        self.memory = memory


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


def launch_rays(
    state: OpticalState,
    light: AnyField,
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    chiefs: ChiefMemory | None = None,
) -> RealRays:
    """Optiland rays for one field of either kind, as ``launch_fields`` launches them.

    ``chiefs`` keeps the field's chief ray between launches (see ``ChiefMemory``)."""
    return launch_fields_reporting(state, [light], optic, pupil_x, pupil_y, chiefs=chiefs)[0][0]


def launch_fields(
    state: OpticalState,
    lights: list[AnyField],
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    memory: AimMemory | None = None,
) -> list[RealRays]:
    """Optiland rays for several fields of one kind, each with the same pupil points.

    The fields fill the stop if the design says so (they are then aimed together, which is
    far faster than one at a time); otherwise each is launched as it is described
    (``launch_beam`` or ``launch_from_point``).

    Parameters
    ----------
    state : OpticalState
        The bench.
    lights : list of BeamField, or list of ObjectPoint
        The fields; they need not be those of the bench.
    optic : optiland.optic.Optic
        The system built from ``state``.
    pupil_x, pupil_y : numpy.ndarray
        Normalised pupil coordinates of the rays (see ``pupil_points``).
    memory : AimMemory, optional
        When aiming: start from the solution remembered for such a launch, and remember
        this one.

    Returns
    -------
    list of optiland.rays.RealRays
        One set for each field, in order.
    """
    return launch_fields_reporting(state, lights, optic, pupil_x, pupil_y, memory)[0]


def launch_fields_reporting(
    state: OpticalState,
    lights: list[AnyField],
    optic: Optic,
    pupil_x: np.ndarray,
    pupil_y: np.ndarray,
    memory: AimMemory | None = None,
    chiefs: ChiefMemory | None = None,
    draw_guide_beams: bool = False,
) -> tuple[list[RealRays], list[int]]:
    """As ``launch_fields``, also saying which fields could not fill the stop.

    ``draw_guide_beams`` is for drawing only: with a light guide set to ``GuideRays.DIRECTIONS``
    the points launch as its beams (``_launch_guide_beam``). Never set for an analysis.

    ``chiefs`` (not with ``memory``) keeps the fields' chief rays for the next launch of the
    same fields (see ``ChiefMemory``).

    Returns
    -------
    rays : list of optiland.rays.RealRays
        One set for each field, in order.
    unaimable : list of int
        The positions in ``lights`` of fields that were to fill the stop but cannot, and are
        launched as described.
    """
    aimed_by, aim_optic = _aiming(state, optic)
    stop = filled_stop(aimed_by)
    if stop is None:
        as_described = [
            _launch_as_described(state, light, optic, pupil_x, pupil_y, draw_guide_beams)
            for light in lights
        ]
        return as_described, []
    aim = _Aim(aimed_by, lights, aim_optic, stop)

    def unaimable() -> list[int]:
        return [number for number, aimable in enumerate(aim.aimable) if not aimable]

    if memory is None:
        launched = aim.launch(pupil_x, pupil_y, chiefs)
    else:
        key = (stop.element_index, aim.beams, len(lights), pupil_x.size)
        last = memory.recall(key, pupil_x, pupil_y)
        from_last = None if last is None else aim.launch_again(last)
        # With nothing to start from, or a start that led nowhere, aim afresh, from the maps
        # of the last fresh aiming of these fields if there was one.
        if from_last is None:
            keys = [_light_key(stop, aim.beams, light) for light in lights]
            known = {
                number: memory.maps[key] for number, key in enumerate(keys) if key in memory.maps
            }
            # The chief rays found are kept in the memory, for the launches of single fields
            # on this same system that may follow (a cut spot's pupil probed, ``pupil_fit``).
            launched = aim.launch(pupil_x, pupil_y, ChiefMemory(memory), maps=known)
            memory.keep_maps({keys[number]: fitted for number, fitted in aim.maps.items()})
        else:
            launched = from_last
        if aim.solution is not None:
            memory.solutions[key] = aim.solution
    if aim_optic is not optic:
        _move_to_optic(launched, local_z(state, optic, 0.0) - local_z(aimed_by, aim_optic, 0.0))
    return launched, unaimable()


def _start_from_maps(
    maps: dict[int, AimMap],
    rows: np.ndarray,
    targets: np.ndarray,
    chiefs: np.ndarray,
    start: np.ndarray,
    slopes: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """The first guesses and slopes of the rays (by ``rows``, their field's number), taken
    from the field's map (``aim_maps``) where it covers the target and can be inverted."""
    if not maps:
        return start, slopes
    start, slopes = start.copy(), slopes.copy()
    for number, field_map in maps.items():
        mine = np.flatnonzero((rows == number) & field_map.covers(targets))
        if mine.size == 0:
            continue
        offsets, map_slopes = field_map.guess(targets[mine])
        usable = np.isfinite(offsets).all(axis=1) & np.isfinite(map_slopes).all(axis=(1, 2))
        start[mine[usable]] = chiefs[mine[usable]] + offsets[usable]
        slopes[mine[usable]] = map_slopes[usable]
    return start, slopes


def _light_key(stop: FilledStop, beams: bool, light: AnyField) -> tuple:
    """What an ``AimMemory`` keeps a field's aiming map by: the stop and the field itself."""
    return (stop.element_index, beams, repr(light))


def _aiming(state: OpticalState, optic: Optic) -> tuple[OpticalState, Optic]:
    """The design that aims the fields (``stop.aiming_design``) and its Optiland system:
    ``state`` and ``optic`` themselves, unless ``state`` is cut off at its evaluation plane in
    front of the stop the fields fill (#245). The whole design's system is then built once and
    kept on the cut-off state."""
    aimed_by = aiming_design(state)
    if aimed_by is state:
        return state, optic
    assert isinstance(state, EvaluatedState)  # only a cut-off design is aimed by another
    if state.whole_optic is None:
        state.whole_optic = build_optic(aimed_by)
    return aimed_by, cast(Optic, state.whole_optic)


def _move_to_optic(bundles: list[RealRays], shift_mm: float) -> None:
    """Move launched rays along z by ``shift_mm``: from the local z of the system that aimed
    them to that of the system that traces them (the same plane of the bench). Nothing moves
    while both start at the same surface, as they do when the evaluation plane is behind the
    first lens."""
    if shift_mm == 0.0:
        return
    for rays in bundles:
        rays.z = rays.z + shift_mm


def unaimable_fields(state: OpticalState, optic: Optic) -> list[int]:
    """The numbers of the bench's fields that cannot fill the stop, and so are launched as
    described. Empty if the fields are not asked to fill it."""
    aimed_by, aim_optic = _aiming(state, optic)
    stop = filled_stop(aimed_by)
    if stop is None:
        return []
    aim = _Aim(aimed_by, state.fields, aim_optic, stop)
    aim.find_chiefs()
    return [number for number, aimable in enumerate(aim.aimable) if not aimable]


def _launch_as_described(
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
        slope_x = _slope_x(beam) - vergence_per_mm * from_centre_x
        slope_y = _slope_y(beam) - vergence_per_mm * from_centre_y

    wavelengths_um = np.full(pupil_x.size, beam.wavelength_um)
    rays = _rays_through_reference(
        state, optic, x_at_reference, y_at_reference, slope_x, slope_y, wavelengths_um
    )
    if missed_mirror is not None and missed_mirror.any():
        rays.i = np.where(missed_mirror, 0.0, rays.i)  # blocked, as Optiland marks them
    return rays


def _rays_through_reference(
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


def _pupil_signs(slopes: np.ndarray) -> np.ndarray:
    """(+1, +1), or -1 in x and/or y where the stop is an inverted image of the entrance pupil.

    A pupil point means a place in the entrance pupil, as in Zemax, where its sign is
    kept whatever the system does after. The stop is the entrance pupil's image, upright or
    inverted (a relay before the stop turns it round). An inverted stop's (px, py) is then
    at (-px, -py) of the stop. ``slopes`` holds how a ray's place on the stop follows where it
    crosses the source plane, at a fixed slope (n x 2 x 2, for some rays or fields): that is
    the magnification from the entrance pupil to the stop, whose sign is the sign of the sum of
    each diagonal. A beam's unknowns are those places (``_Aim``); an object point's are its
    slopes, so its signs come from ``_point_pupil_signs``.
    """
    diagonal = np.nansum(np.diagonal(slopes, axis1=-2, axis2=-1), axis=0)
    return np.where(diagonal < 0.0, -1.0, 1.0)


def _point_pupil_signs(height_slopes: np.ndarray, slope_slopes: np.ndarray) -> np.ndarray:
    """``_pupil_signs`` for object points (#325).

    In paraxial terms a ray at height h and slope u on the source plane crosses the stop at
    A h + B u, where A is the magnification from the entrance pupil to the stop and B = A z,
    z the distance from the source to the entrance pupil. An object point's unknowns are its
    slopes, whose matrices (``slope_slopes``) give B, and the sign of B is that of the stop
    only while the entrance pupil is in front of the point (z > 0). When it is behind it, the
    ray through the pupil's +y side leaves the point going down, so the sign is taken from A
    (``height_slopes``: the place on the stop against the height on the source plane).

    With the entrance pupil at infinity (object space telecentric, A near 0), Zemax's pupil
    points are directions, which B's sign follows.
    """
    magnification = np.nansum(np.diagonal(height_slopes, axis1=-2, axis2=-1), axis=0)
    slope_term = np.nansum(np.diagonal(slope_slopes, axis1=-2, axis2=-1), axis=0)
    at_infinity = np.abs(slope_term) >= LARGEST_PUPIL_DISTANCE_MM * np.abs(magnification)
    sign_of = np.where(at_infinity, slope_term, magnification)
    return np.where(sign_of < 0.0, -1.0, 1.0)


class _Aim:
    """The aiming of some fields, of one kind, at the stop.

    Each ray has two unknowns: for a beam, where it crosses the reference plane (x, y, mm);
    for an object point, its slopes (dx/dz, dy/dz). The chief ray of every field is solved
    first, then the other rays about it: from scratch (``launch``) or from an earlier
    solution (``launch_again``).

    Attributes
    ----------
    aimable : numpy.ndarray
        Boolean for each field: False if it cannot fill the stop. Set by ``find_chiefs``.
    signs : numpy.ndarray
        (+1, +1), or -1 in x and/or y where the stop is an inverted image of the entrance
        pupil, so that a pupil point keeps its place there. Set by ``find_chiefs``.
    solution : _Solution or None
        After a launch in which every field was aimed, where the next one can start.
    """

    def __init__(
        self, state: OpticalState, lights: list[AnyField], optic: Optic, stop: FilledStop
    ) -> None:
        self.state, self.lights, self.optic, self.stop = state, lights, optic, stop
        self.beams = not isinstance(lights[0], ObjectPoint)
        stop_element = state.elements[stop.element_index]
        self.stop_is_plane = isinstance(stop_element, PlacedMirror) and stop_element.is_off_axis
        self.wavelengths_um = np.array([light.wavelength_um for light in lights])
        self.step = BEAM_PROBE_STEP_MM if self.beams else POINT_PROBE_STEP_SLOPE
        self.tolerance_mm = max(AIM_TOLERANCE * stop.filled_radius_mm, MIN_AIM_TOLERANCE_MM)
        # Until a beam's centre is known, its vergence has nothing to act about, so every
        # probe is a chief ray (``centres`` is None).
        self.centres: np.ndarray | None = None
        self.aimable = np.zeros(len(lights), dtype=bool)
        self.solution: _Solution | None = None
        self.maps: dict[int, AimMap] = {}  # fitted by ``launch`` (``aim_maps``)

    def find_chiefs(self) -> None:
        """Solve each field's chief ray, through the centre of the stop, and see how a ray's
        place on the stop changes with its unknowns about it."""
        fields = np.arange(len(self.lights))
        start = self._first_guess()
        safe = 0.0 * start
        blocked = ~np.isfinite(self._positions(start, fields)).all(axis=1)
        if blocked.any():
            # Strong pupil aberration (a wide-angle retrofocus lens) can put the first guess
            # where a surface blocks it, and the search has nothing to start from.
            start[blocked] = self._reaching_start(np.flatnonzero(blocked), start[blocked])
            safe = np.where(blocked[:, None], start, safe)
        centre = np.zeros((len(self.lights), 2))
        self.chief_slopes = aiming.jacobians(self._positions, start, fields, self.step)
        self.chiefs, reached, _slopes = aiming.aim(
            self._positions,
            start,
            centre,
            self.chief_slopes,
            fields,
            self.tolerance_mm,
            safe=safe,
        )
        # A search started from the scan can also solve where the chief ray reaches the stop but
        # a surface behind blocks it (a sliver of offsets that reaches the stop's centre between
        # blocked ones, US005899585 at 36.4 deg). Only those fields are checked: the check
        # traces the whole system, and a field aimed from its own offset needs none.
        missed = ~reached
        scanned = np.flatnonzero(blocked & reached)
        if scanned.size:
            missed[scanned] = ~self._gets_through(self.chiefs[scanned], scanned)
        missed = np.flatnonzero(missed)
        if missed.size:
            self._aim_chiefs_again(missed, reached)
        if self.beams:
            self.centres = self.chiefs.copy()

        self.slopes = aiming.jacobians(self._positions, self.chiefs, fields, self.step)
        finite = np.isfinite(self.slopes).all(axis=(1, 2))
        smallest = np.zeros(len(self.lights))
        smallest[finite] = np.linalg.svd(self.slopes[finite], compute_uv=False)[:, -1]
        limit = MAX_AIMED_BEAM_RADIUS_MM if self.beams else MAX_AIMED_SLOPE
        # The most the unknowns must change to cross the whole stop is radius / smallest.
        self.aimable = reached & finite & (smallest * limit > self.stop.radius_mm)
        self.aimable &= smallest > 0.0
        self.signs = self._find_signs()

    def _find_signs(self) -> np.ndarray:
        """Whether the stop is an inverted image of the entrance pupil (``signs``), from the
        aimable fields' rays about their chief rays."""
        aimed = np.flatnonzero(self.aimable)
        if self.beams or aimed.size == 0:
            return _pupil_signs(self.slopes[aimed])

        # An object point's: how the place on the stop follows the height on the source plane.
        def shifted(shifts: np.ndarray, rows: np.ndarray) -> np.ndarray:
            return self._positions(self.chiefs[rows], rows, shifts)

        height_slopes = aiming.jacobians(
            shifted, np.zeros((aimed.size, 2)), aimed, BEAM_PROBE_STEP_MM
        )
        return _point_pupil_signs(height_slopes, self.slopes[aimed])

    def _aim_chiefs_again(self, missed: np.ndarray, reached: np.ndarray) -> None:
        """Solve the chief rays of the ``missed`` fields again, from the reaching ray nearest
        to the centre of the stop, and put the result in ``chiefs``, ``chief_slopes`` and
        ``reached``.

        The first search starts at the field's own offset, and where the surfaces bend rays
        steeply there (a ray that grazes a lens's rim, in a wide-angle lens), the slopes
        measured at the start can have the wrong sign or size. The search then walks off the
        way that is blocked and stops short, though a chief ray exists (US005899585 at 21 deg).
        The same goes for a chief ray solved where it reaches the stop but is blocked behind it.
        """
        fields = np.arange(len(self.lights))[missed]
        start = self._reaching_start(fields, self.chiefs[missed], through=True)
        chief_slopes = aiming.jacobians(self._positions, start, fields, self.step)
        chiefs, found, chief_slopes = aiming.aim(
            self._positions,
            start,
            np.zeros((missed.size, 2)),
            chief_slopes,
            fields,
            self.tolerance_mm,
            safe=start,
        )
        # One that is not found keeps its first result, as does one whose first result got
        # through the system while this does not.
        better = found & (self._gets_through(chiefs, fields) | ~reached[missed])
        solved, found = missed[better], better
        self.chiefs[solved] = chiefs[found]
        self.chief_slopes[solved] = chief_slopes[found]
        reached[solved] = True

    def _reaching_start(
        self, fields: np.ndarray, guesses: np.ndarray, through: bool = False
    ) -> np.ndarray:
        """For fields whose first guess is blocked, the unknowns (in the field's plane of
        incidence) that reach the stop and come nearest to its centre; the guess if none do.

        With ``through`` (a search run again), rays that go on to the image are preferred to
        those a surface behind the stop blocks: a sliver of offsets can reach the stop's centre
        and be blocked after it, while the chief ray is among the wider range of offsets that
        get through. The first search does without, as it traces the whole system."""
        span = REACHING_SCAN_SPAN_MM if self.beams else MAX_AIMED_SLOPE
        scan = np.linspace(-span, span, REACHING_SCAN_POINTS)
        found = guesses.copy()
        for row, field in enumerate(fields):
            probes = np.column_stack([np.zeros_like(scan), scan])
            rows = np.full(scan.size, field)
            positions = self._positions(probes, rows)
            distance = np.hypot(positions[:, 0], positions[:, 1])
            if np.isfinite(distance).any():
                if through:
                    gets_through = self._gets_through(probes, rows) & np.isfinite(distance)
                    if gets_through.any():
                        distance = np.where(gets_through, distance, np.nan)
                found[row] = probes[np.nanargmin(distance)]
        return found

    def _gets_through(self, unknowns: np.ndarray, rows: np.ndarray) -> np.ndarray:
        """Boolean for each ray (``_rays``): True if it reaches the image plane unblocked."""
        rays = self._rays(unknowns, rows)
        # The probes span far past the stop on purpose: a ray that misses a surface turns NaN
        # on the way, which ``transmitted`` counts as blocked, so numpy need not warn of it.
        # Obstructions do not count: aiming is about the stop (#374).
        with np.errstate(invalid="ignore"), obstructions_seen_through(self.optic):
            for surface in self.optic.surfaces.surfaces:
                surface.trace(rays, record=False)
        return transmitted(rays)

    def launch(
        self,
        pupil_x: np.ndarray,
        pupil_y: np.ndarray,
        chiefs: ChiefMemory | None = None,
        maps: dict[int, AimMap] | None = None,
    ) -> list[RealRays]:
        """Each field's rays, crossing the stop at (pupil_x, pupil_y) times its radius; the
        chief rays are taken from ``chiefs`` if it holds them, else found and kept there.

        The rays start from each field's aiming map (``aim_maps``) where there is one: from
        ``chiefs``, else from ``maps``. The maps fitted to the rays solved here are kept in
        ``maps`` (the attribute), and in ``chiefs`` for a field it has none for."""
        chiefs_memory = chiefs
        effort = aiming.EXACT if chiefs is None else chiefs.effort
        remembered = self._chiefs_on_this_system(chiefs_memory)
        if chiefs_memory is not None and chiefs_memory.found is not None:
            self._recall_chiefs(chiefs_memory.found)
        elif remembered is not None:
            self._recall_chiefs(remembered)
            if chiefs_memory is not None:
                chiefs_memory.found = remembered
        else:
            self.find_chiefs()
            self._keep_chiefs(chiefs_memory)
        aimed = np.flatnonzero(self.aimable)
        rows = np.repeat(aimed, pupil_x.size)
        targets = self._targets(pupil_x, pupil_y, aimed)

        chief_unknowns, slopes = self.chiefs[rows], self.slopes[rows]
        unknowns, on_target = chief_unknowns, np.empty(0, dtype=bool)
        if rows.size:
            # First guesses as if the stop's coordinates changed evenly with the unknowns,
            # or from a field's map of an earlier aiming where it covers the target.
            linear_start = chief_unknowns + aiming.solve_2x2(slopes, targets)
            known = self._known_maps(chiefs_memory, maps)
            start, map_slopes = _start_from_maps(
                known, rows, targets, chief_unknowns, linear_start, slopes
            )
            unknowns, on_target, solved_slopes = aiming.aim(
                self._positions,
                start,
                targets,
                map_slopes,
                rows,
                self.tolerance_mm,
                safe=chief_unknowns,
                max_steps=effort.max_steps,
            )
            # A map can be of another system (an edit that jumped, an undo): a ray its start
            # leaves off target is aimed again from the linear start, so that a map never
            # loses a ray the linear start would have found. Not while dragging (#447): the
            # rays that fail again would use every step twice.
            again = np.flatnonzero(~on_target & np.any(start != linear_start, axis=1))
            if again.size and effort.retry_from_linear_start:
                unknowns[again], on_target[again], solved_slopes[again] = aiming.aim(
                    self._positions,
                    linear_start[again],
                    targets[again],
                    slopes[again],
                    rows[again],
                    self.tolerance_mm,
                    safe=chief_unknowns[again],
                    max_steps=effort.max_steps,
                )
            slopes = solved_slopes
            self.maps = self._fit_maps(rows, targets, unknowns - chief_unknowns, on_target)
            if chiefs_memory is not None:
                for number, fitted in self.maps.items():
                    chiefs_memory.maps.setdefault(number, fitted)
        if aimed.size == len(self.lights):
            self._remember(pupil_x, pupil_y, unknowns, slopes, on_target)
        return self._launched(pupil_x, pupil_y, aimed, rows, unknowns, on_target)

    def _chiefs_on_this_system(self, chiefs_memory: ChiefMemory | None) -> _Chiefs | None:
        """The chief rays of all these fields, as a launch on this very system found them
        (``AimMemory.chief_rays``, through ``chiefs_memory``); None if any is not there."""
        memory = None if chiefs_memory is None else chiefs_memory.memory
        if memory is None:
            return None
        found = []
        for light in self.lights:
            kept = memory.chief_rays.get(_light_key(self.stop, self.beams, light))
            if kept is None or kept[0] is not self.optic:
                return None
            found.append(kept[1])
        signs = found[0].signs
        if any(not np.array_equal(each.signs, signs) for each in found):
            return None
        centres = [each.centre for each in found]
        return _Chiefs(
            np.array([each.chief for each in found]),
            np.array([each.chief_slopes for each in found]),
            np.array([each.slopes for each in found]),
            np.array([each.aimable for each in found]),
            None if any(centre is None for centre in centres) else np.array(centres),
            signs.copy(),
        )

    def _keep_chiefs(
        self, chiefs_memory: ChiefMemory | None, memory: AimMemory | None = None
    ) -> None:
        """Keep the chief rays just found in ``chiefs_memory`` and, by field, in the
        ``AimMemory`` (``memory``, else that of ``chiefs_memory``), with this system."""
        found = _Chiefs(
            self.chiefs.copy(),
            self.chief_slopes.copy(),
            self.slopes.copy(),
            self.aimable.copy(),
            None if self.centres is None else self.centres.copy(),
            self.signs.copy(),
        )
        if chiefs_memory is not None:
            chiefs_memory.found = found
            memory = memory or chiefs_memory.memory
        if memory is None:
            return
        # Only those of this system are of use: the others go, and the systems with them.
        memory.chief_rays = {
            key: kept for key, kept in memory.chief_rays.items() if kept[0] is self.optic
        }
        for number, light in enumerate(self.lights):
            memory.chief_rays[_light_key(self.stop, self.beams, light)] = (
                self.optic,
                _OneChief(
                    found.chiefs[number],
                    found.chief_slopes[number],
                    found.slopes[number],
                    bool(found.aimable[number]),
                    None if found.centres is None else found.centres[number],
                    found.signs,
                ),
            )

    def _known_maps(
        self, chiefs_memory: ChiefMemory | None, maps: dict[int, AimMap] | None
    ) -> dict[int, AimMap]:
        """The aiming maps to start from, by field number: those of ``chiefs_memory`` (fitted on
        this very system), else those its ``AimMemory`` holds for the same fields, else
        ``maps``."""
        known = dict(maps or {})
        if chiefs_memory is None:
            return known
        if chiefs_memory.memory is not None:
            for number, light in enumerate(self.lights):
                key = _light_key(self.stop, self.beams, light)
                if key in chiefs_memory.memory.maps:
                    known[number] = chiefs_memory.memory.maps[key]
        known.update(chiefs_memory.maps)
        return known

    def _fit_maps(
        self, rows: np.ndarray, targets: np.ndarray, offsets: np.ndarray, on_target: np.ndarray
    ) -> dict[int, AimMap]:
        """Each aimed field's map (``aim_maps.fit_map``) of its rays that got to their targets."""
        maps = {}
        for number in np.unique(rows):
            mine = (rows == number) & on_target
            fitted = fit_map(targets[mine], offsets[mine], self.stop.filled_radius_mm)
            if fitted is not None:
                maps[int(number)] = fitted
        return maps

    def _recall_chiefs(self, found: _Chiefs) -> None:
        """Take the chief rays ``find_chiefs`` found for these fields before (copies, as a
        launch keeps them in its solution)."""
        self.chiefs, self.chief_slopes = found.chiefs.copy(), found.chief_slopes.copy()
        self.slopes, self.aimable = found.slopes.copy(), found.aimable.copy()
        self.centres = None if found.centres is None else found.centres.copy()
        self.signs = found.signs.copy()

    def launch_again(self, last: _Solution) -> list[RealRays] | None:
        """As ``launch``, starting from an earlier solution for the same pupil points; None
        if that start loses rays that were aimed then, so that all must be solved afresh."""
        self.tolerance_mm = max(
            WARM_AIM_TOLERANCE * self.stop.filled_radius_mm, MIN_AIM_TOLERANCE_MM
        )
        field_count = len(self.lights)
        fields = np.arange(field_count)
        rows = np.repeat(fields, last.pupil_x.size)
        self.signs = last.signs
        targets = self._targets(last.pupil_x, last.pupil_y, fields)

        # A beam with vergence needs its new chief ray before the others can be placed about
        # it. Otherwise chief rays and the rest are solved together, which saves traces.
        together = not self.beams or all(
            light.vergence_dioptres == 0.0 for light in self.lights if isinstance(light, BeamField)
        )
        if together:
            solved, reached, slopes = aiming.aim(
                self._positions,
                np.vstack([last.chiefs, last.unknowns]),
                np.vstack([np.zeros((field_count, 2)), targets]),
                np.concatenate([last.chief_slopes, last.slopes]),
                np.concatenate([fields, rows]),
                self.tolerance_mm,
                safe=np.vstack([last.chiefs, last.chiefs[rows]]),
            )
            self.chiefs, unknowns = solved[:field_count], solved[field_count:]
            self.chief_slopes, slopes = slopes[:field_count], slopes[field_count:]
            chiefs_reached, on_target = reached[:field_count], reached[field_count:]
        else:
            self.chiefs, chiefs_reached, self.chief_slopes = aiming.aim(
                self._positions,
                last.chiefs,
                np.zeros((field_count, 2)),
                last.chief_slopes,
                fields,
                self.tolerance_mm,
                safe=last.chiefs,
            )
            self.centres = self.chiefs.copy()
            # Each ray where it was about its chief ray, scaled with the stop.
            scale = self.stop.filled_radius_mm / last.radius_mm if last.radius_mm > 0.0 else 1.0
            chiefs = self.chiefs[rows]
            unknowns, on_target, slopes = aiming.aim(
                self._positions,
                chiefs + scale * (last.unknowns - last.chiefs[rows]),
                targets,
                last.slopes,
                rows,
                self.tolerance_mm,
                safe=chiefs,
            )
        # The limits a fresh aiming applies (``find_chiefs``): filling the stop must not need
        # a vast beam or steep rays. Beyond them, aim afresh, which then says so.
        limit = MAX_AIMED_BEAM_RADIUS_MM if self.beams else MAX_AIMED_SLOPE
        spread = np.abs(unknowns - self.chiefs[rows])
        too_far = bool(np.any(spread[on_target] > limit))
        if too_far or not chiefs_reached.all() or np.any(last.on_target & ~on_target):
            self.centres = None
            return None
        if self.beams:
            self.centres = self.chiefs.copy()
        self.aimable = np.ones(field_count, dtype=bool)
        self._remember(last.pupil_x, last.pupil_y, unknowns, slopes, on_target)
        return self._launched(last.pupil_x, last.pupil_y, fields, rows, unknowns, on_target)

    def _targets(self, pupil_x: np.ndarray, pupil_y: np.ndarray, fields: np.ndarray) -> np.ndarray:
        """Where the rays of the fields numbered ``fields`` are to cross the stop (rays x 2, mm):
        each field's, one after another.

        A beam's vignetting factors choose its window of the pupil (``vignetted_pupil``).
        Where the stop is inverted, the pupil points are turned round (``signs``).
        """
        radius_mm = STOP_FILL_FRACTION * self.stop.filled_radius_mm
        signs = self.signs
        targets = []
        for number in fields:
            light = self.lights[number]
            window_x, window_y = (
                vignetted_pupil(light, pupil_x, pupil_y)
                if isinstance(light, BeamField)
                else (pupil_x, pupil_y)
            )
            targets.append(np.column_stack([window_x, window_y]) * signs)
        return radius_mm * np.concatenate(targets) if targets else np.empty((0, 2))

    def _remember(self, pupil_x, pupil_y, unknowns, slopes, on_target) -> None:
        self.solution = _Solution(
            pupil_x=pupil_x.copy(),
            pupil_y=pupil_y.copy(),
            radius_mm=self.stop.filled_radius_mm,  # what the unknowns scale with
            chiefs=self.chiefs,
            chief_slopes=self.chief_slopes,
            unknowns=unknowns,
            slopes=slopes,
            on_target=on_target,
            signs=self.signs,
        )

    def _launched(
        self,
        pupil_x: np.ndarray,
        pupil_y: np.ndarray,
        aimed: np.ndarray,
        rows: np.ndarray,
        unknowns: np.ndarray,
        on_target: np.ndarray,
    ) -> list[RealRays]:
        """Each field's rays: the aimed ones as solved, any other as the field describes."""
        ray_count = pupil_x.size
        launched = []
        for number, light in enumerate(self.lights):
            if not self.aimable[number]:
                launched.append(
                    _launch_as_described(self.state, light, self.optic, pupil_x, pupil_y)
                )
                continue
            first = int(np.searchsorted(aimed, number)) * ray_count
            own = slice(first, first + ray_count)
            rays = self._rays(unknowns[own], rows[own])
            rays.i = np.where(on_target[own], 1.0, 0.0)  # a ray that cannot get there
            launched.append(rays)
        return launched

    def _first_guess(self) -> np.ndarray:
        """Where the search for each field's chief ray starts."""
        if self.beams:
            beams = [light for light in self.lights if isinstance(light, BeamField)]
            return np.array([[beam.offset_x_mm, beam.offset_mm] for beam in beams])
        points = [light for light in self.lights if isinstance(light, ObjectPoint)]
        distance_mm = self.state.first_lens_z() - self.state.source_z
        if distance_mm <= 0.0:
            return np.zeros((len(points), 2))
        # Towards the middle of the first lens.
        return -np.array([[p.height_x_mm, p.height_y_mm] for p in points]) / distance_mm

    def _rays(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> RealRays:
        """The rays with these unknowns; ``rows`` says which field each belongs to. An object
        point's rays can start ``height_shifts`` (n x 2, mm) away from the point. They carry
        their fields' scan angles, so a scanning mirror in front of the stop turns them."""
        rays = self._rays_at_rest(unknowns, rows, height_shifts)
        give_scan_angles(rays, self.state, self.lights, rows)
        return rays

    def _rays_at_rest(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> RealRays:
        """``_rays`` without the scan angles."""
        wavelengths_um = self.wavelengths_um[rows]
        if not self.beams:
            heights = np.array(
                [
                    [light.height_x_mm, light.height_y_mm]
                    for light in self.lights
                    if isinstance(light, ObjectPoint)
                ]
            )[rows]
            if height_shifts is not None:
                heights = heights + height_shifts
            length = np.sqrt(unknowns[:, 0] ** 2 + unknowns[:, 1] ** 2 + 1.0)
            return RealRays(
                x=heights[:, 0],
                y=heights[:, 1],
                z=np.full(rows.size, local_z(self.state, self.optic, self.state.source_z)),
                L=unknowns[:, 0] / length,
                M=unknowns[:, 1] / length,
                N=1.0 / length,
                intensity=np.ones(rows.size),
                wavelength=wavelengths_um,
            )
        beams = [light for light in self.lights if isinstance(light, BeamField)]
        tangent = np.array([_slope_y(beam) for beam in beams])[rows]
        vergence_per_mm = np.array([beam.vergence_dioptres / 1000.0 for beam in beams])[rows]
        centres = unknowns if self.centres is None else self.centres[rows]
        tangent_x = np.array([_slope_x(beam) for beam in beams])[rows]
        slope_x = tangent_x - vergence_per_mm * (unknowns[:, 0] - centres[:, 0])
        slope_y = tangent - vergence_per_mm * (unknowns[:, 1] - centres[:, 1])
        return _rays_through_reference(
            self.state,
            self.optic,
            unknowns[:, 0],
            unknowns[:, 1],
            slope_x,
            slope_y,
            wavelengths_um,
        )

    def _positions(
        self, unknowns: np.ndarray, rows: np.ndarray, height_shifts: np.ndarray | None = None
    ) -> np.ndarray:
        """Where the rays with these unknowns cross the stop surface (n x 2, mm); see ``_rays``
        for ``height_shifts``."""
        rays = self._rays(unknowns, rows, height_shifts)
        surfaces = self.optic.surfaces.surfaces
        if self.stop_is_plane:
            # An off-axis parabola's stop is a disc across the path at P (#406): where the rays
            # cross the plane of its surface, before they meet the face.
            for surface in surfaces[: self.stop.surface_index]:
                surface.trace(rays, record=False)
            surfaces[self.stop.surface_index].geometry.localize(rays)
            along = -np.asarray(rays.z, dtype=float) / np.asarray(rays.N, dtype=float)
            return np.column_stack(
                [
                    np.asarray(rays.x, dtype=float) + along * np.asarray(rays.L, dtype=float),
                    np.asarray(rays.y, dtype=float) + along * np.asarray(rays.M, dtype=float),
                ]
            )
        # Only as far as the stop: the surfaces behind it are not needed.
        for surface in surfaces[: self.stop.surface_index + 1]:
            surface.trace(rays, record=False)
        return np.column_stack([np.asarray(rays.x, dtype=float), np.asarray(rays.y, dtype=float)])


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
        offset_mm=beam.offset_mm + distance_mm * _slope_y(beam),
        offset_x_mm=beam.offset_x_mm + distance_mm * _slope_x(beam),
    )


def join_rays(bundles: list[RealRays]) -> RealRays:
    """One set of rays holding all those of ``bundles``, in order, so one trace does for all.

    A trace costs much the same for a few rays as for hundreds, so tracing the bundles
    together is far faster than one at a time. Each ray keeps its own wavelength.
    """
    names = ("x", "y", "z", "L", "M", "N", "i", "w")
    joined = {name: np.concatenate([getattr(rays, name) for rays in bundles]) for name in names}
    together = RealRays(
        x=joined["x"],
        y=joined["y"],
        z=joined["z"],
        L=joined["L"],
        M=joined["M"],
        N=joined["N"],
        intensity=joined["i"],
        wavelength=joined["w"],
    )
    _join_scan_angles(together, bundles)
    return together


def _join_scan_angles(together: RealRays, bundles: list[RealRays]) -> None:
    """Give the joined rays the scan angles of the bundles (0, at rest, where one has none)."""
    tagged = [getattr(rays, SCAN_ANGLES_ATTRIBUTE, None) or {} for rays in bundles]
    element_ids = sorted({key for angles in tagged for key in angles})
    if not element_ids:
        return
    joined = {
        element_id: np.concatenate(
            [
                angles.get(element_id, np.zeros(np.size(rays.x)))
                for angles, rays in zip(tagged, bundles, strict=True)
            ]
        )
        for element_id in element_ids
    }
    setattr(together, SCAN_ANGLES_ATTRIBUTE, joined)


def trace_rays(optic: Optic, rays: RealRays) -> RealRays:
    """Trace launched rays through the system to the image plane, and return them.

    Optiland keeps the per-surface positions of the most recent trace on its surfaces (read
    by ``analysis._ray_paths``), so read those before tracing anything else.
    """
    optic.surfaces.trace(rays)
    return rays


def trace_reference_rays(optic: Optic, rays: RealRays) -> RealRays:
    """As ``trace_rays``, with the system's obstructions blocking nothing: for chief rays and
    the other rays that are references, not light (``optic_builder.obstructions_seen_through``,
    #374)."""
    with obstructions_seen_through(optic):
        optic.surfaces.trace(rays)
    return rays


def reference_copy(state: OpticalState, rays: RealRays, chosen: np.ndarray) -> RealRays | None:
    """A copy of the chosen rays (indices), with their scan angles, to trace as references
    (``trace_reference_rays``: chief rays, which an obstruction must not stop, #374) beside the
    trace of all of them; None if the design has no obstruction, as their own trace is then
    the same. Take it before ``rays`` are traced."""
    if not obstructions.has_obstructions(state):
        return None
    copied = RealRays(
        *(np.asarray(getattr(rays, name))[chosen] for name in "xyzLMN"),
        intensity=np.asarray(rays.i)[chosen],
        wavelength=np.asarray(rays.w)[chosen],
    )
    angles = getattr(rays, SCAN_ANGLES_ATTRIBUTE, None)
    if angles:
        setattr(
            copied, SCAN_ANGLES_ATTRIBUTE, {key: value[chosen] for key, value in angles.items()}
        )
    return copied
