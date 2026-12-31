"""How well one build of a design performs: the criterion of the tolerance analysis (#252).

A *build* is the design with given errors (``perturbation``), then set up as it would be on
the bench: its compensators adjusted for the best image. ``evaluate_build`` does that and
measures it. The analyses that run many builds (sensitivity, holder spec, Monte Carlo) are in
``tolerance_analyses``.

**Fields.** The design's largest field is swung to a grid of 13 points (``field_grid``): the
axis, half and full field in +x, -x, +y and -y, and the four diagonals at full field. A
build's decentres and tilts break the design's symmetry, so +y alone would not do. Beams are
swung in angle as the sweeps of the window swing them (``fields.swung_to_angle``: about where
they cross the source plane, the filled stop or their pivot, with the vignetting factors of
their angle); a point off the y axis is a beam leaning in its direction, swung to its whole
angle, so a pivot and the vignetting apply in x as in y. Object points are moved across the
object plane (a diagonal point's components each the full angle over sqrt(2)). The grid is traced at each criterion
wavelength (by default, that of the largest field). A build whose source is off (#254) has the
grid's light moved and turned with it (``perturbation.moved_light``). Scan positions of
scanning mirrors part way along the path (#375) take y from the fast scanner's angle and x
from the slow one's. One scanner scans a line, so its grid is the five points along it
(``LINE_POINTS``, #388): tilting the beam in front of it would judge fields it never scans.

**Criterion.** Each field's Strehl ratio comes from RayCrafter's own wavefront
(``wavefront.trace_wavefronts``, the peak of the PSF, ``PupilWave.strehl``), as the window's
"Strehl ratio against field angle" gives it, so the numbers agree. The peak is found on a square
grid of rays over the pupil and then summed over the quadrature points that give the RMS and the
refocus (#275, #530, evaluation #275), or over the grid where the wavefront is too steep for them.
With spider vanes the window has more of those points, and may differ by some 0.004. The
build's score is the worst Strehl ratio over the fields and wavelengths.

**Where it is judged.** At the image plane, or, where the design has a separate evaluation
plane (#245), at that plane, as the window's image-plane analyses are (``evaluated_state``: each
build is cut off at the plane, keeping its misalignments, and the pupil is still set by the
whole build). Then the plane that is refocused below is the evaluation plane, not the image
plane: it is moved along the axis, between the same two elements, for the best image there, and
the rest of the bench is not judged (an error of a lens behind the plane changes nothing,
unless a stop behind it sets the pupil).

**Compensators.** The image plane (or the evaluation plane) is always refocused, to one plane for every field and
wavelength: the one that maximises the worst Strehl ratio. It is found from each field's
wavefront error as a function of the plane's position, which is exact for a plane moved along
the axis (``PupilWave.focus_parabola``, over the same pupil points as the RMS wavefront: the
quadrature's, #275): an error e and the defocus term f give var(t) = var(e + t f), a parabola for
each field. Both terms come from one trace, so they are always over the same points. So the
search is centred on each build's own focus, however far a focal-length error has moved it. The
plane is then traced again where it was put, and moved again while that step is more than
``REFOCUS_TOLERANCE_MM`` (a build near focus needs one move; one far from focus, where a step
overshoots, several). After
``REFOCUS_MOST_STEPS`` the build is marked ``refocus_converged`` False and the analysis says so
in its notes, not leaving a wrong number silent (#281).

A pupil cut by a rim is integrated over points that end at the edge of the light
(``cut_pupil_quadrature``). A decentred beam or lens moves that edge, so it is found anew in every
build (#530). The design and its builds are then integrated alike, and an error that makes a rim
cut a sliver changes the RMS by a sliver; the grid of rays was 1 % short.

Gaps chosen as compensators (shimmed at assembly) are set before that, each to the length that
makes the mean wavefront variance over the fields smallest, with the image plane at the best
common focus for that mean. The mean is a smooth function of the gap, nearly a parabola, so a
few parabolic steps find it (``_set_gap``). That search sums over a coarser grid of rays for every
field, cut or not, which is close enough to find a minimum. A gap is kept at least
``MIN_COMPENSATOR_GAP_MM`` wider than where its facing surfaces would touch, and within
``GAP_SEARCH_SPAN_MM`` of its nominal length.

**Other effects** measured on each build, at the first criterion wavelength: the focal
surface (each field's best focus, at where its chief ray lands; its tilt as a plane fitted to
them, and its peak-to-valley with and without that tilt), where the axis is imaged, the chief
ray's angle there (telecentricity), the image's half height at the full field in y (its
scale), and how far the compensators moved.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace

import numpy as np

from raycrafter.core import analysis, gaps, return_pass, scanners
from raycrafter.core.availability import collects_light, is_line_focus
from raycrafter.core.cut_pupil_quadrature import CUT_SPOKES, with_cut_quadrature
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.evaluation_plane import evaluated_state, evaluation_z
from raycrafter.core.field_sweep import why_no_sweep
from raycrafter.core.fields import chief_ray_angle_deg, source_to_lens_mm, swung_to_angle
from raycrafter.core.perturbation import SOURCE_INDEX, ElementErrors, moved_light, perturbed
from raycrafter.core.pupil_wave import PupilWave
from raycrafter.core.state import (
    ON_PLANE_TOLERANCE_MM,
    AnyField,
    BeamField,
    ObjectPoint,
    OpticalState,
)
from raycrafter.core.wavefront import FINE_PUPIL_SAMPLES, SWEEP_PUPIL_SAMPLES, trace_wavefronts

# The grid of fields, as (x, y) fractions of the largest field angle (``field_grid``).
_DIAGONAL = 1.0 / math.sqrt(2.0)
GRID_POINTS = (
    (0.0, 0.0),
    (0.0, 0.5),
    (0.0, -0.5),
    (0.5, 0.0),
    (-0.5, 0.0),
    (0.0, 1.0),
    (0.0, -1.0),
    (1.0, 0.0),
    (-1.0, 0.0),
    (_DIAGONAL, _DIAGONAL),
    (-_DIAGONAL, _DIAGONAL),
    (_DIAGONAL, -_DIAGONAL),
    (-_DIAGONAL, -_DIAGONAL),
)
AXIS_POINT = 0
# The points along the y line, all a single scanner scans (#388); the axis stays first.
LINE_POINTS = tuple(point for point in GRID_POINTS if point[0] == 0.0)
FULL_PLUS_Y, FULL_MINUS_Y = (0.0, 1.0), (0.0, -1.0)
STREHL_PUPIL_SAMPLES = SWEEP_PUPIL_SAMPLES  # rays across the pupil, as the window's sweep
SEARCH_PUPIL_SAMPLES = 25  # fewer while a gap is searched for: 1 to 2 % on the RMS
REFOCUS_POINTS = 2001  # planes tried between the fields' own best foci
REFOCUS_TOLERANCE_MM = 0.001
# Nor may it cost more Strehl ratio than this: behind an objective of NA 0.67, whose depth of focus
# is 2 um, 1 um costs a quarter (#593)
REFOCUS_STREHL_LOSS = 0.001
# A refocus step is the vertex of a parabola, exact only for a small move: from far out (tens of
# waves) it overshoots, so the steps go on until one is below the tolerance (a build near focus
# stops after the first move, as with a fixed three steps) or this many have been made (#281).
REFOCUS_MOST_STEPS = 12
GAP_SEARCH_SPAN_MM = 2.0  # a shimmed gap is set within this of its nominal length
GAP_SEARCH_STEP_MM = 0.2  # the first steps either side of the gap's present length
GAP_SEARCH_TOLERANCE_MM = 0.001
OBJECT_STEP_DEPTHS, OBJECT_NEAR_DEPTHS = 4.0, 0.05  # of the object's distance (#611)
GAP_SEARCH_MOST_STEPS = 6
TILT_STEPS = 40  # to the best tilt of the plane judged (``_strehl_on_tilted_plane``)
MIN_COMPENSATOR_GAP_MM = 0.1  # a shimmed gap stays this much wider than touching
# Foci spread across their main direction by less than this share of their spread along it lie
# on one line (``_measure_focal_surface``).
LINE_FOCI_SPREAD = 1e-3
# A field with no light, or a wavefront too steep even for the fine grid, scores this.
NO_STREHL = 0.0


@dataclass(frozen=True)
class FieldGrid:
    """The fields a tolerance analysis traces (see the module docstring).

    Attributes
    ----------
    lights : list
        One field for each point of ``points`` at each of ``wavelengths_nm``: all the points
        at the first wavelength, then all at the next.
    points : list of (float, float)
        Each point's x and y field, as fractions of ``max_angle_deg``.
    wavelengths_nm : list of float
        The criterion's wavelengths; the first is the one the other effects are measured at.
    max_angle_deg : float
        The largest field's angle to the axis in front of the first lens.
    field_index : int
        The design field the grid is made from.
    sets_object : bool
        True if the object is brought to its best distance in every build, before the image plane is:
        in a design that magnifies, as anybody focuses a microscope (``magnifies_object``, #611).
    """

    lights: list[AnyField]
    points: list[tuple[float, float]]
    wavelengths_nm: list[float]
    max_angle_deg: float
    field_index: int
    sets_object: bool = False

    def light_number(self, point: int, wavelength: int = 0) -> int:
        """The place in ``lights`` of a point at a wavelength (by their numbers)."""
        return wavelength * len(self.points) + point

    @property
    def is_symmetric(self) -> bool:
        """True if the grid's x and y points match one another (it has a field off the axis,
        so x and y errors are told apart by the fields they spoil)."""
        return len(self.points) == len(GRID_POINTS)


@dataclass
class BuildResult:
    """How one build performs once its compensators are set (see the module docstring).

    Attributes
    ----------
    strehl : numpy.ndarray
        The Strehl ratio of each field of the grid (``FieldGrid.lights``); NO_STREHL where no
        light gets through or the wavefront is too steep to compute one.
    rms_waves : numpy.ndarray
        The RMS wavefront error of each, in waves.
    vignetted : bool
        True if some field loses light to a rim or aperture.
    image_z_mm : float
        Where the plane judged (the image plane, or a separate evaluation plane) was put (z,
        mm).
    refocus_mm : float
        How far it was moved to get there, from where the build put it: the gap and thickness
        errors in front of the plane, and a shimmed gap there, carry the lens behind it and the
        plane with it (``perturbed``), so this is the change of its distance from the lens
        behind it (from the last lens, for the image plane): the focus travel.
    refocus_converged : bool
        False if the plane was still being moved by more than ``REFOCUS_TOLERANCE_MM`` after
        ``REFOCUS_MOST_STEPS`` steps (a plane far from any focus, #281), or could not go where
        the step asked: the build's numbers are then not at its best focus.
    object_change_mm : float
        How much further from the first lens the object was put (``FieldGrid.sets_object``), mm.
    gap_changes_mm : list of float
        How much each compensator gap was changed by (mm), in the order given.
    gaps_at_limit : list of bool
        For each, True if it was put at the end of the range it may be set in (``_set_gap``): the
        change is then that limit, not the best length.
    focal_tilt_mrad : float
        The tilt of the plane fitted to the fields' best foci.
    focal_pv_um, focal_flatness_um : float
        The peak-to-valley of those foci, and of what is left of them once the tilt is taken
        away.
    axis_image_um : (float, float)
        Where the chief ray on the axis lands (x, y), from the axis.
    axis_angle_deg : float
        The angle of that chief ray to the axis.
    half_field_mm : float
        Half the distance between the images of the full field in +y and -y (with scanners,
        the ends of the fast scanner's scan, in whichever direction it scans).
    tilted_plane_strehl : float
        The lowest Strehl ratio over the fields with the plane judged tilted to fit the build (as
        well as refocused): what is lost beyond it is blur, and what is won by it was the tilt of
        the focal plane (#642). NaN unless ``evaluate_build`` is asked for it
        (``with_tilted_plane``), as it takes 10 to 35 % longer.
    through : numpy.ndarray
        The share of each field's light that no rim or aperture stops (0 to 1; #611).
    """

    strehl: np.ndarray
    rms_waves: np.ndarray
    vignetted: bool
    image_z_mm: float
    gap_changes_mm: list[float] = field(default_factory=list)
    gaps_at_limit: list[bool] = field(default_factory=list)
    refocus_mm: float = 0.0
    refocus_converged: bool = True
    object_change_mm: float = 0.0
    focal_tilt_mrad: float = float("nan")
    focal_pv_um: float = float("nan")
    focal_flatness_um: float = float("nan")
    axis_image_um: tuple[float, float] = (float("nan"), float("nan"))
    axis_angle_deg: float = float("nan")
    half_field_mm: float = float("nan")
    tilted_plane_strehl: float = float("nan")
    through: np.ndarray = field(default_factory=lambda: np.empty(0))

    @property
    def worst_strehl(self) -> float:
        """The lowest Strehl ratio over the fields and wavelengths."""
        return float(np.min(self.strehl))

    @property
    def worst_through(self) -> float:
        """The smallest share of its light that a field gets past the rims (``through``)."""
        return float(np.min(self.through)) if self.through.size else float("nan")

    def to_dict(self, grid: FieldGrid) -> dict:
        """The result in plain numbers, for scripts and agents."""
        unconverged = {} if self.refocus_converged else {"refocus_converged": False}
        return {
            "worst_strehl": self.worst_strehl,
            "worst_strehl_on_tilted_plane": (
                None if math.isnan(self.tilted_plane_strehl) else self.tilted_plane_strehl
            ),
            "fields": [
                {
                    "x_field": grid.points[number % len(grid.points)][0],
                    "y_field": grid.points[number % len(grid.points)][1],
                    "wavelength_nm": grid.wavelengths_nm[number // len(grid.points)],
                    "strehl": float(self.strehl[number]),
                    "rms_wavefront_waves": float(self.rms_waves[number]),
                    "light_through": float(self.through[number]),
                }
                for number in range(len(grid.lights))
            ],
            "vignetted": self.vignetted,
            "worst_light_through": self.worst_through,
            "image_z_mm": self.image_z_mm,
            "refocus_mm": self.refocus_mm,
            "object_change_mm": self.object_change_mm,
            **unconverged,
            "gap_changes_mm": list(self.gap_changes_mm),
            "focal_tilt_mrad": self.focal_tilt_mrad,
            "focal_pv_um": self.focal_pv_um,
            "focal_flatness_um": self.focal_flatness_um,
            "axis_image_um": list(self.axis_image_um),
            "axis_angle_deg": self.axis_angle_deg,
            "half_field_mm": self.half_field_mm,
        }


def field_grid(
    state: OpticalState, wavelengths_nm: list[float] | None = None, along_y: bool = False
) -> FieldGrid:
    """The fields of a tolerance analysis (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The design.
    wavelengths_nm : list of float, optional
        The criterion's wavelengths; by default the largest field's own.
    along_y : bool
        True to judge along y only (``LINE_POINTS``), as one scan mirror sweeps the light, where the
        bench has none: a relay of off-axis parabolas is not the same in every direction (#631).

    Raises
    ------
    ValueError
        With the reason, if the design cannot be toleranced: no lens, an object on the first
        lens, or an output with no image (collimated).
    """
    reason = tolerancing_unavailable_reason(state)
    if reason:
        raise ValueError(reason)
    state = evaluated_state(state)  # judged at the evaluation plane, if it is separate
    field_index, max_angle_deg = _largest_field(state)
    largest = state.fields[field_index]
    if max_angle_deg == 0.0:
        points = [GRID_POINTS[AXIS_POINT]]
    elif along_y or (
        len(scanners.scanning_mirrors(state)) == 1 and scanners.is_scanned(state, largest)
    ):
        points = list(LINE_POINTS)
    else:
        points = list(GRID_POINTS)
    wavelengths = list(wavelengths_nm or [largest.wavelength_nm])
    lights = [
        _grid_light(state, replace(largest, wavelength_nm=wavelength), point, max_angle_deg)
        for wavelength in wavelengths
        for point in points
    ]
    grid = FieldGrid(
        lights, points, wavelengths, max_angle_deg, field_index, magnifies_object(state)
    )
    (axis_wave,) = trace_wavefronts(state, [lights[0]], SEARCH_PUPIL_SAMPLES)
    if axis_wave.unavailable_reason:
        raise ValueError(f"No tolerance analysis: on the axis, {axis_wave.unavailable_reason}")
    if axis_wave.is_collimated and not axis_wave.has_image:
        raise ValueError(
            "No tolerance analysis: the output is collimated, so there is no image to keep sharp"
        )
    return grid


def magnifies_object(state: OpticalState) -> bool:
    """True if a design images an object larger than it is, so that a small move of the object does what
    only a long one of the image plane would, and does it without the aberrations of a wrong
    conjugate."""
    if not state.has_finite_object or state.light_guide is not None:
        return False
    summary = analysis.trace_fast(state).summary
    if summary is None or summary.magnification is None:
        return False
    return 1.0 < abs(summary.magnification) < math.inf


def _largest_field(evaluated: OpticalState) -> tuple[int, float]:
    """The index of the field furthest off the axis, and its angle (degrees), in a design cut
    off at its evaluation plane (``evaluated_state``)."""
    angles = [abs(chief_ray_angle_deg(evaluated, light)) for light in evaluated.fields]
    field_index = int(np.argmax(angles))
    return field_index, angles[field_index]


def default_wavelength_nm(state: OpticalState) -> float:
    """The wavelength builds are judged at unless the tolerance set names others: that of the
    field furthest off the axis."""
    evaluated = evaluated_state(state)
    return evaluated.fields[_largest_field(evaluated)[0]].wavelength_nm


def tolerancing_unavailable_reason(state: OpticalState) -> str:
    """Why a design cannot be toleranced, from the design alone ("" if it may be)."""
    if not state.focusing_elements:
        return "No tolerance analysis: there is no lens on the bench"
    if collects_light(state):
        return (
            "This design collects light, so how sharp it is says nothing about it. Tolerance "
            "analysis… in the window's Analyse menu shows its light in simulated builds."
        )
    reason = why_no_sweep(state)
    if reason:
        return f"No tolerance analysis: {reason.lower()}, so it cannot be swung to the field grid"
    if has_cylinders(state):
        evaluated = evaluated_state(state)
        if is_line_focus(evaluated, analysis.trace_spot(evaluated)):
            return (
                "This design focuses to a line, and the tolerance analysis judges how sharp a "
                "point is"
            )
    return ""


def _grid_light(
    state: OpticalState, light: AnyField, point: tuple[float, float], max_angle_deg: float
) -> AnyField:
    """The field swung to one point of the grid (see the module docstring)."""
    angle_x_deg, angle_y_deg = point[0] * max_angle_deg, point[1] * max_angle_deg
    on_axis = swung_to_angle(state, _straight(light), 0.0)
    if scanners.is_scanned(state, on_axis):
        # Scan positions (#375): y is the fast scanner's angle, x the slow one's (one scanner
        # has no x points, ``field_grid``).
        swung = scanners.with_swept_angle(state, on_axis, angle_y_deg)
        if scanners.slow_number(state) is not None:
            return scanners.with_slow_angle(state, swung, angle_x_deg)
        if angle_x_deg != 0.0:
            raise ValueError("One scanning mirror scans no field in x")
        return swung
    if isinstance(on_axis, BeamField):
        if point[0] == 0.0:  # along y: swung as the window's sweeps swing it
            return swung_to_angle(state, on_axis, angle_y_deg)
        # Leaning along the point's direction, then swung to its whole angle, so that a pivot
        # and the vignetting factors apply in x as they do in y.
        leaning = replace(on_axis, angle_x_deg=float(point[0]), angle_deg=float(point[1]))
        return swung_to_angle(state, leaning, float(np.hypot(*point)) * max_angle_deg)
    swung = swung_to_angle(state, on_axis, angle_y_deg)
    assert isinstance(swung, ObjectPoint)  # what is not a beam
    height_x_mm = -source_to_lens_mm(state) * float(np.tan(np.radians(angle_x_deg)))
    return replace(swung, height_x_mm=height_x_mm)


def _straight(light: AnyField) -> AnyField:
    """A field that leans in y only, as ``swung_to_angle`` swings it along y."""
    if isinstance(light, BeamField):
        return replace(light, angle_x_deg=0.0, offset_x_mm=0.0)
    return replace(light, height_x_mm=0.0)


def evaluate_build(
    state: OpticalState,
    grid: FieldGrid,
    errors: Mapping[int, ElementErrors],
    compensator_gaps: list[int] = (),  # type: ignore[assignment]
    with_tilted_plane: bool = False,
) -> BuildResult:
    """One build: the design with ``errors`` (by element index), its compensator gaps
    shimmed and its image plane refocused, then measured (see the module docstring).

    Parameters
    ----------
    state : OpticalState
        The design.
    grid : FieldGrid
        Its fields (``field_grid``).
    errors : mapping of int to ElementErrors
        The build's errors, by element index, and the source's under
        ``perturbation.SOURCE_INDEX`` (its decentre and tilt move the grid's light).
    compensator_gaps : list of int
        Element indices of the gaps to shim; empty to refocus only.
    with_tilted_plane : bool
        Work out ``BuildResult.tilted_plane_strehl`` too.
    """
    errors = dict(errors)
    source_errors = errors.get(SOURCE_INDEX)
    if source_errors is not None and not source_errors.is_zero:
        grid = replace(grid, lights=[moved_light(light, source_errors) for light in grid.lights])
    gap_changes = [0.0] * len(compensator_gaps)
    gaps_at_limit = [False] * len(compensator_gaps)
    if compensator_gaps:
        for _round in range(2 if len(compensator_gaps) > 1 else 1):
            for number, gap_index in enumerate(compensator_gaps):
                change, gaps_at_limit[number] = _set_gap(state, grid, errors, gap_index)
                errors[gap_index] = errors.get(gap_index, ElementErrors()).plus(
                    ElementErrors(gap_mm=change)
                )
                gap_changes[number] += change
    object_mm = 0.0
    if grid.sets_object:
        object_mm, _at_limit = _set_gap(state, grid, errors, SOURCE_INDEX)
        errors[SOURCE_INDEX] = errors.get(SOURCE_INDEX, ElementErrors()).plus(
            ElementErrors(gap_mm=object_mm)
        )
    build = perturbed(state, errors)
    unfocused_z_mm = _plane_z_mm(build)  # where the build's plane is before it is refocused
    waves = judged_waves(evaluated_state(build), grid.lights, STREHL_PUPIL_SAMPLES)
    converged = False
    for _step in range(REFOCUS_MOST_STEPS + 1):
        shift_mm = _best_common_focus(waves)
        near_mm = _refocus_tolerance_mm(waves, shift_mm) if math.isfinite(shift_mm) else 0.0
        if not math.isfinite(shift_mm) or abs(shift_mm) < near_mm:
            converged = True  # (no light: nothing to refocus, as before)
            break
        if _step == REFOCUS_MOST_STEPS:
            break  # still moving after the most steps
        moved = _plane_moved(build, shift_mm)
        if abs(_plane_z_mm(moved) - _plane_z_mm(build)) < 0.5 * near_mm:
            break  # the plane cannot go where the step asks (an evaluation plane at its limit)
        build = moved
        waves = judged_waves(evaluated_state(build), grid.lights, STREHL_PUPIL_SAMPLES, waves)
    result = _measured(evaluated_state(build), grid, waves, gap_changes, with_tilted_plane)
    result.gaps_at_limit = gaps_at_limit
    result.object_change_mm = object_mm
    result.refocus_converged = converged
    result.refocus_mm = _plane_z_mm(build) - unfocused_z_mm
    return result


def judged_waves(
    build: OpticalState,
    lights: list[AnyField],
    samples_across: int,
    earlier: list[PupilWave] | None = None,
) -> list[PupilWave]:
    """The fields' waves, with the points their RMS wavefront, best focus and Strehl ratio are
    integrated over: those of an uncut pupil, or for a pupil that a rim cuts, points that follow the edge of the
    light in this build (#530; some 10 ms for each field cut, nothing for the others).
    ``earlier``: the waves of this build before its plane was moved, whose points are kept."""
    waves = trace_wavefronts(build, lights, samples_across, quadrature=True)
    return with_cut_quadrature(build, lights, waves, earlier, vaned_spokes=CUT_SPOKES)


def _plane_z_mm(build: OpticalState) -> float:
    """z (mm) of the plane a build is judged at: its separate evaluation plane, else its image
    plane."""
    z_mm = evaluation_z(build)
    return build.image_z if z_mm is None else z_mm


def _plane_moved(build: OpticalState, shift_mm: float) -> OpticalState:
    """The build with the plane it is judged at moved ``shift_mm`` along the axis: its
    evaluation plane, where that is separate (it stays in the gap it is in, between the same
    two elements), else its image plane."""
    z_mm = evaluation_z(build)
    if z_mm is None:
        return replace(build, image_z=build.image_z + shift_mm)
    in_front = [e.back_z for e in build.elements if e.back_z <= z_mm + ON_PLANE_TOLERANCE_MM]
    behind = [e.z for e in build.elements if e.back_z > z_mm + ON_PLANE_TOLERANCE_MM]
    new_z_mm = min(
        max(z_mm + shift_mm, max(in_front, default=-math.inf)), min(behind, default=math.inf)
    )
    return replace(build, evaluation_z=new_z_mm)


def _set_gap(
    state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors], gap_index: int
) -> tuple[float, bool]:
    """The change of one gap (mm) that makes the mean wavefront variance over the fields
    smallest, the image plane at its best for each (see the module docstring), and whether that
    is an end of the range the gap may be set in. ``SOURCE_INDEX``: the object's distance, for the best
    image where the image plane is: with both free, one makes up for the other over a long way."""
    if gap_index == SOURCE_INDEX:
        lowest, highest = object_travel_mm(state, errors)
        step_mm, near_mm = object_steps_mm(grid)
    else:
        present = perturbed(state, errors)
        front, back = present.elements[gap_index], present.elements[gap_index + 1]
        gap_mm = back.z - front.back_z
        nominal_mm = state.elements[gap_index + 1].z - state.elements[gap_index].back_z
        shortest_mm = max(
            gaps.touching_gap_mm(front, back) + MIN_COMPENSATOR_GAP_MM,
            # Shortening the gap in front of a return pass brings what is behind closer to it (#588)
            return_pass.shortest_gap_mm(present, gap_index),
        )
        lowest = max(shortest_mm, nominal_mm - GAP_SEARCH_SPAN_MM) - gap_mm
        highest = nominal_mm + GAP_SEARCH_SPAN_MM - gap_mm
        step_mm, near_mm = GAP_SEARCH_STEP_MM, GAP_SEARCH_TOLERANCE_MM
    lowest = min(lowest, 0.0)  # a build already closer than allowed is left as it is

    def merit(change_mm: float) -> float:
        waves = trace_wavefronts(
            evaluated_state(perturbed(state, with_gap_changed(errors, gap_index, change_mm))),
            grid.lights,
            SEARCH_PUPIL_SAMPLES,
        )
        if gap_index == SOURCE_INDEX:
            return _mean_variance_here(waves)
        return _mean_variance_at_best_focus(waves)

    best = best_change_mm(merit, lowest, highest, step_mm, near_mm)
    return best, min(best - lowest, highest - best) < near_mm


def with_gap_changed(
    errors: Mapping[int, ElementErrors], gap_index: int, change_mm: float
) -> dict[int, ElementErrors]:
    """A build's errors with one gap (or the object's distance) longer by ``change_mm``."""
    changed = dict(errors)
    changed[gap_index] = changed.get(gap_index, ElementErrors()).plus(
        ElementErrors(gap_mm=change_mm)
    )
    return changed


def object_travel_mm(
    state: OpticalState, errors: Mapping[int, ElementErrors]
) -> tuple[float, float]:
    """How far the object may be moved in a build: towards the first lens (negative) and away."""
    nominal_mm = state.elements[0].z - state.source_z
    off_mm = errors.get(SOURCE_INDEX, ElementErrors()).gap_mm
    nearest_mm = max(MIN_COMPENSATOR_GAP_MM, nominal_mm - GAP_SEARCH_SPAN_MM)
    return min(nearest_mm - nominal_mm - off_mm, 0.0), GAP_SEARCH_SPAN_MM - off_mm


def object_steps_mm(grid: FieldGrid) -> tuple[float, float]:
    """The first step of the search for the object's best distance, and how near it is to come: a few
    depths of focus of its light, and a twentieth of one."""
    light = grid.lights[0]
    assert isinstance(light, ObjectPoint)
    depth_mm = light.wavelength_um * 1e-3 / max(light.numerical_aperture, 1e-3) ** 2
    return min(OBJECT_STEP_DEPTHS * depth_mm, GAP_SEARCH_STEP_MM), min(
        OBJECT_NEAR_DEPTHS * depth_mm, GAP_SEARCH_TOLERANCE_MM
    )


def best_change_mm(
    merit: Callable[[float], float], lowest: float, highest: float, step_mm: float, near_mm: float
) -> float:
    """Where ``merit`` is smallest between two limits: three tries around 0, then the vertex of the
    parabola through the three nearest the best so far, until it moves by less than ``near_mm``."""
    tried: dict[float, float] = {}

    def look(change_mm: float) -> None:
        change_mm = float(np.clip(change_mm, lowest, highest))
        if change_mm not in tried:
            tried[change_mm] = merit(change_mm)

    for change in (0.0, -step_mm, step_mm):
        look(change)
    best = min(tried, key=lambda change: tried[change])
    for _step in range(GAP_SEARCH_MOST_STEPS):
        nearest = sorted(sorted(tried, key=lambda change: abs(change - best))[:3])
        vertex = _parabola_vertex(nearest, [tried[change] for change in nearest])
        if vertex is None:  # the lowest is at an end of the three: step on beyond it
            spacing = 2.0 * (nearest[-1] - nearest[0])
            vertex = best - spacing if best == nearest[0] else best + spacing
        vertex = float(np.clip(vertex, lowest, highest))
        if abs(vertex - best) < near_mm or vertex in tried:
            break
        look(vertex)
        best = min(tried, key=lambda change: tried[change])
    return best


def _parabola_vertex(xs: list[float], ys: list[float]) -> float | None:
    """Where the parabola through three points is lowest; None if it opens downwards or the
    points are fewer or in line."""
    if len(xs) < 3:
        return None
    a, b, _c = np.polyfit(xs, ys, 2)
    if not a > 0.0:
        return None
    return float(-b / (2.0 * a))


def _lit(waves: list[PupilWave]) -> list[PupilWave]:
    """The waves with light (and enough rays for a fit)."""
    return [wave for wave in waves if not wave.unavailable_reason and wave.phase_mm.size > 3]


def _mean_variance_at_best_focus(waves: list[PupilWave]) -> float:
    """The mean wavefront variance over the fields with the image plane where that mean is
    smallest; infinite if a field has no light."""
    if len(_lit(waves)) < len(waves):
        return float("inf")
    a, b, c = np.sum([wave.focus_parabola() for wave in waves], axis=0)
    return float((a - b * b / c) / len(waves)) if c > 0.0 else float(a / len(waves))


def _mean_variance_here(waves: list[PupilWave]) -> float:
    """The mean wavefront variance over the fields with the image plane where it is; infinite if a
    field has no light."""
    if len(_lit(waves)) < len(waves):
        return float("inf")
    return float(np.mean([wave.focus_parabola()[0] for wave in waves]))


def _refocus_tolerance_mm(waves: list[PupilWave], shift_mm: float) -> float:
    """How near its best place, ``shift_mm`` from here, the image plane has to be:
    ``REFOCUS_TOLERANCE_MM``, or for fast light less, so that no field's Strehl ratio is off by more
    than ``REFOCUS_STREHL_LOSS`` for it. The place is a compromise: a field that is not at its own
    best there changes in proportion to the distance."""
    allowed = REFOCUS_STREHL_LOSS / (2.0 * math.pi) ** 2  # of the variance (Marechal)
    nearest_mm = REFOCUS_TOLERANCE_MM
    for wave in _lit(waves):
        _a, b, c = wave.focus_parabola()
        if c > 0.0:
            slope = abs(b + c * shift_mm)
            nearest_mm = min(nearest_mm, (math.sqrt(slope**2 + c * allowed) - slope) / c)
    return nearest_mm


def _best_common_focus(waves: list[PupilWave]) -> float:
    """How far to move the image plane (mm) for the best worst Strehl ratio of the fields,
    estimated from their wavefront errors as ``exp(-(2 pi rms)^2)`` (Marechal): the plane
    with the smallest largest variance. NaN if no field has light."""
    parabolas = np.array([wave.focus_parabola() for wave in _lit(waves)])
    if not parabolas.size:
        return float("nan")
    a, b, c = parabolas.T
    own_best = np.where(c > 0.0, -b / np.where(c > 0.0, c, 1.0), 0.0)
    # The worst field's variance is lowest between the fields' own best foci.
    low, high = float(own_best.min()), float(own_best.max())
    if not high > low:
        return low
    shifts = np.linspace(low, high, REFOCUS_POINTS)
    variance = a[:, None] + 2.0 * b[:, None] * shifts + c[:, None] * shifts**2
    return float(shifts[np.argmin(variance.max(axis=0))])


def _measured(
    build: OpticalState,
    grid: FieldGrid,
    waves: list[PupilWave],
    gap_changes: list[float],
    with_tilted_plane: bool = False,
) -> BuildResult:
    """The result of a build whose image plane is set, from its waves there."""
    strehl = np.full(len(waves), NO_STREHL)
    rms = np.full(len(waves), np.nan)
    too_steep = [
        number
        for number, wave in enumerate(waves)
        if not wave.unavailable_reason and not wave.is_resolved
    ]
    if too_steep:
        finer = judged_waves(
            build,
            [grid.lights[n] for n in too_steep],
            FINE_PUPIL_SAMPLES,
            [waves[n] for n in too_steep],
        )
        for number, wave in zip(too_steep, finer, strict=True):
            waves[number] = wave
    for number, wave in enumerate(waves):
        if wave.unavailable_reason:
            continue
        rms[number] = wave.rms_waves
        if wave.is_resolved:
            strehl[number] = wave.strehl(over_quadrature=True)[0]
    result = BuildResult(
        strehl=strehl,
        rms_waves=rms,
        vignetted=any(wave.some_rays_cut or wave.unavailable_reason for wave in waves),
        image_z_mm=build.image_z,
        gap_changes_mm=list(gap_changes),
        through=np.array(
            [0.0 if wave.unavailable_reason else wave.fraction_through for wave in waves]
        ),
    )
    if with_tilted_plane:
        result.tilted_plane_strehl = _strehl_on_tilted_plane(waves, result.worst_strehl)
    first = waves[: len(grid.points)]  # at the first wavelength
    _measure_focal_surface(result, build, first)
    axis = first[AXIS_POINT]
    if not axis.unavailable_reason:
        result.axis_image_um = (axis.chief_point_mm[0] * 1e3, axis.chief_point_mm[1] * 1e3)
        result.axis_angle_deg = _chief_angle_deg(axis)
    if FULL_PLUS_Y in grid.points and FULL_MINUS_Y in grid.points:
        plus = first[grid.points.index(FULL_PLUS_Y)]
        minus = first[grid.points.index(FULL_MINUS_Y)]
        # The distance, not its y part: a scanner's "y" points are along its scan, which may
        # be in x (#388).
        result.half_field_mm = 0.5 * float(
            np.hypot(*np.subtract(plus.chief_point_mm, minus.chief_point_mm))
        )
    return result


def _strehl_on_tilted_plane(waves: list[PupilWave], on_flat_plane: float) -> float:
    """The lowest Strehl ratio with the plane judged also tilted, as is best for the worst field:
    never less than ``on_flat_plane``, which is what it is where a field has no light or is not
    resolved.

    The largest of the fields' variances (``PupilWave.focus_parabola``, each a parabola in where the
    plane is at that field) is made smallest by Lawson's method: a weighted least-squares plane, the
    weight of each field then multiplied by its variance, again and again."""
    if len(waves) < 3 or any(w.unavailable_reason or not w.is_resolved for w in waves):
        return on_flat_plane
    a, b, c = np.array([wave.focus_parabola() for wave in waves]).T
    if not np.all(c > 0.0):
        return on_flat_plane
    places = np.array([wave.chief_point_mm for wave in waves])
    places = places - places.mean(axis=0)
    basis = np.column_stack([np.ones(len(waves)), places / max(np.abs(places).max(), 1e-9)])
    weights = np.full(len(waves), 1.0 / len(waves))
    lowest, shifts = math.inf, np.zeros(len(waves))
    for _step in range(TILT_STEPS):
        root = np.sqrt(weights * c)
        plane = np.linalg.lstsq(basis * root[:, None], -b / c * root, rcond=None)[0]
        tried = basis @ plane
        variance = np.maximum(a + 2.0 * b * tried + c * tried**2, 0.0)
        if variance.max() < lowest:
            lowest, shifts = float(variance.max()), tried
        weights = weights * variance
        if not weights.sum() > 0.0:
            break
        weights = weights / weights.sum()
    strehls = [
        wave.refocused(float(shift)).strehl(over_quadrature=True)[0]
        for wave, shift in zip(waves, shifts, strict=True)
    ]
    return max(on_flat_plane, float(min(strehls)))


def _measure_focal_surface(
    result: BuildResult, build: OpticalState, waves: list[PupilWave]
) -> None:
    """The tilt and peak-to-valley of the fields' best foci (see the module docstring)."""
    points = []
    for wave in _lit(waves):
        a, b, c = wave.focus_parabola()
        if c > 0.0:
            x_mm, y_mm = wave.chief_point_mm
            points.append((x_mm, y_mm, build.image_z - b / c))
    if len(points) < 3:
        return
    foci = np.array(points)
    across = foci[:, :2] - foci[:, :2].mean(axis=0)
    spread = np.linalg.svd(across, compute_uv=False)
    if spread[1] <= LINE_FOCI_SPREAD * spread[0]:
        # The fields lie on one line (one scanner's scan, #388): a plane through them would
        # take its tilt across the line from noise, so the tilt is along the line only.
        along = np.linalg.svd(across)[2][0]
        basis = np.column_stack([np.ones(len(foci)), across @ along])
        line = np.linalg.lstsq(basis, foci[:, 2], rcond=None)[0]
        left = foci[:, 2] - basis @ line
        result.focal_tilt_mrad = float(abs(line[1]) * 1e3)
        result.focal_pv_um = float(np.ptp(foci[:, 2]) * 1e3)
        result.focal_flatness_um = float(np.ptp(left) * 1e3)
        return
    basis = np.column_stack([np.ones(len(foci)), foci[:, 0], foci[:, 1]])
    plane = np.linalg.lstsq(basis, foci[:, 2], rcond=None)[0]
    left = foci[:, 2] - basis @ plane
    result.focal_tilt_mrad = float(np.hypot(plane[1], plane[2]) * 1e3)
    result.focal_pv_um = float(np.ptp(foci[:, 2]) * 1e3)
    result.focal_flatness_um = float(np.ptp(left) * 1e3)


def _chief_angle_deg(wave: PupilWave) -> float:
    """The angle to the axis (degrees) of the ray through the middle of the pupil; NaN if it
    is blocked or not on the grid."""
    middle = (wave.pupil_x == 0.0) & (wave.pupil_y == 0.0)
    if not middle.any():
        return float("nan")
    sine = math.hypot(float(wave.cosine_l[middle][0]), float(wave.cosine_m[middle][0]))
    return math.degrees(math.asin(min(1.0, sine / wave.image_index)))
