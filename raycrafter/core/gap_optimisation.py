"""Optimising one air gap for a goal: collimate the light, or focus on the image plane (#38).

Finding the right spacing by eye is slow: e.g. an f = 100 mm lens then an f = 50 mm lens as
a beam reducer collimates only at one gap. ``optimise_gap`` finds that gap with real rays
across the selected field's beam (not paraxial focal lengths), so it allows for aberrations,
the beam's own width, angle, vergence and offset, and rays clipped by lens rims. It works on
a copy of the bench and does not change it; ``apply_gap`` sets the gap it found. It has no
Qt code, and runs only on request (never while something is dragged).

The goals
---------
- **collimate**: the rays leaving a chosen lens are parallel. By default that is the last
  lens (the system's output); any lens behind the gap can be chosen instead (#66), e.g. to
  set the first lens so that collimated light leaves it before the next one is adjusted.
  Lenses behind the chosen one then play no part. The merit is the RMS angle of the rays to
  their mean direction, in microradians. The lenses behind the gap move together with the
  image plane, as when a gap is typed. If this collimates the system's output and the
  source plane stands in front of the first lens, the image plane then goes to the image of
  the source plane (#57; in a 4f system, the back focal plane of the second lens), or with
  beams at one angle only to just behind the last element (see ``focusing``).
- **focus**: the smallest RMS spot on the image plane, which stays where it is (autofocus
  already covers moving the image plane instead). The merit is the RMS spot radius, in
  micrometres. The lenses behind the gap move; the image plane does not.

Guard rails
-----------
The gap is kept within what is physically possible: the facing surfaces may not touch, the
first lens keeps its distance from the start of the axis, and for "focus" the last lens
stays in front of the image plane. A gap at which fewer rays get through than at the best
gap in the search is never chosen, so a solution cannot gain by clipping rays. The result
says when the best gap is at one end of the allowed range (there is then probably no true
solution within it).

Where something cuts the beam down so far that few of the trial rays get through, each trial
is measured with the rays fitted to that part of the beam, as a spot is (``pupil_fit``, #193),
and gaps are compared by the share of the light that gets through, to within
FITTED_LIGHT_TOLERANCE.

The search scans the allowed range coarsely, then refines around the best point, so it does
not stop in a local minimum. The Optiland system is built once per search; each trial only
changes the thicknesses the gap sets (see ``_GapTrials``).

Several gaps at once, with targets, are ``gap_search``'s (#593). It uses the rules here: which gaps
can be optimised, their limits, how a gap is set, and how the light is measured.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass, replace
from typing import NamedTuple

import numpy as np
from optiland.optic import Optic
from optiland.rays import RealRays
from scipy.optimize import minimize_scalar

from raycrafter.core import (
    assemblies,
    collimation,
    focusing,
    gaps,
    optic_builder,
    phantom_settings,
    placement,
    return_pass,
    return_pass_edits,
)
from raycrafter.core.analysis import transmitted
from raycrafter.core.beam_profile import weighted_mean
from raycrafter.core.fields import has_one_beam_angle
from raycrafter.core.plate_tilt import turn_tilted_plates
from raycrafter.core.pupil_fit import trace_fitted
from raycrafter.core.ray_launch import (
    launch_rays,
    trace_rays,
)
from raycrafter.core.spot_pupil import SpotPupil, spot_pupil
from raycrafter.core.spots import MIN_SPOT_RAYS
from raycrafter.core.state import AnyElement, AnyField, ObjectPoint, OpticalState, PlacedLens

COLLIMATE = "collimate"
FOCUS = "focus"
GOALS = (COLLIMATE, FOCUS)
MERIT_UNITS = {COLLIMATE: "µrad", FOCUS: "µm"}  # what each goal's merit is measured in

MAX_GAP_MM = 1000.0  # "collimate" looks for gaps up to this long
COARSE_STEPS = 41  # trial gaps in the first scan across the allowed range
GAP_TOLERANCE_MM = 1e-3  # the refined gap is found to about this precision
# A tissue phantom's rays fill the objective anew at each gap: the search is repeated until their NA
# agrees to this share with that of the gap found, but at most so many times.
SAME_EMITTER_NA = 5e-3
MOST_EMITTER_PASSES = 12
# The share of light through a heavily cut beam is found by probing, which is only this exact.
FITTED_LIGHT_TOLERANCE = 0.1
# The merit of a gap that loses light, so that it is never chosen: far above any real merit, but
# finite, as Brent's method (the refinement) works out parabolas through the merits it is given
# and an infinite one makes them NaN ("invalid value encountered", #302).
LOST_LIGHT_MERIT = 1e12
AT_BOUND_TOLERANCE_MM = 0.01  # a best gap this close to a limit counts as at that limit
MEASUREMENT_IMAGE_GAP_MM = 10.0  # "collimate" traces to a plane this far behind the lens

# Flipping a lens next to the gap is suggested (#56) only if it is clearly better: the merit
# at most this fraction of the unflipped one, and better by at least this much.
FLIP_BETTER_FRACTION = 0.5
FLIP_MINIMUM_GAIN = {COLLIMATE: 5.0, FOCUS: 1.0}  # µrad, µm


@dataclass(frozen=True)
class GapOptimisation:
    """The result of ``optimise_gap``: the best gap found, and how good it is.

    Attributes
    ----------
    element_index : int
        The element in front of the gap, or ``gaps.SOURCE_GAP_INDEX`` for the gap from the
        source plane.
    goal : str
        COLLIMATE or FOCUS.
    measured_after_element_index : int or None
        For COLLIMATE, the lens after which the rays were measured (the last lens for the
        system's output). None for FOCUS, which is measured on the image plane.
    gap_before_mm, gap_after_mm : float
        The gap now, and the best gap found.
    merit_before, merit_after : float
        The merit (see ``merit_unit``) at those gaps; smaller is better. NaN if no light
        gets through at the current gap.
    merit_unit : str
        "µrad" (collimate: RMS angle of the output rays) or "µm" (focus: RMS spot radius).
    shortest_gap_mm, longest_gap_mm : float
        The range that was searched.
    at_bound : bool
        True if the best gap is at one end of that range.
    rays_launched : int
        How many rays of the selected field were traced.
    rays_through_before, rays_through_after : int
        How many of them got through at each gap.
    flip_element_index : int or None
        A lens next to the gap that does clearly better turned round (#56), or None. A lens
        the wrong way round cannot be fixed by spacing.
    flipped_gap_mm, flipped_merit : float or None
        The best gap and its merit with that lens flipped; None if there is no suggestion.
    """

    element_index: int
    goal: str
    measured_after_element_index: int | None
    gap_before_mm: float
    gap_after_mm: float
    merit_before: float
    merit_after: float
    merit_unit: str
    shortest_gap_mm: float
    longest_gap_mm: float
    at_bound: bool
    rays_launched: int
    rays_through_before: int
    rays_through_after: int
    flip_element_index: int | None = None
    flipped_gap_mm: float | None = None
    flipped_merit: float | None = None


def current_gap_mm(state: OpticalState, element_index: int) -> float:
    """The width of the gap behind lens ``element_index`` (or from the source plane), in mm."""
    if element_index == gaps.SOURCE_GAP_INDEX:
        source_gap = gaps.source_gap(state)
        if source_gap is None:
            raise ValueError("There is no lens, so there is no gap to optimise")
        return source_gap.width_mm
    return gaps.air_gaps(state)[element_index].width_mm


def element_end_behind_gap(state: OpticalState, element_index: int) -> int:
    """The last element of what stands behind a gap: the next lens (apertures before it are
    passed over, as they bend no light), or all of its assembly.

    ``element_index`` is the element in front of the gap, or ``gaps.SOURCE_GAP_INDEX``. The gap
    must not be the one to the image plane. This is where "collimate after the element"
    measures the rays.
    """
    first_behind = 0 if element_index == gaps.SOURCE_GAP_INDEX else element_index + 1
    next_lens = next(
        (
            index
            for index in range(first_behind, len(state.elements))
            if isinstance(state.elements[index], PlacedLens)
        ),
        len(state.elements) - 1,
    )
    return assemblies.assembly_indices(state, next_lens)[-1]


def check_can_optimise(
    state: OpticalState,
    element_index: int,
    goal: str,
    measure_after_element_index: int | None = None,
    image_gap_too: bool = False,
) -> None:
    """Raise ValueError, saying why, if this gap cannot be optimised for this goal.

    The parameters are those of ``optimise_gap``. ``image_gap_too`` allows the gap to the image
    plane when focusing, as ``gap_search`` may set it together with others.
    """
    if goal not in GOALS:
        raise ValueError(f"The goal must be one of {', '.join(GOALS)}, not {goal!r}")
    if element_index == gaps.SOURCE_GAP_INDEX:
        source_gap = gaps.source_gap(state)
        if source_gap is None:
            raise ValueError("There is no lens, so there is no gap to optimise")
        if source_gap.locked:
            raise ValueError("The gap from the source plane is locked: unlock it to optimise it")
    else:
        if not 0 <= element_index < len(state.elements):
            raise IndexError(f"There is no element {element_index}")
        gap = gaps.air_gaps(state)[element_index]
        if gap.to_image and not (image_gap_too and goal == FOCUS):
            raise ValueError(
                "Autofocus sets the gap to the image plane: choose another gap too"
                if goal == FOCUS
                else "The gap to the image plane does not change the output beam; autofocus sets it"
            )
        if gap.in_assembly:
            raise ValueError(gaps.fixed_in_assembly_reason(state, element_index))
        if gap.locked:
            raise ValueError("This gap is locked: unlock it to optimise it")
    if goal == FOCUS and state.image_gap_locked:
        raise ValueError(
            "The gap to the image plane is locked, so the image plane would move with the "
            "lenses: unlock it to focus by moving them"
        )
    if measure_after_element_index is None:
        return
    if goal == FOCUS:
        raise ValueError(
            "Focus is measured on the image plane: only collimate can be measured after a lens"
        )
    first_behind = 0 if element_index == gaps.SOURCE_GAP_INDEX else element_index + 1
    if not first_behind <= measure_after_element_index < len(state.elements):
        raise ValueError(
            f"The light can be measured after elements {first_behind} to "
            f"{len(state.elements) - 1}, which are behind this gap, not element "
            f"{measure_after_element_index}"
        )


def apply_gap(state: OpticalState, element_index: int, goal: str, gap_mm: float) -> None:
    """Set the gap as the goal requires: for FOCUS the image plane stays where it is.

    The lenses behind the gap (all of them, for the gap from the source plane) move
    together. Limits are the caller's business (``optimise_gap`` keeps within them).
    """
    image_z = state.image_z
    if element_index == gaps.SOURCE_GAP_INDEX:
        gaps.set_source_gap(state, gap_mm)
    else:
        return_pass_edits.set_gap(state, element_index, gap_mm)  # what comes back follows (#588)
    if goal == FOCUS:
        state.image_z = image_z


def apply_optimisation(
    state: OpticalState, result: GapOptimisation, lock: bool = False, flip: bool = False
) -> float | None:
    """Set the gap ``optimise_gap`` found and, if ``lock``, lock it.

    With ``flip``, first turn round the lens the result suggests flipping, and set the gap
    found for that orientation instead.

    Returns
    -------
    float or None
        Where the image plane was moved to (mm), if collimating the output moved it (see
        ``place_planes_for_collimated_output``); otherwise None.

    Raises
    ------
    ValueError
        If ``flip`` is True but the result suggests no flip, or the turned lens would now
        overlap its other neighbour.
    """
    gap_mm = result.gap_after_mm
    if flip:
        if result.flip_element_index is None or result.flipped_gap_mm is None:
            raise ValueError("Flipping a lens would not do clearly better here")
        # Not ``assemblies.flip_lens``: the turned lens need only fit the gap set below.
        problem = assemblies.overlap_when_turned(
            state, [result.flip_element_index], gap_to_be_set=result.element_index
        )
        if problem is not None:
            raise ValueError(f"The lens cannot be turned round here. {problem}")
        turned = state.elements[result.flip_element_index]
        assert isinstance(turned, PlacedLens)  # only lenses are flippable
        turned.flipped = not turned.flipped
        gap_mm = result.flipped_gap_mm
    apply_gap(state, result.element_index, result.goal, gap_mm)
    if lock:
        if result.element_index == gaps.SOURCE_GAP_INDEX:
            state.source_gap_locked = True
        else:
            gaps.set_gap_locked(state, result.element_index, True)
    if result.goal != COLLIMATE:
        return None
    measured_after = result.measured_after_element_index
    if measured_after is not None and any(
        isinstance(element, PlacedLens) for element in state.elements[measured_after + 1 :]
    ):
        return None
    return place_planes_for_collimated_output(
        state, source_gap_was_set=result.element_index == gaps.SOURCE_GAP_INDEX
    )


def place_planes_for_collimated_output(
    state: OpticalState, source_gap_was_set: bool
) -> float | None:
    """After collimating the system's output, put the image plane (and perhaps the source
    plane) where ``focusing`` says a collimated output has them; return the image's new z.

    Nothing moves (and None is returned) with a locked gap to the image plane, an output that
    did not become collimated, or a source plane with no image where one is needed.
    Optimising the source gap itself (``source_gap_was_set``) never moves the source plane.
    """
    if state.image_gap_locked:
        return None
    image_z = focusing.collimated_image_z(state)
    if image_z is None or not collimation.compute_collimation(state).is_collimated:
        return None
    if has_one_beam_angle(state) and not source_gap_was_set:
        focusing.put_planes_for_collimated_output(state, image_z)
    else:
        state.image_z = image_z
    return image_z


def gap_limits_mm(state: OpticalState, element_index: int, goal: str) -> tuple[float, float]:
    """The shortest and longest gap the search may try (mm).

    The gap from the source plane has its own shortest length
    (``placement.shortest_source_gap_mm``).
    """
    if element_index == gaps.SOURCE_GAP_INDEX:
        shortest_mm = placement.shortest_source_gap_mm(state)
    else:
        shortest_mm = max(
            gaps.minimum_gap_mm(state, element_index),
            return_pass.shortest_gap_mm(state, element_index),
        )
    if goal == FOCUS:
        # The lenses behind the gap move towards the image plane, which stays put.
        room_mm = state.image_z - gaps.MIN_IMAGE_GAP_MM - state.last_back_z()
        moves_by = return_pass.last_element_moves_by(state, element_index)
        longest_mm = current_gap_mm(state, element_index) + room_mm / moves_by
    else:
        longest_mm = MAX_GAP_MM
    return shortest_mm, max(shortest_mm, longest_mm)


def _bench_up_to(state: OpticalState, last_element_index: int) -> OpticalState:
    """A copy of the bench that ends with lens ``last_element_index``, for measuring there.

    Light leaving that lens is not affected by anything behind it, and leaving those lenses
    out also stops their rims counting as clipping. The image plane is put just behind the
    lens: the directions measured do not depend on where it is.
    """
    shortened = copy.deepcopy(replace(state, imported_from=None))  # the import record is large
    del shortened.elements[last_element_index + 1 :]
    shortened.elements[-1].locked_to_next = False
    shortened.image_z = shortened.last_back_z() + MEASUREMENT_IMAGE_GAP_MM
    shortened.image_gap_locked = False
    shortened.return_passes = []  # it may end part of the way back
    return shortened


class LightMeasure(NamedTuple):
    """How well the light of one field meets a goal, with the gaps of one trial."""

    merit: float  # NaN where there is too little light to measure
    rays_through: int  # of the pattern over the whole beam
    # The light through, in rays of that pattern: their number, or where the beam is heavily
    # cut, the share found by probing, times the rays in the pattern. 0 with a NaN merit.
    light: float
    # Each ray's distance from the mean, along x and along y, in the merit's unit and weighted
    # so that their squares add up to that of the merit; 0 for a ray that is blocked.
    deviations: np.ndarray
    # The rays it was measured by, which are others than those given where the beam is heavily
    # cut, and the light each stands for; 0 for a ray that is blocked.
    rays: RealRays
    weights: np.ndarray


def measure_light(
    state: OpticalState,
    optic: Optic,
    beam: AnyField,
    goal: str,
    pattern: SpotPupil,
    rays: RealRays,
) -> LightMeasure:
    """Measure one field's light against a goal.

    Parameters
    ----------
    state : OpticalState
        The bench of this trial.
    optic : optiland.optic.Optic
        The system, with its surfaces where ``state`` has them.
    beam : BeamField or ObjectPoint
        The field.
    goal : str
        COLLIMATE or FOCUS.
    pattern : SpotPupil
        The rays' places in the pupil.
    rays : optiland.rays.RealRays
        The field's rays, traced; other rays are traced where the beam is heavily cut.
    """
    rays_launched = int(pattern.drawn.sum())
    pupil_x, pupil_y = pattern.x, pattern.y
    through = transmitted(rays)
    count = int(through[pattern.drawn].sum())
    light = float(count)
    if count < min(MIN_SPOT_RAYS, rays_launched):  # a heavily cut beam
        fit = trace_fitted(state, optic, beam, pupil_x, pupil_y)
        if fit is not None and transmitted(fit.rays)[pattern.drawn].sum() > count:
            rays, pupil_x, pupil_y = fit.rays, fit.pupil_x, fit.pupil_y
            through = transmitted(rays)
            light = fit.light_share * rays_launched
    deviations = np.zeros((2, pattern.size))
    weight_of_each = pattern.weights(state, beam, pupil_x, pupil_y) * through
    weights = weight_of_each[through]
    if np.count_nonzero(weights) < collimation.MIN_FOCUS_RAYS:  # one ray looks perfect
        return LightMeasure(math.nan, count, 0.0, deviations, rays, weight_of_each)
    # For "collimate" the RMS angle to the mean direction, from the direction cosines (the
    # sines of the angles, which are small); for "focus" the RMS distance from the centroid.
    across, unit = ((rays.L, rays.M), 1e6) if goal == COLLIMATE else ((rays.x, rays.y), 1e3)
    share = np.sqrt(weights / weights.sum())
    for axis, values in enumerate(across):
        kept = np.asarray(values, dtype=float)[through]
        deviations[axis, through] = (kept - weighted_mean(kept, weights)) * share * unit
    merit = float(np.sqrt((deviations**2).sum()))
    return LightMeasure(merit, count, light, deviations, rays, weight_of_each)


class _GapTrials:
    """Traces the selected field with the gap set to trial values, for one search.

    The Optiland system is built once. Each trial changes only the thicknesses that the gap
    sets (the gap itself, and for FOCUS the gap from the last lens to the image), which is
    far quicker than rebuilding it: about 1 ms a trial instead of 15.
    """

    def __init__(
        self,
        state: OpticalState,
        element_index: int,
        goal: str,
        measure_after_element_index: int | None,
    ) -> None:
        if measure_after_element_index is None:  # focus: on the image plane, behind every lens
            self.state = copy.deepcopy(replace(state, imported_from=None))  # the record is large
        else:
            self.state = _bench_up_to(state, measure_after_element_index)
        # A return pass (#588) needs all of the bench to follow the gap, before it is cut short.
        self.whole = state if state.return_passes else None
        self.measure_after_element_index = measure_after_element_index
        self.element_index = element_index
        self.goal = goal
        self.optic = optic_builder.build_optic(self.state)
        # A spot's rays, with the drawn ones: they reach the rim, so a gap that cuts the rim
        # off is seen to. They are also the ones counted, as in a spot (``rays_launched``).
        self.pattern = spot_pupil()

    @property
    def rays_launched(self) -> int:
        """How many of the spot's drawn rays each trial traces: those that are counted."""
        return int(self.pattern.drawn.sum())

    def evaluate(self, gap_mm: float) -> LightMeasure:
        """The merit and the light through, with the gap set to ``gap_mm``."""
        if self.whole is None:
            trial = copy.deepcopy(self.state)
            apply_gap(trial, self.element_index, self.goal, gap_mm)
        else:
            trial = copy.deepcopy(replace(self.whole, imported_from=None))
            apply_gap(trial, self.element_index, self.goal, gap_mm)
            if self.measure_after_element_index is not None:
                trial = _bench_up_to(trial, self.measure_after_element_index)
        set_air_thicknesses(self.optic, trial)
        # Moving the source plane needs no change to the system: the rays are launched
        # further from (or nearer to) the first surface instead, by ``launch_rays``.

        beam = trial.selected_field
        launched = launch_rays(trial, beam, self.optic, self.pattern.x, self.pattern.y)
        rays = trace_rays(self.optic, launched)
        return measure_light(trial, self.optic, beam, self.goal, self.pattern, rays)


def least_light_allowed(most_light: float) -> float:
    """The least light (see ``LightMeasure``) a gap may let through to be chosen, given the most
    any gap does: all of it, but for the error of probing where the beam is heavily cut."""
    if most_light < MIN_SPOT_RAYS:
        return most_light * (1.0 - FITTED_LIGHT_TOLERANCE)
    return most_light


def set_air_thicknesses(optic: Optic, state: OpticalState) -> None:
    """Move the surfaces of ``optic`` to where the elements of ``state`` now are.

    Only the air gaps can have changed. Optiland's thickness of a surface is the distance to
    the next one, so each is set on the last surface of an element: the distance to the next
    element that has surfaces (open apertures have none), or to the image plane. This puts every
    surface back where it is without a tilt, so the tilted plates are then tilted again.
    """
    surfaced = [index for index, element in enumerate(state.elements) if element.surface_count]
    next_front_z = [state.elements[index].z for index in surfaced[1:]] + [state.image_z]
    for index, front_z in zip(surfaced, next_front_z):
        last_surface = state.surface_range(index)[1]
        optic.updater.set_thickness(front_z - state.elements[index].back_z, last_surface)
    turn_tilted_plates(optic, state)


def optimise_gap(
    state: OpticalState,
    element_index: int,
    goal: str,
    consider_flips: bool = True,
    measure_after_element_index: int | None = None,
) -> GapOptimisation:
    """Find the gap behind ``element_index`` that best meets the goal, without changing the bench.

    Parameters
    ----------
    state : OpticalState
        The bench. The selected field's beam is used.
    element_index : int
        The element in front of the gap, or ``gaps.SOURCE_GAP_INDEX`` for the gap from the
        source plane. The gap must be unlocked, and not the gap to the image plane.
    goal : str
        COLLIMATE or FOCUS (see the module docstring).
    consider_flips : bool
        If True, also optimise with each lens next to the gap turned round, and suggest
        the flip in the result if it is clearly better (``suggest_flip``).
    measure_after_element_index : int, optional
        For COLLIMATE only: the lens, behind the gap, after which the rays are to be
        parallel (``element_end_behind_gap`` gives the one next to the gap). By default the
        last lens: the output of the whole system.

    Returns
    -------
    GapOptimisation
        The best gap and its merit; apply it with ``apply_gap``.

    Raises
    ------
    ValueError
        If the gap cannot be optimised (``check_can_optimise``), or no light gets through
        at any gap in the allowed range.
    """
    result = _optimise_gap_of_light(state, element_index, goal, measure_after_element_index)
    if state.tissue_phantom is not None:
        result = _settled_with_emitter(state, result)
    if consider_flips:
        result = suggest_flip(state, result)
    return result


def _settled_with_emitter(state: OpticalState, result: GapOptimisation) -> GapOptimisation:
    """``optimise_gap`` for a tissue phantom, whose cones fill the objective at every gap: one
    search keeps the light as it is, so it is repeated with the light that the gap found lets
    through, until the two agree (or, after ``MOST_EMITTER_PASSES``, nearly do)."""
    before = result
    applied = copy.deepcopy(replace(state, imported_from=None))  # the record is large
    for _pass in range(MOST_EMITTER_PASSES):
        old_na = _numerical_aperture(applied)
        apply_gap(applied, result.element_index, result.goal, result.gap_after_mm)
        phantom_settings.follow_emitter(applied)
        if math.isclose(old_na, _numerical_aperture(applied), rel_tol=SAME_EMITTER_NA):
            break
        result = _optimise_gap_of_light(
            applied,
            result.element_index,
            result.goal,
            result.measured_after_element_index,
        )
    return replace(
        result,
        gap_before_mm=before.gap_before_mm,
        merit_before=before.merit_before,
        rays_through_before=before.rays_through_before,
        shortest_gap_mm=before.shortest_gap_mm,
        longest_gap_mm=before.longest_gap_mm,
    )


def _numerical_aperture(state: OpticalState) -> float:
    light = state.selected_field
    return light.numerical_aperture if isinstance(light, ObjectPoint) else 0.0


def _optimise_gap_of_light(
    state: OpticalState,
    element_index: int,
    goal: str,
    measure_after_element_index: int | None,
) -> GapOptimisation:
    """``optimise_gap`` with the fields as they are."""
    places = return_pass.layout(state)
    if places is not None:  # a gap the light meets on its way back is one of the first pass
        element_index = places.first_pass_gap(element_index)
    check_can_optimise(state, element_index, goal, measure_after_element_index)
    if goal == COLLIMATE and measure_after_element_index is None:
        measure_after_element_index = len(state.elements) - 1
    gap_before_mm = current_gap_mm(state, element_index)
    shortest_mm, longest_mm = gap_limits_mm(state, element_index, goal)
    trials = _GapTrials(state, element_index, goal, measure_after_element_index)
    before = trials.evaluate(gap_before_mm)

    # A coarse scan (which includes the current gap) finds the right valley, and the most
    # rays that get through anywhere in the range.
    trial_gaps = np.linspace(shortest_mm, longest_mm, COARSE_STEPS)
    if shortest_mm <= gap_before_mm <= longest_mm:
        trial_gaps = np.sort(np.append(trial_gaps, gap_before_mm))
    results = [trials.evaluate(float(gap)) for gap in trial_gaps]
    most_light = max(trial.light for trial in results)
    if most_light == 0.0:
        if any(trial.rays_through for trial in results):
            raise ValueError("Too little light gets through at any gap in the allowed range")
        raise ValueError("No light gets through at any gap in the allowed range")
    least_light = least_light_allowed(most_light)

    def penalised(trial: LightMeasure) -> float:
        """The merit, or ``LOST_LIGHT_MERIT`` for a gap that loses light: such a gap is never
        chosen."""
        if trial.light >= least_light > 0.0 and math.isfinite(trial.merit):
            return trial.merit
        return LOST_LIGHT_MERIT

    merits = np.array([penalised(trial) for trial in results], dtype=float)
    best = int(np.argmin(merits))
    rays_through_best = results[best].rays_through

    def penalised_merit(gap_mm: float) -> float:
        return penalised(trials.evaluate(gap_mm))

    low = float(trial_gaps[max(best - 1, 0)])
    high = float(trial_gaps[min(best + 1, len(trial_gaps) - 1)])
    best_gap_mm, best_merit = float(trial_gaps[best]), float(merits[best])
    if high > low:
        refined = minimize_scalar(
            penalised_merit,
            bounds=(low, high),
            method="bounded",
            options={"xatol": GAP_TOLERANCE_MM},
        )
        if refined.fun < min(best_merit, LOST_LIGHT_MERIT):
            best_gap_mm, best_merit = float(refined.x), float(refined.fun)
            rays_through_best = trials.evaluate(best_gap_mm).rays_through

    at_bound = min(best_gap_mm - shortest_mm, longest_mm - best_gap_mm) < AT_BOUND_TOLERANCE_MM
    return GapOptimisation(
        element_index=element_index,
        goal=goal,
        measured_after_element_index=measure_after_element_index,
        gap_before_mm=gap_before_mm,
        gap_after_mm=best_gap_mm,
        merit_before=before.merit,
        merit_after=best_merit,
        merit_unit=MERIT_UNITS[goal],
        shortest_gap_mm=shortest_mm,
        longest_gap_mm=longest_mm,
        at_bound=bool(at_bound),
        rays_launched=trials.rays_launched,
        rays_through_before=before.rays_through,
        rays_through_after=rays_through_best,
    )


def flippable_neighbours(state: OpticalState, element_index: int) -> list[int]:
    """The lenses next to the gap that can be turned round on their own.

    Paraxial lenses are the same both ways round, and a lens in an assembly can only be
    flipped with the whole assembly, so neither is included.
    """
    if element_index == gaps.SOURCE_GAP_INDEX:
        neighbours = [state.elements.index(state.focusing_elements[0])]
    else:
        neighbours = [element_index, element_index + 1]
    places = return_pass.layout(state)
    if places is not None:  # one met on the way back is turned round on its first pass
        neighbours = [index for index in neighbours if not places.is_return(index)]
    return [index for index in neighbours if _can_turn_alone(state.elements[index])]


def _can_turn_alone(element: AnyElement) -> bool:
    """True for a real (not paraxial) lens in no assembly."""
    return (
        isinstance(element, PlacedLens) and not element.is_paraxial and element.assembly_id is None
    )


def suggest_flip(state: OpticalState, result: GapOptimisation) -> GapOptimisation:
    """Optimise again with each lens next to the gap flipped; add a suggestion if clearly better.

    A flip is suggested if, at its own best gap, its merit is at most FLIP_BETTER_FRACTION
    of ``result.merit_after`` and better by at least FLIP_MINIMUM_GAIN, with as many rays
    getting through. Of two such flips, the better one is suggested. The bench is not changed.

    Returns
    -------
    GapOptimisation
        ``result``, with ``flip_element_index``, ``flipped_gap_mm`` and ``flipped_merit`` set
        if a flip is suggested.
    """
    best: GapOptimisation | None = None
    best_index = None
    for index in flippable_neighbours(state, result.element_index):
        if assemblies.overlap_when_turned(state, [index], gap_to_be_set=result.element_index):
            continue  # it would overlap its other neighbour
        flipped = copy.deepcopy(replace(state, imported_from=None))
        turned = flipped.elements[index]
        assert isinstance(turned, PlacedLens)  # only lenses are flippable
        turned.flipped = not turned.flipped
        return_pass.renew(flipped)
        try:
            trial = optimise_gap(
                flipped,
                result.element_index,
                result.goal,
                consider_flips=False,
                measure_after_element_index=result.measured_after_element_index,
            )
        except ValueError:
            continue  # e.g. no light gets through this way round
        if trial.rays_through_after < result.rays_through_after:
            continue
        if best is None or trial.merit_after < best.merit_after:
            best, best_index = trial, index

    if best is None:
        return result
    clearly_better = (
        best.merit_after <= FLIP_BETTER_FRACTION * result.merit_after
        and result.merit_after - best.merit_after >= FLIP_MINIMUM_GAIN[result.goal]
    )
    if not clearly_better:
        return result
    return replace(
        result,
        flip_element_index=best_index,
        flipped_gap_mm=best.gap_after_mm,
        flipped_merit=best.merit_after,
    )
