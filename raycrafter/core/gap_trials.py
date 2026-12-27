"""One trial of ``gap_search`` (#593): the bench with its gaps set, traced once and measured.

The Optiland system is built once and only its thicknesses are changed, as for one gap
(``gap_optimisation``, whose rules set the gaps and measure the light). All the fields are traced
together. The rims are seen through (``grid_trace``): where a field's whole beam got through before,
its measure then stays smooth as a gap brings it to a rim, and how far the beam reaches
over the rim says how to come back. It has no Qt code.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable, Iterator
from dataclasses import dataclass, replace

import numpy as np
from optiland.rays import RealRays

from raycrafter.core import gaps, optic_builder
from raycrafter.core.analysis import transmitted
from raycrafter.core.collimation import compute_collimation, output_diameter_mm
from raycrafter.core.design_check import (
    COLLIMATED_DIVERGENCE_URAD,
    FOCUS_FACTOR,
    SHARP_MM,
    TARGET_SHARE,
    FocusMeasure,
    blur_of_spots,
    collimated_target,
    depths_of_foci_in_glass,
    field_nearest_axis,
    focused_target,
    length_target,
    magnification_target,
    measure_focus,
    order_of,
    spots_within_airy_radius,
    total_length_mm,
)
from raycrafter.core.design_request import EXPAND, DesignRequest
from raycrafter.core.field_launch import launch_as_described
from raycrafter.core.gap_descent import Limits, Place
from raycrafter.core.gap_optimisation import (
    COLLIMATE,
    FOCUS,
    LightMeasure,
    apply_gap,
    least_light_allowed,
    measure_light,
    set_air_thicknesses,
)
from raycrafter.core.grid_trace import apertures_seen_through
from raycrafter.core.image_surface import image_shape
from raycrafter.core.media import image_index
from raycrafter.core.optic_apertures import reach_over_rim_mm
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.spots import SpotResult, spot_from_rays
from raycrafter.core.state import ObjectPoint, OpticalState

# What the search makes small is the RMS spot (µm) or angle (µrad) plus these weights times how far
# the limits (mm), the task (µm or µrad) and the targets (tolerances) are missed by. Each is far
# above what it can cost in the ones after it: by moving the gaps 1 mm a target of 1 % changes by
# about a tolerance, a spot by some tens of µm and an angle by some hundreds of µrad.
LIMIT_WEIGHT = 1e10
TASK_WEIGHT = {FOCUS: 1e4, COLLIMATE: 1e2}
TARGET_WEIGHT = 1e4
# The magnification may use this much of its tolerance where that makes the light better; within it,
# a weak pull (this much µm or µrad for the whole tolerance) decides between equal designs.
FREE_TOLERANCE = 0.999
WEAK_PULL = 0.3
MARGIN_MM = 0.001  # the search stays this far inside a limit on a length
TASK_SHARE = 0.99  # and uses no more than this of what the task allows
PARAXIAL_NA = 1e-3  # of the ray that gives the paraxial magnification


@dataclass(frozen=True)
class Aims:
    """What a search is after: by default the task, the targets, and then the best light.

    Attributes
    ----------
    missed_by : float
        How far, in all, the targets may be missed (in tolerances, as ``DesignCheck.order``
        counts them): more than 0 where they cannot be met, to find the best light among the designs
        nearest to them.
    light_only : bool
        True to leave the task and the targets alone.
    """

    missed_by: float = 0.0
    light_only: bool = False


@dataclass(frozen=True, eq=False)
class Trial:
    """One trial, measured. ``order`` is as ``DesignCheck.order``, from the quick trace."""

    gaps_mm: np.ndarray
    quality: float
    order: tuple[float, float, float]
    light: np.ndarray  # for each field, as ``gap_optimisation.LightMeasure.light``
    over_rims_mm: np.ndarray  # by rim and field: how far the beam reaches over it
    allowed: bool  # no limit is broken
    deviations: np.ndarray  # squares add up to the quality's
    limits_mm: np.ndarray  # how far each limit is broken; at most 0 where it is kept
    task_excess: np.ndarray  # the same of what the task needs (µm or µrad)
    task_weight: float
    magnification_miss: float  # signed, in tolerances; 0 if none is asked for
    length_excess: float  # over the longest, in its tolerance; -inf if none is given

    def place(self, aims: Aims) -> Place | None:
        """What a search downhill sees of it; None for a trial to turn back from."""
        if aims.light_only:
            only = (Limits(self.limits_mm, LIMIT_WEIGHT),)
            known = np.concatenate([self.deviations, self.limits_mm])
            return Place(self.deviations, only) if np.isfinite(known).all() else None
        off = abs(self.magnification_miss)
        pull = WEAK_PULL * min(off, FREE_TOLERANCE)
        residuals = np.append(self.deviations, pull)
        if aims.missed_by > 0.0:
            targets = [max(0.0, off - 1.0) + max(0.0, self.length_excess) - aims.missed_by]
        else:
            targets = [off - FREE_TOLERANCE]
            if self.length_excess > -math.inf:
                targets.append(self.length_excess)
        limits = [
            Limits(self.limits_mm, LIMIT_WEIGHT),
            Limits(self.task_excess, self.task_weight),
            Limits(np.array(targets), TARGET_WEIGHT, add_up=True),
        ]
        known = [residuals, *(group.values for group in limits)]
        if not (math.isfinite(self.quality) and np.isfinite(np.concatenate(known)).all()):
            return None
        return Place(residuals, tuple(limits))

    def height(self, aims: Aims) -> float:
        """What a search makes small; inf where there is nothing to be had."""
        place = self.place(aims)
        return math.inf if place is None else place.height


def set_gaps(state: OpticalState, request: DesignRequest, gaps_mm: np.ndarray) -> None:
    """Set the request's gaps, each by the rule for one gap; for a focus the image plane stays
    where it is unless its own gap is one of them.

    Raises
    ------
    ValueError
        If a gap may not have that length; some gaps are then set, so use a copy.
    """
    image_z = state.image_z
    for index, gap_mm in zip(request.gap_indices, gaps_mm, strict=True):
        apply_gap(state, index, COLLIMATE, float(gap_mm))
    if request.goal == FOCUS and not request.moves_image_gap(state):
        state.image_z = image_z


class GapTrials:
    """Tries lengths for the gaps of one request.

    Attributes
    ----------
    least_light : numpy.ndarray
        For each field, the least light a trial may let through (in rays of the drawn pattern).
    allowed_glass_foci : frozenset of int
        The elements that had a focus inside their glass from the start.
    count : int
        How many trials have been traced.
    """

    def __init__(
        self, state: OpticalState, request: DesignRequest, allowed_glass_foci: frozenset[int]
    ) -> None:
        self.state = copy.deepcopy(replace(state, imported_from=None))  # the record is large
        self.request = request
        self.allowed_glass_foci = allowed_glass_foci
        self.count = 0
        self.optic = optic_builder.build_optic(self.state)
        self.pattern = spot_pupil()
        self.whole_beam = float(self.pattern.drawn.sum())
        self.least_light = np.zeros(len(state.fields))
        self.rim_limits_mm: np.ndarray | float = 0.0  # how far over a rim each beam may reach
        self.input_diameter_mm = math.nan
        if request.task == EXPAND and request.magnification is not None:
            nearest = replace(self.state, selected_field_index=field_nearest_axis(state))
            self.input_diameter_mm = compute_collimation(nearest).input_diameter_mm

    def require_light(self, start: Trial) -> None:
        """From now on, a trial may let no less light through than ``start``. A beam may reach as
        far over a rim as it does there, or, inside it, as near to it as it does there (one that fills
        the stop always touches it); otherwise it keeps MARGIN_MM inside."""
        self.least_light = np.array([least_light_allowed(float(value)) for value in start.light])
        self.rim_limits_mm = np.maximum(start.over_rims_mm, -MARGIN_MM)

    def short_of_space_mm(self, trial: OpticalState) -> np.ndarray:
        """By how much each space that is to stay free is too short; none is asked for here."""
        return np.empty(0)

    def evaluate(self, gaps_mm: np.ndarray) -> Trial | None:
        """Set the gaps, trace and measure; None if they cannot have these lengths."""
        trial = copy.deepcopy(self.state)
        try:
            set_gaps(trial, self.request, gaps_mm)
        except ValueError:
            return None
        self.count += 1
        set_air_thicknesses(self.optic, trial)
        field_count, size = len(trial.fields), self.pattern.size
        bundles = launch_fields(trial, trial.fields, self.optic, self.pattern.x, self.pattern.y)
        paraxial = self.request.goal == FOCUS and self.request.magnification is not None
        if paraxial:
            bundles.append(self._paraxial_ray(trial))
        with apertures_seen_through(self.optic) as crossings:
            rays = trace_rays(self.optic, join_rays(bundles))
        met_all = transmitted(rays)
        stopped = np.zeros(met_all.size, dtype=bool)
        rows = np.arange(field_count * size).reshape(field_count, size)
        drawn = rows[:, self.pattern.drawn]
        over_rims_mm = np.empty((len(crossings), field_count))
        for number, crossing in enumerate(crossings):
            stopped |= ~np.asarray(crossing.aperture.contains(crossing.x, crossing.y), dtype=bool)
            reach_mm = reach_over_rim_mm(crossing.aperture, crossing.x, crossing.y)
            over_rims_mm[number] = reach_mm[drawn].max(axis=1)
        through = met_all & ~stopped

        # A beam that is to keep all its light is measured whole: its rims bring it back.
        seen = through.copy()
        for own in rows[self.least_light >= self.whole_beam]:
            seen[own] = met_all[own]
        # (Before anything else is traced: it reads where the rays met each surface.)
        depths_mm = depths_of_foci_in_glass(
            trial, self.optic, rows[:, ~self.pattern.drawn], seen, self.allowed_glass_foci
        )

        light, merits = np.zeros(field_count), np.zeros(field_count)
        deviations: list[np.ndarray] = []
        measures: list[LightMeasure] = []
        for number, field in enumerate(trial.fields):
            own = rows[number]
            whole = self.least_light[number] >= self.whole_beam
            measure = measure_light(
                trial, self.optic, field, self.request.goal, self.pattern, _some(rays, own, seen)
            )
            merits[number] = measure.merit
            passed = float(through[own][self.pattern.drawn].sum())
            light[number] = min(measure.light, passed) if whole else measure.light
            deviations.append(measure.deviations[:, ~self.pattern.drawn].ravel())
            measures.append(measure)
        quality = float(np.sqrt(np.mean(merits**2)))
        focus = self._focus(trial, measures) if math.isfinite(quality) else []

        request = self.request
        reached = math.nan
        if paraxial:
            index = image_index(trial, trial.fields[field_nearest_axis(trial)].wavelength_nm)
            sine = abs(float(np.asarray(rays.M)[-1])) * index
            reached = PARAXIAL_NA / sine if sine > 0.0 else math.nan
        elif request.magnification is not None:
            own = rows[field_nearest_axis(trial)]
            lit = np.zeros_like(met_all)
            lit[own[self.pattern.drawn]] = True
            lit &= met_all
            if lit.sum() > 1:
                reached = output_diameter_mm(trial, rays, lit) / self.input_diameter_mm
        length_mm = total_length_mm(trial, request)
        limits_mm = [
            np.where(np.isneginf(over_rims_mm), -1.0, over_rims_mm - self.rim_limits_mm).ravel(),
            depths_mm.ravel() + MARGIN_MM,
        ]
        image_gap_short_mm = -1.0  # to collimate, the image plane moves with the lenses
        if request.goal == FOCUS:
            image_gap_short_mm = trial.last_back_z() + gaps.MIN_IMAGE_GAP_MM - trial.image_z
        limits_mm.append(np.array([image_gap_short_mm + MARGIN_MM]))
        short_of_space_mm = self.short_of_space_mm(trial)
        limits_mm.append(short_of_space_mm + MARGIN_MM)
        return Trial(
            gaps_mm=np.array(gaps_mm, dtype=float),
            quality=quality,
            order=self._order(
                quality,
                focus,
                lambda: spots_within_airy_radius(trial, self._spots(trial, measures)),
                reached,
                length_mm,
            ),
            light=light,
            over_rims_mm=over_rims_mm,
            allowed=(
                bool((light >= self.least_light).all())
                and image_gap_short_mm <= gaps.GAP_TOLERANCE_MM
                and not (depths_mm > 0.0).any()
                and not (short_of_space_mm > gaps.GAP_TOLERANCE_MM).any()
                and math.isfinite(quality)
            ),
            deviations=np.concatenate(deviations) / math.sqrt(field_count),
            limits_mm=np.concatenate(limits_mm),
            task_excess=self._task_excess(quality, focus),
            task_weight=TASK_WEIGHT[request.goal],
            magnification_miss=self._magnification_miss(reached),
            length_excess=-math.inf
            if request.longest_mm is None
            else (length_mm + MARGIN_MM - request.longest_mm) / (TARGET_SHARE * request.longest_mm),
        )

    def _paraxial_ray(self, trial: OpticalState) -> RealRays:
        """A ray from the object point on the axis at a very small angle."""
        point = trial.fields[field_nearest_axis(trial)]
        assert isinstance(point, ObjectPoint)
        light = replace(point, height_x_mm=0.0, height_y_mm=0.0, numerical_aperture=PARAXIAL_NA)
        return launch_as_described(trial, light, self.optic, np.zeros(1), np.ones(1))

    def _focus(self, trial: OpticalState, measures: list[LightMeasure]) -> list[FocusMeasure]:
        """Each field's light on the image plane, by the rays its quality was measured by; empty
        where the light is to be collimated."""
        if self.request.goal != FOCUS:
            return []
        focus = []
        for measure in measures:
            lit = measure.weights > 0.0
            x, y, dx, dy, dz = (
                np.asarray(getattr(measure.rays, name), dtype=float)[lit] for name in "xyLMN"
            )
            focus.append(measure_focus(trial, x, y, dx / dz, dy / dz, measure.weights[lit]))
        return focus

    def _spots(self, trial: OpticalState, measures: list[LightMeasure]) -> Iterator[SpotResult]:
        """The fields' spots, one after the other, from the same rays."""
        for field, measure in zip(trial.fields, measures, strict=True):
            yield spot_from_rays(
                measure.rays,
                field.wavelength_nm * 1e-3,
                weights=measure.weights,
                drawn=self.pattern.drawn,
                gaussian_radii=self.pattern.gaussian_radii(trial, field),
                image_index=image_index(trial, field.wavelength_nm),
                image_shape=image_shape(trial),
            )

    def _task_excess(self, quality: float, focus: list[FocusMeasure]) -> np.ndarray:
        """How far the light is from doing the task (µm or µrad); at most 0 where it does."""
        if self.request.goal == COLLIMATE:
            return np.array([quality - TASK_SHARE * COLLIMATED_DIVERGENCE_URAD])
        if not focus:
            return np.array([math.nan])
        spread, tilt, slope = (
            sum(getattr(measure, name) for measure in focus) / len(focus)
            for name in ("spread", "tilt", "slope")
        )
        if slope <= 0.0:
            return np.array([math.nan])
        # The spot is the best there is (squared: spread - tilt^2 / slope) and, from the image plane
        # being out of place, tilt / sqrt(slope) more, squared. The factor allows this much of it.
        best_mm = math.sqrt(max(0.0, spread - tilt**2 / slope))
        out_of_place_mm = abs(tilt) / math.sqrt(slope)
        allowed_mm = math.sqrt(FOCUS_FACTOR**2 - 1.0) * best_mm + SHARP_MM
        too_wide_mm = np.array([measure.too_wide_mm for measure in focus])
        return 1e3 * np.append(too_wide_mm + MARGIN_MM, out_of_place_mm - TASK_SHARE * allowed_mm)

    def _order(
        self,
        quality: float,
        focus: list[FocusMeasure],
        within_airy_radius: Callable[[], bool],
        reached: float,
        length_mm: float,
    ) -> tuple[float, float, float]:
        """``DesignCheck.order`` from the quick trace."""
        if self.request.goal == COLLIMATE:
            task = collimated_target(quality)
        else:
            task = focused_target(blur_of_spots(focus, within_airy_radius))
        others = 0.0
        if self.request.magnification is not None:
            others += magnification_target(self.request, reached).miss
        if self.request.longest_mm is not None:
            others += length_target(self.request, length_mm).miss
        return order_of(task.met, others, quality)

    def _magnification_miss(self, reached: float) -> float:
        """How far the magnification is off, in tolerances and with its sign."""
        wanted = self.request.magnification
        if wanted is None:
            return 0.0
        return (reached / wanted - 1.0) * 100.0 / self.request.magnification_tolerance_percent


def _some(rays: RealRays, chosen: np.ndarray, lit: np.ndarray) -> RealRays:
    """Some of the rays, those not ``lit`` marked as blocked."""
    values = {name: np.asarray(getattr(rays, name), dtype=float)[chosen] for name in "xyzLMNw"}
    return RealRays(*(values[name] for name in "xyzLMN"), lit[chosen].astype(float), values["w"])
