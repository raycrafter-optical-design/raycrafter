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
from dataclasses import dataclass, replace

import numpy as np
from optiland.physical_apertures import RadialAperture
from optiland.rays import RealRays

from raycrafter.core import gaps, optic_builder
from raycrafter.core.analysis import transmitted
from raycrafter.core.collimation import compute_collimation, output_diameter_mm
from raycrafter.core.design_check import (
    LENGTH_TOLERANCE_MM,
    blur_of_focus,
    collimated_target,
    field_nearest_axis,
    focused_target,
    glass_foci,
    is_narrowed,
    length_target,
    magnification_target,
    moments_of,
    order_of,
    total_length_mm,
)
from raycrafter.core.design_request import EXPAND, DesignRequest
from raycrafter.core.field_launch import launch_as_described
from raycrafter.core.gap_optimisation import (
    COLLIMATE,
    FOCUS,
    apply_gap,
    least_light_allowed,
    measure_light,
    set_air_thicknesses,
)
from raycrafter.core.grid_trace import apertures_seen_through
from raycrafter.core.media import image_index
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.spot_pupil import spot_pupil
from raycrafter.core.state import ObjectPoint, OpticalState

# In the sum of squares, a target missed by its whole tolerance counts as much as this much RMS
# spot (µm) or angle (µrad), so the quality hardly pulls a target from where it should be.
PENALTY = 1000.0
# The same for a length over its limit by LENGTH_TOLERANCE_MM; then, to end close to a limit,
# STIFF_PENALTY, which makes a search from far away harder.
LIMIT_PENALTY = 1000.0
STIFF_PENALTY = 1e5
# The magnification may use this much of its tolerance where that makes the light better; within it,
# a weak pull (this much µm or µrad for the whole tolerance) decides between equal designs.
FREE_TOLERANCE = 0.9
WEAK_PULL = 1.0
MARGIN_MM = 0.001  # the search stays this far inside a limit on a length
PARAXIAL_NA = 1e-3  # of the ray that gives the paraxial magnification


@dataclass(frozen=True)
class Aims:
    """Which of the request's targets a search is after, besides the task."""

    magnification: bool = True
    length: bool = True


@dataclass(frozen=True)
class Trial:
    """One trial, measured. ``order`` is as ``DesignCheck.order``, from the quick trace."""

    gaps_mm: np.ndarray
    quality: float
    order: tuple[float, float, float]
    light: np.ndarray  # for each field, as ``gap_optimisation.LightMeasure.light``
    over_rims_mm: np.ndarray  # by rim and field: how far the beam reaches over it
    allowed: bool  # no limit is broken
    deviations: np.ndarray  # squares add up to the quality's
    magnification_miss: float  # signed, in tolerances; 0 if none is asked for
    limit_misses: np.ndarray  # each at least 0, in LENGTH_TOLERANCE_MM; inf if not known
    length_miss: float  # as those

    def residuals(self, aims: Aims, limit_penalty: float = LIMIT_PENALTY) -> np.ndarray | None:
        """What a least-squares search makes small; None for a trial to turn back from."""
        within = min(max(self.magnification_miss, -FREE_TOLERANCE), FREE_TOLERANCE)
        magnification = WEAK_PULL * within + PENALTY * (self.magnification_miss - within)
        targets = [
            magnification if aims.magnification else 0.0,
            limit_penalty * self.length_miss if aims.length else 0.0,
        ]
        values = np.concatenate([self.deviations, targets])
        values = np.concatenate([values, limit_penalty * self.limit_misses])
        only_rims = self.allowed or self.limit_misses.any()
        return values if only_rims and np.isfinite(values).all() else None

    def cost(self, aims: Aims) -> float:
        """The sum of the squares of ``residuals``; inf where there are none."""
        values = self.residuals(aims)
        return math.inf if values is None else float(values @ values)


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
        self.rim_limits_mm: np.ndarray | float = 0.0  # how far over a rim a whole beam may reach
        self.input_diameter_mm = math.nan
        if request.task == EXPAND and request.magnification is not None:
            nearest = replace(self.state, selected_field_index=field_nearest_axis(state))
            self.input_diameter_mm = compute_collimation(nearest).input_diameter_mm

    def require_light(self, light: np.ndarray, over_rims_mm: np.ndarray) -> None:
        """From now on, a trial may let no less light through than this, that of a trial whose
        ``over_rims_mm`` is given too: a beam may stay as near a rim as it was (one that fills
        the stop always touches it), and otherwise keeps MARGIN_MM away."""
        self.least_light = np.array([least_light_allowed(float(value)) for value in light])
        self.rim_limits_mm = np.clip(over_rims_mm, -MARGIN_MM, 0.0)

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
        over_rims = []
        for crossing in crossings:
            outside = ~np.asarray(crossing.aperture.contains(crossing.x, crossing.y), dtype=bool)
            stopped |= outside
            over_rims.append(self._over_rim_mm(crossing, outside, field_count))
        through = met_all & ~stopped
        rows = np.arange(field_count * size).reshape(field_count, size)
        foci = glass_foci(trial, self.optic, rows[:, ~self.pattern.drawn], through)

        light, merits = np.zeros(field_count), np.zeros(field_count)
        deviations, moments = [], []
        for number, field in enumerate(trial.fields):
            own = rows[number]
            whole = self.least_light[number] >= self.whole_beam
            seen = met_all if whole else through  # (a whole beam is brought back by ``over_rims``)
            measure = measure_light(
                trial, self.optic, field, self.request.goal, self.pattern, _some(rays, own, seen)
            )
            merits[number] = measure.merit
            passed = float(through[own][self.pattern.drawn].sum())
            light[number] = min(measure.light, passed) if whole else measure.light
            deviations.append(measure.deviations[:, ~self.pattern.drawn].ravel())
            moments.append(self._moments(trial, field, rays, own, seen))
        quality = float(np.sqrt(np.mean(merits**2)))

        request = self.request
        reached = math.nan
        if paraxial:
            index = image_index(trial, trial.selected_field.wavelength_nm)
            sine = abs(float(np.asarray(rays.M)[-1])) * index
            reached = PARAXIAL_NA / sine if sine > 0.0 else math.nan
        elif request.magnification is not None:
            own = rows[field_nearest_axis(trial)]
            lit = np.zeros_like(through)
            lit[own[self.pattern.drawn]] = True
            lit &= met_all
            if lit.sum() > 1:
                reached = output_diameter_mm(trial, rays, lit) / self.input_diameter_mm
        length_mm = total_length_mm(trial, request)
        image_gap_short_mm = trial.last_back_z() + gaps.MIN_IMAGE_GAP_MM - trial.image_z
        if request.goal != FOCUS:
            image_gap_short_mm = -math.inf  # the image plane moves with the lenses
        over_rims_mm = np.array(over_rims).reshape(-1, field_count)
        whole_fields = self.least_light >= self.whole_beam
        rims_mm = (over_rims_mm - self.rim_limits_mm)[:, whole_fields].ravel()
        limit_misses = _over_limit(np.append(rims_mm, image_gap_short_mm + MARGIN_MM))
        allowed = (
            bool((light >= self.least_light).all())
            and image_gap_short_mm <= gaps.GAP_TOLERANCE_MM
            and foci <= self.allowed_glass_foci
            and math.isfinite(quality)
        )
        if not foci <= self.allowed_glass_foci:
            limit_misses = np.full_like(limit_misses, math.inf)  # no way back is known
        return Trial(
            gaps_mm=np.array(gaps_mm, dtype=float),
            quality=quality,
            order=self._order(quality, moments, reached, length_mm),
            light=light,
            over_rims_mm=over_rims_mm,
            allowed=allowed,
            deviations=np.concatenate(deviations) / math.sqrt(field_count),
            magnification_miss=self._magnification_miss(reached),
            limit_misses=limit_misses,
            length_miss=0.0
            if request.longest_mm is None
            else float(_over_limit(np.array([length_mm + MARGIN_MM - request.longest_mm]))[0]),
        )

    def _paraxial_ray(self, trial: OpticalState) -> RealRays:
        """A ray from the object point on the axis at a very small angle."""
        light = ObjectPoint(
            numerical_aperture=PARAXIAL_NA, wavelength_nm=trial.selected_field.wavelength_nm
        )
        return launch_as_described(trial, light, self.optic, np.zeros(1), np.ones(1))

    def _over_rim_mm(self, crossing, outside: np.ndarray, field_count: int) -> np.ndarray:
        """How far each field's drawn rays reach over one rim (mm; below 0 inside it). Where the
        rim is not round: inf if a ray is outside, else -inf."""
        size = self.pattern.size
        drawn = np.arange(field_count * size).reshape(field_count, size)[:, self.pattern.drawn]
        if isinstance(crossing.aperture, RadialAperture) and crossing.aperture.r_min == 0:
            return (np.hypot(crossing.x, crossing.y) - crossing.aperture.r_max)[drawn].max(axis=1)
        return np.where(outside[drawn].any(axis=1), math.inf, -math.inf)

    def _moments(self, trial, field, rays: RealRays, own: np.ndarray, seen: np.ndarray):
        """The field's row for ``design_check.blur_of_focus``; zeros where too little is lit, and
        NaN where the light is not narrowed enough for a focus."""
        weights = self.pattern.weights(trial, field) * seen[own]
        lit = weights > 0.0
        if self.request.goal != FOCUS or lit.sum() < 2:
            return np.zeros(3)
        x, y, dx, dy, dz = (np.asarray(getattr(rays, n), dtype=float)[own][lit] for n in "xyLMN")
        slope_x, slope_y, share = dx / dz, dy / dz, weights[lit] / weights[lit].sum()
        back_mm = trial.last_back_z_ignoring_mirrors() - trial.image_z
        widths_mm = [
            2.0 * float(np.hypot(at_x - at_x @ share, at_y - at_y @ share).max())
            for at_x, at_y in ((x, y), (x + back_mm * slope_x, y + back_mm * slope_y))
        ]
        if not is_narrowed(*widths_mm):
            return np.full(3, math.nan)
        return moments_of(x, y, slope_x, slope_y, weights[lit])

    def _order(self, quality, moments, reached: float, length_mm: float):
        """``DesignCheck.order`` from the quick trace."""
        if self.request.goal == COLLIMATE:
            task = collimated_target(quality)
        else:
            rows = np.array(moments)
            task = focused_target(blur_of_focus(rows) if np.isfinite(rows).all() else math.inf)
        others = 0.0
        if self.request.magnification is not None:
            others += magnification_target(self.request, reached).miss
        if self.request.longest_mm is not None:
            others += length_target(self.request, length_mm).miss
        return order_of(task.miss, others, quality)

    def _magnification_miss(self, reached: float) -> float:
        """How far the magnification is off, in tolerances and with its sign."""
        wanted = self.request.magnification
        if wanted is None:
            return 0.0
        return (reached / wanted - 1.0) * 100.0 / self.request.magnification_tolerance_percent


def _over_limit(excess_mm: np.ndarray) -> np.ndarray:
    """How far lengths are over their limits, in LENGTH_TOLERANCE_MM; 0 within them."""
    over = np.maximum(0.0, excess_mm) / LENGTH_TOLERANCE_MM
    return np.where(np.isnan(over), math.inf, over)


def _some(rays: RealRays, chosen: np.ndarray, lit: np.ndarray) -> RealRays:
    """Some of the rays, those not ``lit`` marked as blocked."""
    values = {name: np.asarray(getattr(rays, name), dtype=float)[chosen] for name in "xyzLMNw"}
    return RealRays(*(values[name] for name in "xyzLMN"), lit[chosen].astype(float), values["w"])
