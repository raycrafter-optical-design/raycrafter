"""The full check of a design against a ``DesignRequest`` (#593): how good it is, which targets it
meets, and whether it keeps the limits.

The search for the gaps (``gap_search``) uses a quick trace of its own; what is reported, and
whether a result is better than the design it started from, is decided here, with the same
numbers as the rest of RayCrafter gives: the spots of ``analysis.trace_fast`` and
``collimation.compute_collimation``. It has no Qt code.

Which design is better
----------------------
``best_of`` decides, from the ``DesignCheck.order`` of each: one that does the task is better than one
that does not. Of those that do, the ones nearest to the other targets are better: all that meet
them or, if none does, the nearest and those ``as_near`` as it. Of these, the best light wins. Of
designs that do not do the task, the best light is the nearest to doing it.

How far a target is missed by is counted in tolerances: that of the magnification, and
TARGET_SHARE of the longest length. As near is within NEAR tolerances of the nearest, or NEAR_SHARE
of what the nearest misses by if that is more: where 4x is asked for and 3.06x is the most there
is, 3.00x is as near, and may be much better light.

In focus
--------
A design that is to focus does so if moving the image plane alone would not make the spots
(their RMS over the fields) less than 1 / FOCUS_FACTOR of what they are, or they are within the Airy
radius already; and if each field's light is brought together there by the rule of autofocus
(``focusing.real_focus_z``): its RMS radius is less than FOCUS_SHRINK of what it is as it leaves the
last lens or, with a cylindrical lens, its RMS width across the line is. ``blur_of_spots`` is the
one place that decides it, for the full check and for each quick trial of the search
(``gap_trials``): when each had its own way of measuring how wide the light is, the search
could end on a design that the full check then called out of focus.

A focus inside glass
--------------------
A field has one in a lens if its light is narrowest between two surfaces of that lens, and there
less than GLASS_FOCUS_FRACTION of its greatest width anywhere (RMS radii, from real rays). How deep
inside it is changes smoothly with the gaps, so that the search can go along this limit. Ideal
lenses have no glass, and what happens inside a black box is not known, so both are left out.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core import focusing
from raycrafter.core.analysis import system_summary, trace_fast, transmitted
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD, compute_collimation
from raycrafter.core.cylinders import has_cylinders
from raycrafter.core.design_request import EXPAND, RELAY, DesignRequest
from raycrafter.core.gap_optimisation import COLLIMATE, FOCUS
from raycrafter.core.image_surface import image_shape, on_shifted_image
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.spot_pupil import quadrature_pupil
from raycrafter.core.spots import SpotResult, drawn_rays_launched, single_airy_radius
from raycrafter.core.state import BeamField, OpticalState, PlacedLens

LENGTH_TOLERANCE_MM = 0.01  # the longest length may be exceeded by this much
TARGET_SHARE = 0.01  # a length is this share of the longest over it for each tolerance it is out
FOCUS_FACTOR = 2.0
NEAR = 1.0  # tolerances: designs that miss their targets by so much more are as near,
NEAR_SHARE = 0.1  # or by this share of the least that they must be missed by
SAME_TASK = 1e-6
GLASS_FOCUS_FRACTION = 0.1
# In ``depths_of_foci_in_glass``, light this much (its greatest width) too wide to be a focus counts
# as so far outside the glass.
WIDTH_AS_DEPTH_MM = 10.0
SHARP_MM = 1e-6  # an RMS spot this small is in focus: only rounding is left of it

COLLIMATED = "collimated"
FOCUSED = "focused"
MAGNIFICATION = "magnification"
LENGTH = "total length"


@dataclass(frozen=True)
class TargetResult:
    """One target, and how near the design comes to it.

    Attributes
    ----------
    name : str
        COLLIMATED or FOCUSED (the task itself), MAGNIFICATION or LENGTH.
    wanted, reached : float
        For COLLIMATED, the greatest RMS angle allowed and the one there is; for FOCUSED, how
        many times larger than at its best focus the spot may be, and is; otherwise the target
        and the value. ``reached`` is NaN if it cannot be measured.
    tolerance : float
        How far ``reached`` may be from (or, for a limit, above) ``wanted``.
    unit : str
        "µrad", "x" or "mm".
    miss : float
        0 if the target is met, otherwise how far beyond its tolerance it is, as a multiple of
        the tolerance (of ``wanted`` where the tolerance is 0).
    """

    name: str
    wanted: float
    reached: float
    tolerance: float
    unit: str
    miss: float

    @property
    def met(self) -> bool:
        """True if the target is met within its tolerance."""
        return self.miss == 0.0

    def describe(self) -> str:
        """The target in words, e.g. "magnification: 2.4x, not within 0.03x of 3x (20 % off)"."""
        if self.name == COLLIMATED:
            verdict = "within" if self.met else "more than"
            return f"{self.name}: RMS angle {self.reached:.4g} µrad, {verdict} {self.wanted:g} µrad"
        if self.name == FOCUSED:
            if self.met:
                return f"{self.name}: yes"
            return f"{self.name}: no, the light does not come to a focus on the image plane"
        if self.name == LENGTH:
            verdict = "within" if self.met else "more than"
            by = "" if self.met else f" ({self.reached - self.wanted:.2f} mm too long)"
            return f"{self.name}: {self.reached:.2f} mm, {verdict} {self.wanted:g} mm{by}"
        verdict = "within" if self.met else "not within"
        by = "" if self.met else f" ({100.0 * abs(self.reached / self.wanted - 1.0):.3g} % off)"
        return (
            f"{self.name}: {self.reached:.4g}x, {verdict} {self.tolerance:.3g}x of "
            f"{self.wanted:g}x{by}"
        )


@dataclass(frozen=True)
class DesignCheck:
    """A design, measured against a request.

    Attributes
    ----------
    quality : float
        The RMS over the fields of their RMS spot radius or RMS angle; smaller is better. NaN
        if a field's light does not get through.
    quality_unit : str
        "µm" or "µrad".
    task : TargetResult
        Whether the light is collimated, or focused, at all.
    targets : tuple of TargetResult
        The other targets.
    rays_through, rays_launched : tuple of int
        For each field, how many rays of its drawn pattern get through, and are launched.
    glass_foci : frozenset of int
        The elements with a focus inside their glass.
    magnification : float
        For EXPAND and RELAY, whether or not one was asked for: what it is, without its sign; NaN
        for the other tasks, or if it cannot be measured.
    length_mm : float
        The total length, as ``DesignRequest.longest_mm`` has it.
    """

    quality: float
    quality_unit: str
    task: TargetResult
    targets: tuple[TargetResult, ...]
    rays_through: tuple[int, ...]
    rays_launched: tuple[int, ...]
    glass_foci: frozenset[int]
    magnification: float = math.nan
    length_mm: float = math.nan

    @property
    def missed(self) -> tuple[TargetResult, ...]:
        """The targets that are not met, the task's own first."""
        return tuple(target for target in (self.task, *self.targets) if not target.met)

    @property
    def order(self) -> tuple[float, float, float]:
        """What designs are compared by: the smaller, the better (see the module docstring)."""
        others = sum(target.miss for target in self.targets)
        return order_of(self.task.met, others, self.quality)

    def keeps_limits_of(self, start: DesignCheck) -> bool:
        """True if no field loses light that got through in ``start``, and no focus is inside
        glass where there was none."""
        loses_light = any(
            now < before for now, before in zip(self.rays_through, start.rays_through, strict=True)
        )
        return not loses_light and self.glass_foci <= start.glass_foci


def order_of(does_task: bool, other_misses: float, quality: float) -> tuple[float, float, float]:
    """``DesignCheck.order``, from its parts; what could not be measured is the worst. Of designs
    that do not do the task, the one with the best light is the nearest to doing it; however good
    its light, it is well behind (by 1) every design that does."""
    if not math.isfinite(quality):
        return (math.inf, math.inf, math.inf)
    return (
        0.0 if does_task else 1.0 + quality,
        other_misses if math.isfinite(other_misses) else math.inf,
        quality,
    )


def still_near(nearest: float) -> float:
    """The most that a design may miss its targets by to be as near to them as the nearest one,
    which misses them by ``nearest`` (both in tolerances): 0 if that one meets them."""
    return nearest + max(NEAR, NEAR_SHARE * nearest) if nearest > 0.0 else 0.0


def as_near(misses: float, nearest: float) -> bool:
    """True if a design is as near to its targets as the nearest one (``still_near``)."""
    return misses <= still_near(nearest)


def best_of(orders: Sequence[tuple[float, float, float]]) -> int:
    """Which of some designs is the best (the first, of equals), given the ``order`` of each: of
    those that come nearest to doing the task, and of these the ones ``as_near`` to the other
    targets as any, the one with the best light."""
    task = min(order[0] for order in orders)
    left = [number for number, order in enumerate(orders) if order[0] <= task + SAME_TASK]
    nearest = min(orders[number][1] for number in left)
    left = [number for number in left if as_near(orders[number][1], nearest)]
    return min(left, key=lambda number: orders[number][2])


# ------------------------------------------------------------------ the targets


def collimated_target(quality_urad: float) -> TargetResult:
    """Whether the light leaving the last lens is collimated."""
    limit = COLLIMATED_DIVERGENCE_URAD
    return TargetResult(COLLIMATED, limit, quality_urad, 0.0, "µrad", _over(quality_urad, limit))


def focused_target(blur: float) -> TargetResult:
    """Whether the light is in focus, given how many times larger the spots are than at their
    best focus (``blur_of_spots``)."""
    return TargetResult(FOCUSED, FOCUS_FACTOR, blur, 0.0, "x", _over(blur, FOCUS_FACTOR))


def magnification_target(request: DesignRequest, reached: float) -> TargetResult:
    """How near the magnification is to the one asked for."""
    assert request.magnification is not None
    tolerance = request.magnification * request.magnification_tolerance_percent / 100.0
    off = abs(abs(reached) - request.magnification)
    return TargetResult(
        MAGNIFICATION, request.magnification, abs(reached), tolerance, "x", _over(off, tolerance)
    )


def length_target(request: DesignRequest, reached_mm: float) -> TargetResult:
    """Whether the design is short enough."""
    assert request.longest_mm is not None
    over_mm = reached_mm - request.longest_mm
    miss = over_mm / (TARGET_SHARE * request.longest_mm) if over_mm > LENGTH_TOLERANCE_MM else 0.0
    return TargetResult(LENGTH, request.longest_mm, reached_mm, LENGTH_TOLERANCE_MM, "mm", miss)


def _over(value: float, limit: float) -> float:
    """How far a value is over its limit, as a fraction of it; 0 within it, inf for NaN."""
    return max(0.0, value / limit - 1.0) if math.isfinite(value) else math.inf


def total_length_mm(state: OpticalState, request: DesignRequest) -> float:
    """The length ``DesignRequest.longest_mm`` limits (mm)."""
    start_z = state.source_z if state.has_finite_object else state.elements[0].z
    end_z = state.image_z if request.goal == FOCUS else state.last_back_z()
    return end_z - start_z


def field_nearest_axis(state: OpticalState) -> int:
    """The field whose magnification counts: the first of those nearest the axis, with scanning
    mirrors the one they turn least."""
    if state.has_finite_object:
        return 0  # the paraxial magnification is that of them all
    angles = [
        math.hypot(field.angle_to_axis_deg, *field.scan_angles_deg)
        if isinstance(field, BeamField)
        else 0.0
        for field in state.fields
    ]
    return int(np.argmin(angles))


@dataclass(frozen=True)
class FocusMeasure:
    """One field's light on the image plane, as far as a focus goes (``measure_focus``).

    Attributes
    ----------
    spread, tilt, slope : float
        The variance of its rays' positions (mm^2), their covariance with the slopes (mm), and the
        variance of the slopes, each summed over x and y. With the image plane moved by d, the
        mean square of the spot is spread + 2 d tilt + d^2 slope.
    width_mm, width_at_lens_mm : float
        Its RMS radius on the image plane and as it leaves the last lens; with a cylindrical lens,
        its RMS width at both across the direction in which it is narrowest on the image plane.
    """

    spread: float
    tilt: float
    slope: float
    width_mm: float
    width_at_lens_mm: float

    @property
    def too_wide_mm(self) -> float:
        """By how much it is too wide on the image plane for a focus; below 0 if it is not. An
        image plane just behind the last lens may be as near the best place as can be, and still
        have the whole beam on it."""
        return self.width_mm - focusing.FOCUS_SHRINK * self.width_at_lens_mm


def measure_focus(
    state: OpticalState,
    x: np.ndarray,
    y: np.ndarray,
    slope_x: np.ndarray,
    slope_y: np.ndarray,
    weights: np.ndarray,
) -> FocusMeasure:
    """Measure one field's rays where they meet the image plane (mm, and dx/dz and dy/dz), each
    counted by its weight."""
    share = weights / weights.sum()
    shape = image_shape(state)
    to_lens_mm = state.last_back_z_ignoring_mirrors() - state.image_z
    x_at_lens, y_at_lens, _rate_x, _rate_y = on_shifted_image(
        shape, x, y, slope_x, slope_y, to_lens_mm
    )
    if not shape.is_flat:  # how fast the spot changes as the plane moves
        x, y, slope_x, slope_y = on_shifted_image(shape, x, y, slope_x, slope_y, 0.0)

    def from_mean(across_x: np.ndarray, across_y: np.ndarray) -> np.ndarray:
        return np.stack([across_x - across_x @ share, across_y - across_y @ share])

    here, there = from_mean(x, y), from_mean(x_at_lens, y_at_lens)
    slopes = from_mean(slope_x, slope_y)
    spread = float(((here**2) @ share).sum())
    width_sq, width_at_lens_sq = spread, float(((there**2) @ share).sum())
    if has_cylinders(state) and math.isfinite(width_at_lens_sq):
        variances, directions = np.linalg.eigh((here * share) @ here.T)  # the narrowest first
        width_sq = float(variances[0])
        width_at_lens_sq = float((directions[:, 0] @ there) ** 2 @ share)
    # (The weights of rays that take a thin vane's shadow off are below 0.)
    return FocusMeasure(
        spread=max(0.0, spread),
        tilt=float(((here * slopes) @ share).sum()),
        slope=float(((slopes**2) @ share).sum()),
        width_mm=math.sqrt(max(0.0, width_sq)),
        width_at_lens_mm=math.sqrt(max(0.0, width_at_lens_sq)),
    )


def blur_of_spots(
    measures: Sequence[FocusMeasure], within_airy_radius: Callable[[], bool]
) -> float:
    """How many times larger the spots are than with the image plane at its best place: in focus if
    no more than FOCUS_FACTOR (``focused_target``; see the module docstring).

    inf where a field's light is not brought together, or where none could be measured.
    ``within_airy_radius`` says whether every spot is; as that takes longer, it is asked only where
    it decides.
    """
    if not measures or not all(measure.too_wide_mm <= 0.0 for measure in measures):  # or NaN
        return math.inf
    blur = blur_of_focus(measures)
    return 1.0 if blur > FOCUS_FACTOR and within_airy_radius() else blur


def blur_of_focus(measures: Sequence[FocusMeasure]) -> float:
    """How many times larger the spots, in all, are than with the image plane at its best place;
    inf for parallel light, which has none."""
    spread = sum(measure.spread for measure in measures)
    tilt = sum(measure.tilt for measure in measures)
    slope = sum(measure.slope for measure in measures)
    if spread <= SHARP_MM**2 * len(measures):
        return 1.0
    if slope <= 0.0:
        return math.inf
    best = spread - tilt**2 / slope
    if best <= 0.0:  # ideal lenses, out of focus
        return math.inf
    return math.sqrt(max(1.0, spread / best))


def spots_within_airy_radius(state: OpticalState, spots: Iterable[SpotResult]) -> bool:
    """True if every spot's RMS radius is within its Airy radius."""
    for spot in spots:
        airy_mm = single_airy_radius(state, spot)
        if airy_mm is None or not spot.rms_radius <= airy_mm:
            return False
    return True


# --------------------------------------------------------------- a focus inside glass


def lenses_with_glass(state: OpticalState) -> list[int]:
    """The elements that light could come to a focus inside the glass of."""
    return [
        index
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and not element.is_paraxial and not element.is_black_box
    ]


def depths_of_foci_in_glass(
    state: OpticalState,
    optic: Optic,
    rays_per_field: np.ndarray,
    seen: np.ndarray,
    left_out: frozenset[int] = frozenset(),
) -> np.ndarray:
    """How deep each field's focus is inside each lens (mm), in the latest trace of ``optic``.

    The depth is that below the nearest face; it is below 0 for a focus outside the lens, or for
    light that does not come together enough to count as one, and changes smoothly with the gaps.

    Parameters
    ----------
    state : OpticalState
        The bench ``optic`` was built from.
    optic : optiland.optic.Optic
        The system, just traced.
    rays_per_field : numpy.ndarray
        For each field a row of the numbers, in that trace, of the rays to judge it by.
    seen : numpy.ndarray
        Which rays of the trace count (a mask).
    left_out : frozenset of int
        Elements to leave out.

    Returns
    -------
    numpy.ndarray
        By lens (``lenses_with_glass`` without those left out) and field.
    """
    lenses = [index for index in lenses_with_glass(state) if index not in left_out]
    if not lenses:
        return np.empty((0, len(rays_per_field)))
    points = np.stack(
        [np.asarray(getattr(optic.surfaces, axis), dtype=float)[1:] for axis in "xy"]
    )[:, :, rays_per_field]  # by axis, surface (from the first after the object), field and ray
    lit = np.isfinite(points).all(axis=(0, 1)) & seen[rays_per_field]
    count = np.maximum(lit.sum(axis=1), 1)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.where(lit, values, 0.0).sum(axis=-1) / count

    points = points - mean(points)[..., None]
    squares = mean(points**2).sum(axis=0)  # by surface and field
    widest = np.maximum(squares.max(axis=0), 1e-30)
    depths_mm = []
    for index in lenses:
        first, last = state.surface_range(index)
        lens = state.elements[index]
        assert isinstance(lens, PlacedLens)
        depth_mm = np.full(len(rays_per_field), -np.inf)
        from_front_mm = 0.0
        for surface, face in zip(range(first - 1, last - 1), lens.surfaces_in_use()):
            before, after = squares[surface], squares[surface + 1]
            shared = mean(points[:, surface] * points[:, surface + 1]).sum(axis=0)
            # Along the straight way between the surfaces the mean square is a parabola.
            bend = np.maximum(before + after - 2.0 * shared, 1e-30)
            place = (before - shared) / bend
            narrowest = np.sqrt(np.maximum(0.0, before - place * (before - shared)) / widest)
            focus_mm = from_front_mm + place * face.thickness_after
            here_mm = np.minimum(focus_mm, lens.thickness - focus_mm)
            # Outside this piece of glass the light goes another way, unless it is the end one.
            elsewhere = (place < 0.0) & (surface > first - 1) | (place > 1.0) & (surface < last - 2)
            too_wide = (GLASS_FOCUS_FRACTION - narrowest) * WIDTH_AS_DEPTH_MM
            here_mm = np.where(elsewhere, -np.inf, np.minimum(here_mm, too_wide))
            depth_mm = np.maximum(depth_mm, here_mm)
            from_front_mm += face.thickness_after
        depths_mm.append(np.maximum(depth_mm, -WIDTH_AS_DEPTH_MM))
    return np.array(depths_mm)


# ------------------------------------------------------------------------ the check


def check_design(state: OpticalState, request: DesignRequest) -> DesignCheck:
    """Measure a design against a request (``design_request.checked_request`` has passed)."""
    spots = trace_fast(state).spots
    magnification = math.nan
    if request.goal == COLLIMATE:
        outputs = [
            compute_collimation(replace(state, selected_field_index=number))
            for number in range(len(state.fields))
        ]
        quality = _rms([output.divergence_urad for output in outputs])
        task = collimated_target(quality)
        if request.task == EXPAND:
            magnification = abs(outputs[field_nearest_axis(state)].diameter_ratio)
    else:
        quality = _rms([float(spot.rms_radius) * 1e3 for spot in spots])
        task = focused_target(_blur(state, spots))
        if request.task == RELAY:
            # At the wavelength of the same field, whichever is selected.
            one = replace(state, selected_field_index=field_nearest_axis(state))
            summary = system_summary(one, build_optic(one))
            if summary is not None and summary.magnification is not None:
                magnification = abs(summary.magnification)
    length_mm = total_length_mm(state, request)
    targets = []
    if request.magnification is not None:
        targets.append(magnification_target(request, magnification))
    if request.longest_mm is not None:
        targets.append(length_target(request, length_mm))
    return DesignCheck(
        quality=quality,
        quality_unit=request.quality_unit,
        task=task,
        targets=tuple(targets),
        rays_through=tuple(int(spot.pattern_rays_through) for spot in spots),
        rays_launched=tuple(drawn_rays_launched(state, light) for light in state.fields),
        glass_foci=_traced_glass_foci(state),
        magnification=magnification,
        length_mm=length_mm,
    )


def _rms(values: Sequence[float]) -> float:
    """The root mean square; NaN if any is."""
    return float(np.sqrt(np.mean(np.square(values))))


def _blur(state: OpticalState, spots: list[SpotResult]) -> float:
    """``blur_of_spots`` of a design's spots; NaN if a field's light does not get through."""
    if any(spot.measuring_ray_count < 1 for spot in spots):
        return math.nan
    measures = [
        measure_focus(
            state, spot.position_x, spot.position_y, spot.slope_x, spot.slope_y, spot.weight
        )
        for spot in spots
    ]
    return blur_of_spots(measures, lambda: spots_within_airy_radius(state, spots))


def _traced_glass_foci(state: OpticalState) -> frozenset[int]:
    """The lenses with a focus inside their glass, of a design traced for it."""
    optic = build_optic(state)
    pattern = quadrature_pupil()
    traced = trace_rays(
        optic, join_rays(launch_fields(state, state.fields, optic, pattern.x, pattern.y))
    )
    rays = np.arange(len(state.fields) * pattern.size).reshape(len(state.fields), -1)
    depths_mm = depths_of_foci_in_glass(state, optic, rays, transmitted(traced))
    lenses = np.array(lenses_with_glass(state), dtype=int)
    return frozenset(lenses[(depths_mm > 0.0).any(axis=1)].tolist())
