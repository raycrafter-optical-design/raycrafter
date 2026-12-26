"""The full check of a design against a ``DesignRequest`` (#593): how good it is, which targets it
meets, and whether it keeps the limits.

The search for the gaps (``gap_search``) uses a quick trace of its own; what is reported, and
whether a result is better than the design it started from, is decided here, with the same
numbers as the rest of RayCrafter gives: the spots of ``analysis.trace_fast`` and
``collimation.compute_collimation``. It has no Qt code.

Which design is better
----------------------
``DesignCheck.order`` compares two designs: first by how far each is from doing its task (0 if it
does), then by how far it is from its other targets, then by its quality.

In focus
--------
A design that is to focus does so if moving the image plane alone would not make the spots
(their RMS over the fields) less than 1 / FOCUS_FACTOR of what they are, or they are within the Airy
radius already; and if the light is narrower there than half its width at the last lens.

A focus inside glass
--------------------
A field has one in a lens if its light is narrowest between two surfaces of that lens, and there
less than GLASS_FOCUS_FRACTION of its greatest width anywhere (RMS radii, from real rays). Ideal
lenses have no glass, and what happens inside a black box is not known, so both are left out.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, replace

import numpy as np
from optiland.optic import Optic

from raycrafter.core import focusing
from raycrafter.core.analysis import system_summary, trace_fast, transmitted
from raycrafter.core.collimation import COLLIMATED_DIVERGENCE_URAD, compute_collimation
from raycrafter.core.design_request import EXPAND, DesignRequest
from raycrafter.core.gap_optimisation import COLLIMATE, FOCUS
from raycrafter.core.optic_builder import build_optic
from raycrafter.core.ray_launch import join_rays, launch_fields, trace_rays
from raycrafter.core.spot_pupil import quadrature_pupil
from raycrafter.core.spots import SpotResult, drawn_rays_launched, single_airy_radius
from raycrafter.core.state import BeamField, OpticalState, PlacedLens

LENGTH_TOLERANCE_MM = 0.01  # the longest length may be exceeded by this much
FOCUS_FACTOR = 2.0
GLASS_FOCUS_FRACTION = 0.1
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
        """The target in words, e.g. "magnification: 2.41x, not within 0.03x of 3x"."""
        if self.name == COLLIMATED:
            verdict = "within" if self.met else "more than"
            return f"{self.name}: RMS angle {self.reached:.4g} µrad, {verdict} {self.wanted:g} µrad"
        if self.name == FOCUSED:
            if self.met:
                return f"{self.name}: yes"
            return f"{self.name}: no, the light does not come to a focus on the image plane"
        if self.name == LENGTH:
            verdict = "within" if self.met else "more than"
            return f"{self.name}: {self.reached:.2f} mm, {verdict} {self.wanted:g} mm"
        verdict = "within" if self.met else "not within"
        return (
            f"{self.name}: {self.reached:.4g}x, {verdict} {self.tolerance:.3g}x of {self.wanted:g}x"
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
    """

    quality: float
    quality_unit: str
    task: TargetResult
    targets: tuple[TargetResult, ...]
    rays_through: tuple[int, ...]
    rays_launched: tuple[int, ...]
    glass_foci: frozenset[int]

    @property
    def missed(self) -> tuple[TargetResult, ...]:
        """The targets that are not met, the task's own first."""
        return tuple(target for target in (self.task, *self.targets) if not target.met)

    @property
    def order(self) -> tuple[float, float, float]:
        """What designs are compared by: the smaller, the better (see the module docstring)."""
        others = sum(target.miss for target in self.targets)
        return order_of(self.task.miss, others, self.quality)

    def keeps_limits_of(self, start: DesignCheck) -> bool:
        """True if no field loses light that got through in ``start``, and no focus is inside
        glass where there was none."""
        loses_light = any(
            now < before for now, before in zip(self.rays_through, start.rays_through, strict=True)
        )
        return not loses_light and self.glass_foci <= start.glass_foci


def order_of(task_miss: float, other_misses: float, quality: float) -> tuple[float, float, float]:
    """``DesignCheck.order``, from its parts; what could not be measured is the worst."""
    if not math.isfinite(quality):
        return (math.inf, math.inf, math.inf)
    return (
        task_miss if math.isfinite(task_miss) else math.inf,
        other_misses if math.isfinite(other_misses) else math.inf,
        quality,
    )


# ------------------------------------------------------------------ the targets


def collimated_target(quality_urad: float) -> TargetResult:
    """Whether the light leaving the last lens is collimated."""
    limit = COLLIMATED_DIVERGENCE_URAD
    return TargetResult(COLLIMATED, limit, quality_urad, 0.0, "µrad", _over(quality_urad, limit))


def focused_target(blur: float) -> TargetResult:
    """Whether the light is in focus, given how many times larger the spots are than at their
    best focus (``blur_of_focus``)."""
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
    miss = _over(reached_mm - request.longest_mm, LENGTH_TOLERANCE_MM)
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
    """The field whose magnification counts: the first of those nearest the axis."""
    if state.has_finite_object:
        return 0  # the paraxial magnification is that of them all
    angles = [
        field.angle_to_axis_deg if isinstance(field, BeamField) else 0.0 for field in state.fields
    ]
    return int(np.argmin(angles))


def is_narrowed(width_mm: float, width_at_last_lens_mm: float) -> bool:
    """True if the light is brought together enough for a focus: an image plane just behind the
    last lens may be as near the best place as can be, and still have the whole beam on it."""
    return width_mm <= focusing.FOCUS_SHRINK * width_at_last_lens_mm


def blur_of_focus(moments: np.ndarray) -> float:
    """How many times larger the spots are than with the image plane at its best place.

    ``moments`` has a row for each field: the variances of its rays' positions (mm^2), their
    covariance with the slopes (mm), and the variance of the slopes, each summed over x and y.
    With the plane moved by d the spots' mean square is a parabola in d. inf for parallel
    light, which has no focus.
    """
    spread, tilt, slope = moments.sum(axis=0)
    if spread <= SHARP_MM**2 * len(moments):
        return 1.0
    if slope <= 0.0:
        return math.inf
    best = spread - tilt**2 / slope
    if best <= 0.0:  # ideal lenses, out of focus
        return math.inf
    return math.sqrt(max(1.0, spread / best))


def moments_of(
    x: np.ndarray, y: np.ndarray, slope_x: np.ndarray, slope_y: np.ndarray, weights: np.ndarray
) -> np.ndarray:
    """One field's row for ``blur_of_focus``."""
    share = weights / weights.sum()
    x, y = x - x @ share, y - y @ share
    slope_x, slope_y = slope_x - slope_x @ share, slope_y - slope_y @ share
    return np.array(
        [
            (x * x + y * y) @ share,
            (x * slope_x + y * slope_y) @ share,
            (slope_x**2 + slope_y**2) @ share,
        ]
    )


# --------------------------------------------------------------- a focus inside glass


def glass_foci(
    state: OpticalState, optic: Optic, rays_per_field: np.ndarray, through: np.ndarray
) -> frozenset[int]:
    """The elements inside whose glass a field of the latest trace of ``optic`` has a focus.

    ``rays_per_field`` has a row for each field: the numbers, in that trace, of the rays to judge
    it by. Those that did not get through (``through``, one for each ray traced) are left out.
    """
    glass = [
        (index, *state.surface_range(index))
        for index, element in enumerate(state.elements)
        if isinstance(element, PlacedLens) and not element.is_paraxial and not element.is_black_box
    ]
    if not glass:
        return frozenset()
    points = np.stack(
        [np.asarray(getattr(optic.surfaces, axis), dtype=float)[1:] for axis in "xy"]
    )[:, :, rays_per_field]  # by axis, surface (from the first after the object), field and ray
    lit = np.isfinite(points).all(axis=(0, 1)) & through[rays_per_field]
    count = np.maximum(lit.sum(axis=1), 1)

    def mean(values: np.ndarray) -> np.ndarray:
        return np.where(lit, values, 0.0).sum(axis=-1) / count

    points = points - mean(points)[..., None]
    squares = mean(points**2).sum(axis=0)  # by surface and field
    widest = squares.max(axis=0)
    found = set()
    for index, first, last in glass:
        for surface in range(first - 1, last - 1):
            before, after = squares[surface], squares[surface + 1]
            shared = mean(points[:, surface] * points[:, surface + 1]).sum(axis=0)
            # Along the straight way between the surfaces the mean square is a parabola.
            bend = before + after - 2.0 * shared
            with np.errstate(divide="ignore", invalid="ignore"):
                place = (before - shared) / bend
                narrowest = before - (before - shared) ** 2 / bend
            inside = (place > 0.0) & (place < 1.0)
            if (inside & (narrowest < GLASS_FOCUS_FRACTION**2 * widest)).any():
                found.add(index)
    return frozenset(found)


# ------------------------------------------------------------------------ the check


def check_design(state: OpticalState, request: DesignRequest) -> DesignCheck:
    """Measure a design against a request (``design_request.checked_request`` has passed)."""
    spots = trace_fast(state).spots
    targets = []
    if request.goal == COLLIMATE:
        outputs = [
            compute_collimation(replace(state, selected_field_index=number))
            for number in range(len(state.fields))
        ]
        quality = _rms([output.divergence_urad for output in outputs])
        task = collimated_target(quality)
        if request.task == EXPAND and request.magnification is not None:
            ratio = outputs[field_nearest_axis(state)].diameter_ratio
            targets.append(magnification_target(request, ratio))
    else:
        quality = _rms([float(spot.rms_radius) * 1e3 for spot in spots])
        task = focused_target(_blur(state, spots))
        if request.magnification is not None:
            summary = system_summary(state, build_optic(state))
            reached = math.nan if summary is None else summary.magnification
            targets.append(magnification_target(request, math.nan if reached is None else reached))
    if request.longest_mm is not None:
        targets.append(length_target(request, total_length_mm(state, request)))
    return DesignCheck(
        quality=quality,
        quality_unit=request.quality_unit,
        task=task,
        targets=tuple(targets),
        rays_through=tuple(int(spot.pattern_rays_through) for spot in spots),
        rays_launched=tuple(drawn_rays_launched(state, light) for light in state.fields),
        glass_foci=_traced_glass_foci(state),
    )


def _rms(values: Sequence[float]) -> float:
    """The root mean square; NaN if any is."""
    return float(np.sqrt(np.mean(np.square(values))))


def _blur(state: OpticalState, spots: list[SpotResult]) -> float:
    """``blur_of_focus`` of the spots, 1 if they are within the Airy radius; inf if the light is
    not brought together at all."""
    if any(spot.measuring_ray_count < 1 for spot in spots):
        return math.nan
    for spot in spots:
        widest_mm = 2.0 * float(np.hypot(*_centred(spot)).max())
        if not is_narrowed(widest_mm, focusing.beam_width_at_last_lens_mm(state, spot)):
            return math.inf
    airy_radii_mm = [single_airy_radius(state, spot) for spot in spots]
    if all(
        airy_mm is not None and spot.rms_radius <= airy_mm
        for airy_mm, spot in zip(airy_radii_mm, spots, strict=True)
    ):
        return 1.0
    return blur_of_focus(
        np.array(
            [
                moments_of(
                    spot.position_x, spot.position_y, spot.slope_x, spot.slope_y, spot.weight
                )
                for spot in spots
            ]
        )
    )


def _centred(spot: SpotResult) -> tuple[np.ndarray, np.ndarray]:
    """The x and y (mm) of a spot's rays from its centroid."""
    share = spot.weight / spot.weight.sum()
    return (
        spot.position_x - spot.position_x @ share,
        spot.position_y - spot.position_y @ share,
    )


def _traced_glass_foci(state: OpticalState) -> frozenset[int]:
    """``glass_foci`` of a design, traced for it."""
    optic = build_optic(state)
    pattern = quadrature_pupil()
    traced = trace_rays(
        optic, join_rays(launch_fields(state, state.fields, optic, pattern.x, pattern.y))
    )
    rays = np.arange(len(state.fields) * pattern.size).reshape(len(state.fields), -1)
    return glass_foci(state, optic, rays, transmitted(traced))
