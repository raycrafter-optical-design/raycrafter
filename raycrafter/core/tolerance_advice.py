"""What a tolerance analysis means for whoever builds the design (#252).

``advise`` turns a ``tolerance_analyses.ToleranceResult`` into the verdict of the report: how
good a real build will be, which errors must be held tighter than assumed, which need care
and which are relaxed, how much the chosen gaps must be shimmed by, and what the build errors
do to the focal plane and to where the image is. The report words it; scripts and agents get
the same numbers from ``ToleranceAdvice.to_dict``.

**Quality.** With a Monte Carlo, from its builds: the median build and the build that 9 in 10
are at least as good as (the 10th percentile). Without one, it is only estimated, from the
sensitivities: the design's worst Strehl ratio less the root-sum-square of each error's loss
at its tolerance (x and y errors each counted), a cautious figure for a build near the worst
of the usual ones. Both percentiles are given that one value.

**Holders.** Each error's limit (the size at which the worst Strehl ratio has dropped by the
allowed loss) against its tolerance: **must** if the limit is below the tolerance, **care**
if it is within ``CARE_FACTOR`` times it, **relaxed** otherwise or if no limit was found.

**Shims.** A gap is worth making adjustable (``ShimAdvice.helps``) if setting it wins at least
``WORTH_STREHL`` of Strehl ratio in the median or the 9-in-10 build, or as large a share of
diffraction-limited builds, over the same builds with refocus alone, and that gain is not chance:
it is above 0 in 97.5 % of the ways of drawing the builds again (``_is_beyond_chance``, #641).
Where many builds put it at the end of the range it may be set in, its range is that limit, not what they need
(``ShimAdvice.runs_to_limit``).

**A design blurred before any error** (``ToleranceAdvice.design_is_blurred``): below
``LEAST_STREHL_TO_JUDGE``, or the allowed loss, its Strehl ratio has nothing left to lose, so no
error reaches a limit and every one comes out relaxed. That says nothing of the errors.

It has no Qt code.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np

from raycrafter.core.tolerance_adjustments import WORTH_STREHL
from raycrafter.core.tolerance_analyses import TWIN_OF, HolderLimit, ToleranceResult

DIFFRACTION_LIMITED_STREHL = 0.8  # Marechal's criterion
REDRAWS = 1000  # of the builds, to tell what a shim wins from chance (``_is_beyond_chance``)
CARE_FACTOR = 2.0  # a limit within this many times the tolerance needs care
# Below this the image is far from its diffraction limit, and the ratio says little of its quality.
LEAST_STREHL_TO_JUDGE = 0.1
# The words for the quality of the 9-in-10 build: at least each Strehl ratio.
QUALITY_WORDS = (
    (0.9, "excellent"),
    (DIFFRACTION_LIMITED_STREHL, "good"),
    (0.6, "fair"),
    (0.0, "poor"),
)
# With more builds than this at the end of a gap's range, the 95 % range is that limit.
MOST_AT_LIMIT = 0.05
LIGHT_LOSS_TO_NAME = 0.01  # of the light: less than this is not worth a word
MUST, CARE, RELAXED = "must", "care", "relaxed"


@dataclass
class HolderAdvice:
    """One lens's error, its tolerance, its limit and what to do about it."""

    element_index: int
    lens: str
    error: str  # a name of ``perturbation.ERROR_KINDS``; "decentre_x_mm" stands for x and y
    both_axes: bool  # True on a round design: the advice is for x and y alike
    tolerance: float
    limit: float | None
    strehl_change: float  # at the tolerance, with compensators
    status: str  # MUST, CARE or RELAXED
    # An angle of a mirror (#642): what fine alignment leaves of it; None for every other error
    fine_tolerance: float | None = None

    @property
    def is_met_by_fine_alignment(self) -> bool:
        """True for an error over its limit as assumed, but within it after fine alignment."""
        return (
            self.fine_tolerance is not None
            and self.limit is not None
            and self.fine_tolerance <= self.limit < self.tolerance
        )


@dataclass
class ShimAdvice:
    """How far one compensator gap is moved over the simulated builds."""

    gap_index: int
    name: str
    nominal_mm: float
    range_90_mm: tuple[float, float]  # the 5th and 95th percentiles of the change
    largest_90_mm: float  # the change that covers 90 % of builds, either way
    largest_95_mm: float
    # With every shim less with refocus alone: the share of diffraction-limited builds, and the
    # Strehl ratio of the median build and of the one that 9 in 10 are at least as good as.
    yield_gain: float
    median_gain: float
    nine_in_ten_gain: float
    helps: bool  # False: it wins too little, so it need not be adjustable
    at_limit_share: float  # builds that put it at the end of the range it may be set in

    @property
    def runs_to_limit(self) -> bool:
        """True if so many builds ended at the limit that ``largest_95_mm`` is that limit."""
        return self.at_limit_share > MOST_AT_LIMIT


@dataclass
class ToleranceAdvice:
    """The verdict of a tolerance analysis (see the module docstring)."""

    design_strehl: float
    median_strehl: float
    nine_in_ten_strehl: float  # 9 builds in 10 are at least this good
    diffraction_limited_share: float | None  # None without a Monte Carlo
    from_monte_carlo: bool
    quality: str  # a word of QUALITY_WORDS
    # True: too blurred without any error for a loss of Strehl ratio to say which errors matter, so
    # the holders' statuses mean nothing
    design_is_blurred: bool = False
    holders: list[HolderAdvice] = field(default_factory=list)
    shims: list[ShimAdvice] = field(default_factory=list)
    # As ``nine_in_ten_strehl`` and ``median_strehl``, after fine alignment of the mirrors (#642); NaN
    # where that was not simulated
    fine_nine_in_ten: float = float("nan")
    fine_median: float = float("nan")
    # True: each scan point was judged at its own best focus, so that field curvature and tilt do
    # not count; False: all on one flat plane (#646)
    ignores_field_curvature: bool = False
    # As ``nine_in_ten_strehl`` and ``median_strehl``, judged the other way of those two
    other_way_nine_in_ten: float = float("nan")
    other_way_median: float = float("nan")
    # How far the best foci of the scan spread in the sample in 9 builds in 10 (um), however it is
    # judged; NaN where no mirror scans (``focal_bow``)
    bow_at_sample_90_um: float = float("nan")
    focal_tilt_90_mrad: float = float("nan")
    edge_defocus_90_um: float = float("nan")  # what that tilt puts the edge of the field out
    focal_flatness_design_um: float = float("nan")
    focal_flatness_90_um: float = float("nan")
    axis_shift_90_um: float = float("nan")
    axis_angle_90_deg: float = float("nan")
    scale_change_90_percent: float = float("nan")
    # The focus travel (the image plane moved from where the build puts it) that 90 % need.
    refocus_range_90_um: tuple[float, float] = (float("nan"), float("nan"))
    half_field_mm: float = float("nan")
    # The share of its light that the worst field gets past the rims: as designed, in the median
    # build and in the one that 9 in 10 are at least as good as (#611).
    design_through: float = float("nan")
    median_through: float = float("nan")
    nine_in_ten_through: float = float("nan")

    @property
    def loses_light(self) -> bool:
        """True if real builds lose light at a rim that the design does not."""
        return self.design_through - self.nine_in_ten_through >= LIGHT_LOSS_TO_NAME

    def of_status(self, status: str) -> list[HolderAdvice]:
        """The holders' advice of one status (MUST, CARE or RELAXED), costliest first."""
        chosen = [advice for advice in self.holders if advice.status == status]
        return sorted(chosen, key=lambda advice: advice.strehl_change)

    def to_dict(self) -> dict:
        """The verdict in plain numbers (NaN as None), for scripts and agents."""
        return _plain(asdict(self))


def advise(result: ToleranceResult) -> ToleranceAdvice:
    """The verdict of a tolerance analysis (see the module docstring)."""
    design = result.nominal_compensated
    monte_carlo = result.monte_carlo
    if monte_carlo is not None and monte_carlo.builds:
        p10, p50, _p90 = monte_carlo.percentiles(monte_carlo.worst_strehl)
        share: float | None = monte_carlo.share_at_least(DIFFRACTION_LIMITED_STREHL)
    else:
        losses = [min(row.strehl_change, 0.0) for row in result.sensitivity]
        p50 = p10 = max(design.worst_strehl - math.sqrt(sum(loss**2 for loss in losses)), 0.0)
        share = None
    advice = ToleranceAdvice(
        design_strehl=design.worst_strehl,
        median_strehl=p50,
        nine_in_ten_strehl=p10,
        diffraction_limited_share=share,
        from_monte_carlo=share is not None,
        quality=next(word for lowest, word in QUALITY_WORDS if p10 >= lowest),
        design_is_blurred=design.worst_strehl
        < max(LEAST_STREHL_TO_JUDGE, result.tolerance_set["strehl_drop"]),
        holders=_holders(result),
        focal_flatness_design_um=design.focal_flatness_um,
        half_field_mm=design.half_field_mm,
        design_through=design.worst_through,
        ignores_field_curvature=result.grid.own_focus,
    )
    if share is None or monte_carlo is None:
        return advice
    advice.shims = _shims(result)
    advice.nine_in_ten_through = _percentile(monte_carlo.worst_through, 10)
    advice.median_through = _percentile(monte_carlo.worst_through, 50)
    if result.fine_alignment is not None:
        advice.fine_nine_in_ten = _percentile(result.fine_alignment.worst_strehl, 10)
        advice.fine_median = _percentile(result.fine_alignment.worst_strehl, 50)
    advice.other_way_nine_in_ten = _percentile(monte_carlo.other_way_strehl, 10)
    advice.other_way_median = _percentile(monte_carlo.other_way_strehl, 50)
    bow_mm = _percentile(monte_carlo.focal_pv_um, 90) / 1000.0
    advice.bow_at_sample_90_um = bow_mm * result.sample_um_per_mm
    tilt = _largest_90(monte_carlo.focal_tilt_mrad)
    advice.focal_tilt_90_mrad = tilt
    advice.edge_defocus_90_um = tilt * design.half_field_mm  # mrad x mm = um
    advice.focal_flatness_90_um = _percentile(monte_carlo.focal_flatness_um, 90)
    advice.axis_shift_90_um = _percentile(monte_carlo.axis_image_um, 90)
    advice.axis_angle_90_deg = _largest_90(monte_carlo.axis_angle_deg)
    advice.scale_change_90_percent = _largest_90(monte_carlo.scale_change_percent)
    advice.refocus_range_90_um = (
        _percentile(monte_carlo.refocus_um, 5),
        _percentile(monte_carlo.refocus_um, 95),
    )
    return advice


def _holders(result: ToleranceResult) -> list[HolderAdvice]:
    """Each error's advice; on a round design a y error is left out, its x twin standing for
    both."""
    rows = {(row.term.element_index, row.term.error): row for row in result.sensitivity}
    twins_found = {
        (limit.term.element_index, TWIN_OF[limit.term.error])
        for limit in result.holder_limits
        if limit.from_twin
    }
    advice = []
    for limit in result.holder_limits:
        if limit.from_twin:
            continue
        key = (limit.term.element_index, limit.term.error)
        advice.append(
            HolderAdvice(
                element_index=limit.term.element_index,
                lens=result.name_of(limit.term.element_index),
                error=limit.term.error,
                both_axes=key in twins_found,
                tolerance=limit.term.tolerance,
                limit=limit.limit,
                strehl_change=rows[key].strehl_change,
                status=_status(limit),
                fine_tolerance=limit.term.fine_tolerance,
            )
        )
    return advice


def _status(limit: HolderLimit) -> str:
    if limit.limit is None:
        return RELAXED
    if limit.limit < limit.term.tolerance:
        return MUST
    return CARE if limit.limit < CARE_FACTOR * limit.term.tolerance else RELAXED


def _shims(result: ToleranceResult) -> list[ShimAdvice]:
    monte_carlo = result.monte_carlo
    assert monte_carlo is not None
    gain = median_gain = nine_in_ten_gain = 0.0
    helps = True  # not known without the builds with refocus alone
    if monte_carlo.refocus_only_worst_strehl is not None:
        gain = monte_carlo.share_at_least(DIFFRACTION_LIMITED_STREHL) - monte_carlo.share_at_least(
            DIFFRACTION_LIMITED_STREHL, refocus_only=True
        )
        with_shims = monte_carlo.percentiles(monte_carlo.worst_strehl)
        without = monte_carlo.percentiles(monte_carlo.refocus_only_worst_strehl)
        nine_in_ten_gain, median_gain = with_shims[0] - without[0], with_shims[1] - without[1]
        gains = _gains(monte_carlo.worst_strehl, monte_carlo.refocus_only_worst_strehl)
        helps = _is_beyond_chance(
            gains, monte_carlo.worst_strehl, monte_carlo.refocus_only_worst_strehl
        )
    shims = []
    for number, gap_index in enumerate(result.compensator_gaps):
        changes = monte_carlo.gap_changes_mm[:, number]
        at_limit = monte_carlo.gaps_at_limit
        shims.append(
            ShimAdvice(
                gap_index=gap_index,
                name=result.gap_name(gap_index),
                nominal_mm=result.gap_lengths_mm[number],
                range_90_mm=(_percentile(changes, 5), _percentile(changes, 95)),
                largest_90_mm=_percentile(np.abs(changes), 90),
                largest_95_mm=_percentile(np.abs(changes), 95),
                yield_gain=gain,
                median_gain=median_gain,
                nine_in_ten_gain=nine_in_ten_gain,
                helps=helps,
                at_limit_share=0.0 if at_limit is None else float(np.mean(at_limit[:, number])),
            )
        )
    return shims


def _gains(shimmed: np.ndarray, refocused: np.ndarray) -> np.ndarray:
    """What the shims win: in the 9-in-10 build, the median, and the share diffraction-limited.
    The builds are along the last axis."""

    def measures(strehl: np.ndarray) -> np.ndarray:
        return np.stack(
            [
                np.percentile(strehl, 10, axis=-1),
                np.median(strehl, axis=-1),
                np.mean(strehl >= DIFFRACTION_LIMITED_STREHL, axis=-1),
            ]
        )

    return measures(shimmed) - measures(refocused)


def _is_beyond_chance(gains: np.ndarray, shimmed: np.ndarray, refocused: np.ndarray) -> bool:
    """True if one of ``gains`` is worth having and would be there with other builds too: the
    builds are drawn again from themselves (a bootstrap), each with its two Strehl ratios."""
    generator = np.random.default_rng(0)  # the same report every time
    drawn_gains = []
    for _redraw in range(REDRAWS):  # one by one: together 20,000 builds take 500 MB
        drawn = generator.integers(0, len(shimmed), len(shimmed))
        drawn_gains.append(_gains(shimmed[drawn], refocused[drawn]))
    least = np.percentile(drawn_gains, 2.5, axis=0)
    return bool(np.any((gains >= WORTH_STREHL) & (least > 0.0)))


def _percentile(values: np.ndarray, percent: float) -> float:
    finite = values[np.isfinite(values)]
    return float(np.percentile(finite, percent)) if finite.size else float("nan")


def _largest_90(values: np.ndarray) -> float:
    """The size that 90 % of the values are within, either way."""
    return _percentile(np.abs(values), 90)


def _plain(value):
    """A structure with NaN turned to None and tuples to lists, for JSON."""
    if isinstance(value, dict):
        return {key: _plain(each) for key, each in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(each) for each in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def result_and_advice(result: ToleranceResult) -> dict:
    """A tolerance analysis's every number and its verdict, in plain numbers (JSON-ready): what
    scripts and agents are given (``ToleranceResult.to_dict`` with ``advice`` added)."""
    return result.to_dict() | {"advice": advise(result).to_dict()}
