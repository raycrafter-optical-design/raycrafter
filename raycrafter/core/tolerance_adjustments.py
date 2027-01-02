"""Which parts to make adjustable, and how good a build is once they are set (#642).

A tolerance is an **alignment error**: what is left of a part's error once it has been mounted and,
if it can be, adjusted. The Monte Carlo therefore judges parts that stay where their mounts put them.
``plan_adjustments`` asks what the same kind of builds reach if a few parts can be set afterwards, by
looking at the image.

**What can be set.** The tip and tilt of a mirror (one kinematic mount), its turn about the light, a
lens across the axis (one x-y mount), and a gap; not a lens or a gap inside an assembly, which holds
them. An ideal lens only stands for a real one, so it is not offered.

**From the least upward.** Starting from the focus alone, the adjustment that raises the builds most
(the mean of the median and of what 9 in 10 reach) is added, then the next beside it, while one adds
at least ``WORTH_STREHL``, up to ``MOST_ADJUSTMENTS``. All are compared on the same ``BUILDS`` builds
with ``build_model``, each set where the mean square wavefront error over the fields is least.

**The Strehl ratios given are traced**, on the first ``TRACED_BUILDS`` of those builds, set as the
model says, with ``tolerancing.evaluate_build``: the model leaves out how one error changes what
another does, and is only trusted to choose.

**What it assumes**: that the aberrations of every field are measured perfectly. A real alignment ends a
little short of this. ``Adjustment.precision`` is how finely each must be set, all the others at their
best, to lose no more than ``SLACK_STREHL``.

It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import asdict, dataclass, field

import numpy as np

from raycrafter.core.assembly_errors import body_index
from raycrafter.core.build_model import MANY_RAYS, BuildModel, imaging_model
from raycrafter.core.evaluation_plane import evaluation_z
from raycrafter.core.gaps import air_gaps, touching_gap_mm
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.sealed_parts import sealed_indices
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tolerance_terms import build_name, error_terms
from raycrafter.core.tolerancing import (
    GAP_SEARCH_SPAN_MM,
    MIN_COMPENSATOR_GAP_MM,
    FieldGrid,
    evaluate_build,
)
from raycrafter.core.work_sharing import in_order

BUILDS = 300  # compared with the fast model
TRACED_BUILDS = 40  # of them, traced at each step
WORTH_STREHL = 0.02  # an adjustment that adds less is not worth making
MOST_ADJUSTMENTS = 4
# One that adds less than this by the model is not traced: it will not reach ``WORTH_STREHL``
HOPELESS_STREHL = WORTH_STREHL / 2.0
SLACK_STREHL = 0.01  # what the coarse setting of one adjustment may cost
LOW_PERCENT = 10.0  # 9 builds in 10 are better
TRAVEL_PERCENT = 95.0  # the travel given is enough for this share of the builds
ANGLE_SPAN_DEG = 1.0  # how far a mirror is turned at most, either way
CENTRING_SPAN_MM = 1.0
# The settings tried for ``Adjustment.precision``, coarsest first
ANGLE_PRECISIONS_DEG = tuple(minutes / 60.0 for minutes in (10, 5, 3, 2, 1, 0.5, 0.2, 0.1))
LENGTH_PRECISIONS_MM = (0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)

TIP_TILT, TURN, CENTRING, GAP = "tip and tilt", "turn", "centring", "gap"
_ERRORS_OF = {
    TIP_TILT: ("tilt_x_deg", "tilt_y_deg"),
    TURN: ("turn_deg",),
    CENTRING: ("decentre_x_mm", "decentre_y_mm"),
    GAP: ("gap_mm",),
}
Trace = Callable[[dict[int, ElementErrors]], float]


@dataclass
class Adjustment:
    """One adjustment worth making, and the builds with it and those before it.

    Attributes
    ----------
    element_index : int
        The part, or for a gap the one in front of it.
    part : str
        Its name; for a gap those either side.
    kind : str
        ``TIP_TILT``, ``TURN``, ``CENTRING`` or ``GAP``.
    travel, precision : float
        How far it must go, either way, and how finely it must be set (degrees or mm).
    nine_in_ten_strehl, median_strehl : float
        The worst Strehl ratio over the field that 9 builds in 10 reach, and the median.
    """

    element_index: int
    part: str
    kind: str
    travel: float
    precision: float
    nine_in_ten_strehl: float
    median_strehl: float
    travel_is_limit: bool = False  # it went as far as was tried: more may be needed

    @property
    def is_angle(self) -> bool:
        """True if ``travel`` and ``precision`` are in degrees, False for mm."""
        return self.kind in (TIP_TILT, TURN)


@dataclass
class AdjustmentPlan:
    """What to make adjustable (module docstring). ``adjustments`` is empty if none is worth it.
    The two Strehl ratios are those of the same builds with the focus alone set."""

    builds: int  # traced
    focus_only_nine_in_ten: float
    focus_only_median: float
    adjustments: list[Adjustment] = field(default_factory=list)

    def to_dict(self) -> dict:
        """The plan in plain values, for scripts and agents."""
        return asdict(self) | {"assumes": "the aberrations of every field are measured perfectly"}


@dataclass
class _Choice:
    """Something that could be made adjustable."""

    element_index: int
    part: str
    kind: str
    columns: list[int]  # of the model's coordinates
    lowest: float
    highest: float


def plan_adjustments(
    state: OpticalState,
    grid: FieldGrid,
    progress: Callable[[str], None] = lambda text: None,
) -> AdjustmentPlan | None:
    """What to make adjustable in a design with an image, or None where this cannot say.

    That is: a separate evaluation plane, light sent back through the same parts, an object that is
    focused too (``FieldGrid.sets_object``), which the fast model does not describe, or a design with
    nothing to adjust.

    Parameters
    ----------
    state : OpticalState
        The design, with its tolerance set.
    grid : FieldGrid
        ``tolerancing.field_grid``'s.
    progress : callable
        Told what is being done, before each traced build too; it may raise to stop the work.
    """
    if evaluation_z(state) is not None or state.return_passes or grid.sets_object:
        return None
    progress("What to make adjustable")
    terms = error_terms(state, [])
    if not terms:
        return None
    try:
        model = imaging_model(state, grid, terms, [])
        if model.is_cut:
            model = imaging_model(state, grid, terms, [], MANY_RAYS)
    except ValueError:  # an error at its tolerance blocks a field, or cannot be made
        return None
    choices = _choices(state, model)
    if not choices:
        return None
    # No more than the analysis asks for, so that a quick run stays quick
    traced_builds = min(TRACED_BUILDS, max(state.tolerances.monte_carlo_builds, 1))
    generator = np.random.default_rng(state.tolerances.seed)
    errors = model.draw(BUILDS, generator)

    def traced(settled: np.ndarray) -> tuple[float, float]:
        builds = [_as_errors(model, row) for row in settled[:traced_builds]]
        strehls = []
        progress("What to make adjustable")
        for strehl in in_order(_traced_strehl, (state, grid), builds):
            strehls.append(strehl)
            progress("What to make adjustable")
        return _low_and_median(np.array(strehls))

    before = traced(errors)
    plan = AdjustmentPlan(traced_builds, *before)
    chosen: list[_Choice] = []
    while len(chosen) < MOST_ADJUSTMENTS:
        left = [choice for choice in choices if choice not in chosen]
        if not left:
            break
        progress("What to make adjustable")
        merits = [
            sum(_low_and_median(model.worst_strehl(_settled(model, errors, [*chosen, each]))[0]))
            for each in left
        ]
        best = left[int(np.argmax(merits))]
        without = model.worst_strehl(_settled(model, errors, chosen))[0]
        if (max(merits) - sum(_low_and_median(without))) / 2.0 < HOPELESS_STREHL:
            break
        settled = _settled(model, errors, [*chosen, best])
        after = traced(settled)
        if (sum(after) - sum(before)) / 2.0 < WORTH_STREHL:
            break
        chosen.append(best)
        before = after
        plan.adjustments.append(
            Adjustment(best.element_index, best.part, best.kind, 0.0, 0.0, *after)
        )
    if chosen:
        _add_travel_and_precision(plan, model, errors, chosen, generator)
    return plan


def _choices(state: OpticalState, model: BuildModel) -> list[_Choice]:
    """All that could be set: only what has an error of its own."""
    choices = []
    fixed_gaps = {gap.element_index for gap in air_gaps(state) if gap.in_assembly}
    for index, element in enumerate(state.elements):
        if isinstance(element, PlacedMirror):
            kinds = {TIP_TILT: ANGLE_SPAN_DEG, TURN: ANGLE_SPAN_DEG}
        elif (
            isinstance(element, PlacedLens)
            and not element.is_paraxial
            and not {index - 1, index} & fixed_gaps  # its assembly holds it
        ):
            kinds = {CENTRING: CENTRING_SPAN_MM}
        else:
            kinds = {}
        # A part in one housing is centred as one body, whose errors have a key of their own
        members = sealed_indices(state, index)
        moved = index
        if members is not None:
            moved = body_index(members[0])
            kinds = {CENTRING: CENTRING_SPAN_MM} if index == members[0] else {}
        name = build_name(state, moved)
        spans = {kind: (name, -span, span) for kind, span in kinds.items()}
        if index + 1 < len(state.elements) and index not in fixed_gaps:
            behind = state.elements[index + 1]
            room_mm = behind.z - element.back_z - touching_gap_mm(element, behind)
            shorter_mm = min(GAP_SEARCH_SPAN_MM, max(room_mm - MIN_COMPENSATOR_GAP_MM, 0.0))
            between = f"{name} → {build_name(state, index + 1)}"
            spans[GAP] = (between, -shorter_mm, GAP_SEARCH_SPAN_MM)
        for kind, (part, lowest, highest) in spans.items():
            wanted = [(index if kind == GAP else moved, error) for error in _ERRORS_OF[kind]]
            columns = [
                model.coordinates.index(each) for each in wanted if each in model.coordinates
            ]
            if len(columns) == len(wanted):
                choices.append(_Choice(index, part, kind, columns, lowest, highest))
    return choices


def _settings(
    model: BuildModel, errors: np.ndarray, chosen: list[_Choice]
) -> tuple[list[int], np.ndarray]:
    """The model's columns that ``chosen`` move, and how far each is moved in every build."""
    columns = [column for choice in chosen for column in choice.columns]
    lowest = np.array([choice.lowest for choice in chosen for _column in choice.columns])
    highest = np.array([choice.highest for choice in chosen for _column in choice.columns])
    return columns, model.best_settings(errors, columns, lowest, highest)


def _settled(model: BuildModel, errors: np.ndarray, chosen: list[_Choice]) -> np.ndarray:
    """The builds' errors once ``chosen`` are set."""
    columns, settings = _settings(model, errors, chosen)
    left = errors.copy()
    if columns:
        left[:, columns] += settings
    return left


def _as_errors(model: BuildModel, row: np.ndarray) -> dict[int, ElementErrors]:
    """One build of the model as ``evaluate_build`` takes it."""
    of_part: dict[int, dict[str, float]] = {}
    for (element_index, error), value in zip(model.coordinates, row, strict=True):
        of_part.setdefault(element_index, {})[error] = float(value)
    return {index: ElementErrors(**values) for index, values in of_part.items()}


def _traced_strehl(shared: tuple[OpticalState, FieldGrid], errors: dict) -> float:
    state, grid = shared
    try:
        return evaluate_build(state, grid, errors).worst_strehl
    except ValueError:  # an impossible build, as the Monte Carlo scores it
        return 0.0


def _low_and_median(strehl: np.ndarray) -> tuple[float, float]:
    return float(np.percentile(strehl, LOW_PERCENT)), float(np.median(strehl))


def _add_travel_and_precision(
    plan: AdjustmentPlan,
    model: BuildModel,
    errors: np.ndarray,
    chosen: list[_Choice],
    generator: np.random.Generator,
) -> None:
    """How far each adjustment goes, and the coarsest setting of it that costs little."""
    _columns, settings = _settings(model, errors, chosen)
    settled = _settled(model, errors, chosen)
    best = _low_and_median(model.worst_strehl(settled)[0])
    first = 0
    for adjustment, choice in zip(plan.adjustments, chosen, strict=True):
        moves = settings[:, first : first + len(choice.columns)]
        first += len(choice.columns)
        adjustment.travel = float(np.percentile(np.abs(moves).max(axis=1), TRAVEL_PERCENT))
        adjustment.travel_is_limit = adjustment.travel >= 0.99 * choice.highest
        offsets = generator.uniform(-1.0, 1.0, moves.shape)
        tried = ANGLE_PRECISIONS_DEG if adjustment.is_angle else LENGTH_PRECISIONS_MM
        for precision in tried:
            adjustment.precision = precision
            coarse = settled.copy()
            coarse[:, choice.columns] += offsets * precision
            now = _low_and_median(model.worst_strehl(coarse)[0])
            if all(b - n <= SLACK_STREHL for b, n in zip(best, now, strict=True)):
                break


def is_worth_asking(design_strehl: float, nine_in_ten_strehl: float) -> bool:
    """True if builds lose enough for an adjustment to be able to win ``WORTH_STREHL`` back."""
    return math.isfinite(nine_in_ten_strehl) and (
        design_strehl - nine_in_ten_strehl >= WORTH_STREHL
    )
