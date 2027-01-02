"""What to make adjustable in a found design, and what can be fixed (#593).

A design is judged as built: lenses off the axis and tilted, gaps and focal lengths a little off.
Some of that can be won back on the bench, by a gap that slides or a lens that can be centred.
``imaging_advice`` and ``expander_advice`` say which ONE adjustment beyond the focus wins back most,
whether a second is worth it, and how far each must move and how finely it must be set.

**From the least upward.** The start is a design where nothing is set but the focus: the image
plane or, where the light leaves parallel, the one gap that makes it so. Then every gap between
lenses (set for the best image, within ``tolerancing.GAP_SEARCH_SPAN_MM``) and every lens across the
axis (in x and in y, within ``CENTRING_SPAN_MM``) is tried alone, and the best kept if it adds
``WORTH_STREHL`` to the median Strehl ratio; then every other one beside it. A gap is taken before a
centring that is hardly better (``GAP_PREFERENCE``): a sliding tube is simpler than an x-y mount.

**The same builds for every choice.** All are compared on the same ``BUILDS`` random builds, with the
design's default tolerances (``tolerance_terms.error_terms``), so a difference is that of the
adjustment and not of luck. They are worked out with ``build_model``; the first ``CHECKED_BUILDS``, set
as the model says, are then traced (``quick_builds``), before and after,
and how far the two differ is part of ``Adjustment.gain_error``.

**Travel and fineness** are the least travel and the coarsest setting that each cost no more than
``SLACK_STREHL``, in the median and in the value nine builds in ten reach. The Strehl ratios given
are with that travel and that setting, not a perfect one.

**The ranking of a search** assumes a little more than the start here: the tolerance analysis also
sets one gap where that helps against errors of focal length (``AsBuilt.adjusted_gap``), so the median
it is ranked by can be above ``strehl_focus_only``. It has no Qt code.
"""

from __future__ import annotations

import gc
import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass, replace
from functools import partial

import numpy as np

from raycrafter.core.assembly_errors import body_index
from raycrafter.core.build_model import BuildModel, Coordinate, expander_model, imaging_model
from raycrafter.core.collimation import compute_collimation
from raycrafter.core.design_summary import compute_design_summary
from raycrafter.core.expander_measures import Spacing, with_gap_longer
from raycrafter.core.expander_measures import strehl_of_build as strehl_of_expander
from raycrafter.core.gaps import touching_gap_mm
from raycrafter.core.perturbation import ElementErrors
from raycrafter.core.quick_builds import errors_of, strehl_of_build
from raycrafter.core.sealed_parts import (
    is_gap_inside,
    part_name,
    part_number,
    sealed_indices,
    starts_inside,
)
from raycrafter.core.searched_design import Stopped, _plain
from raycrafter.core.state import AnyField, OpticalState, PlacedLens, PlacedMirror
from raycrafter.core.tolerance_terms import error_terms
from raycrafter.core.tolerancing import (
    GAP_SEARCH_SPAN_MM,
    MIN_COMPENSATOR_GAP_MM,
    FieldGrid,
    field_grid,
)
from raycrafter.core.work_sharing import in_order

GAP, CENTRING = "gap", "centring"  # the kinds of adjustment

BUILDS = 300  # compared with the fast model
CHECKED_BUILDS = 4  # of them, traced (``quick_builds``) before and after
WORTH_STREHL = 0.02  # an adjustment that adds less to the median is not worth making
MOST_ADJUSTMENTS = 2
GAP_PREFERENCE = 0.01  # a centring must beat the best gap by this much
SLACK_STREHL = 0.005  # what the limited travel, and the coarse setting, may each cost
FOCUS_SLACK_STREHL = 0.01  # what the coarse setting of the focus may cost
CENTRING_SPAN_MM = 1.0  # as far as common x-y mounts go, either way
TRAVELS_MM = (0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0)
FOCUS_TRAVELS_MM = (0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0)
PRECISIONS_MM = (1.0, 0.5, 0.2, 0.1, 0.05, 0.02, 0.01, 0.005, 0.002, 0.001)
LOW_PERCENT = 10.0  # nine builds in ten are better
RESAMPLES = 200  # of the builds, for how sure a difference of medians is
LIKELY_ERRORS = 2.0
# With the model further off than this, as in a very poor design, the Strehl ratios given are those
# of this many traced builds instead
MODEL_OFF_STREHL = 0.03
TRACED_IF_OFF = 20
ORDINALS = ("first", "second", "third", "fourth", "fifth", "sixth", "seventh", "eighth")

Progress = Callable[[float, str], None]
Stop = Callable[[], bool]


@dataclass
class Adjustment:
    """One adjustment worth making. It is flat: numbers and words only.

    Attributes
    ----------
    what : str
        What moves, in words: "the second gap (between lens 2 and lens 3)", "the centring of lens
        1 (AC254-050-B)".
    kind : str
        ``"gap"`` (along the axis) or ``"centring"`` (one lens across it, in x and in y).
    number : int
        Of the gap or the lens, from 1.
    travel_mm : float
        How far it must be able to go, either way.
    shorter_mm : float
        For a gap: how far it can be shortened, less than ``travel_mm`` where the lenses would
        touch. For a centring the same as ``travel_mm``.
    precision_mm : float
        How finely it must be set: to within this, either way.
    strehl_before, strehl_with : float
        The median Strehl ratio as built without it and with it (and those before it in the list).
    low_strehl_with : float
        What nine builds in ten then reach.
    gain : float
        The difference of the two medians.
    gain_error : float
        Its standard error, how far the fast model was off included.
    scale_change_percent : float
        How much the focal length (an expander: the ratio) changes at the end of a gap's travel.
    """

    what: str
    kind: str
    number: int
    travel_mm: float
    shorter_mm: float
    precision_mm: float
    strehl_before: float
    strehl_with: float
    low_strehl_with: float
    gain: float
    gain_error: float
    scale_change_percent: float = 0.0

    @property
    def range_words(self) -> str:
        """Its travel, e.g. "±1.5 mm"."""
        if self.shorter_mm >= self.travel_mm:
            return f"±{self.travel_mm:g} mm"
        return f"+{self.travel_mm:g}/-{self.shorter_mm:.2g} mm"

    @property
    def is_sure(self) -> bool:
        """True if the gain is beyond doubt, small as it may be."""
        return self.gain > LIKELY_ERRORS * self.gain_error


@dataclass
class TriedAdjustment:
    """What one adjustment alone would add to the focus, set perfectly."""

    what: str
    kind: str
    number: int
    strehl_with: float
    gain: float


@dataclass
class AdjustmentAdvice:
    """What to make adjustable in one design (module docstring).

    Attributes
    ----------
    advice : str
        The answer, in a few plain sentences.
    focus_what : str
        What sets the focus.
    focus_travel_mm, focus_precision_mm : float
        How far it goes in nine builds of ten, either way, and how finely it must be set.
    strehl_focus_only, low_strehl_focus_only : float
        The median Strehl ratio as built with nothing else set, and what nine builds in ten reach.
    needed : list of Adjustment
        What is worth making adjustable, the most useful first; empty if the focus is enough.
    tried : list of TriedAdjustment
        Every adjustment by itself; empty if the fast model could not be relied on.
    fixed_gaps : list of int
        The gaps, from 1, that can be plain spacers.
    next_gain : float
        What the best further adjustment would add.
    builds, checked_builds : int
        How many builds were compared, and how many of them were traced.
    model_difference : float
        How far those were from the fast model (the mean difference of the Strehl ratio, the
        larger of before and after). Where that is over ``MODEL_OFF_STREHL`` the model's numbers
        are not used: ``checked_builds`` is then all of ``builds``, and fewer.
    """

    advice: str
    focus_what: str
    focus_travel_mm: float
    focus_precision_mm: float
    strehl_focus_only: float
    low_strehl_focus_only: float
    needed: list[Adjustment]
    tried: list[TriedAdjustment]
    fixed_gaps: list[int]
    next_gain: float
    builds: int
    checked_builds: int
    model_difference: float

    @property
    def strehl_with_all(self) -> float:
        """The median as built with everything that is worth it adjusted."""
        return self.needed[-1].strehl_with if self.needed else self.strehl_focus_only

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return _plain({**asdict(self), "strehl_with_all": self.strehl_with_all})


@dataclass
class _Choice:
    """Something that could be made adjustable."""

    what: str
    kind: str
    number: int
    columns: list[int]  # of the model's coordinates
    lowest_mm: float
    highest_mm: float
    element_index: int  # of the (first) element, or the one in front of the gap


@dataclass
class _Comparison:
    """The builds of one design, and the ways of setting them."""

    model: BuildModel
    errors: np.ndarray
    offsets: np.ndarray  # -1 to 1: where in its fineness each setting ends up
    choices: list[_Choice]

    def as_set(
        self,
        chosen: Sequence[_Choice],
        travels_mm: Sequence[float | None] = (),
        precisions_mm: Sequence[float] = (),
    ) -> np.ndarray:
        """The errors that are left in every build once ``chosen`` have been set, each within its
        travel and to its fineness (None and 0: all there is, and perfectly)."""
        columns = [column for choice in chosen for column in choice.columns]
        if not columns:
            return self.errors
        travels_mm = travels_mm or [None] * len(chosen)
        precisions_mm = precisions_mm or [0.0] * len(chosen)
        lowest, highest, fineness = [], [], []
        for choice, travel_mm, precision_mm in zip(chosen, travels_mm, precisions_mm, strict=True):
            reach = math.inf if travel_mm is None else travel_mm
            for _column in choice.columns:
                lowest.append(max(choice.lowest_mm, -reach))
                highest.append(min(choice.highest_mm, reach))
                fineness.append(precision_mm)
        settings = self.model.best_settings(
            self.errors, columns, np.array(lowest), np.array(highest)
        )
        left = self.errors.copy()
        left[:, columns] += settings + np.array(fineness) * self.offsets[:, columns]
        return left

    def strehl(self, *arguments) -> np.ndarray:
        """The worst Strehl ratio of every build, set as ``as_set`` says."""
        return self.model.worst_strehl(self.as_set(*arguments))[0]


def _costs_little(values: np.ndarray, best: np.ndarray, slack: float = SLACK_STREHL) -> bool:
    """True if the builds are hardly worse than at their best: the median and the tenth
    percentile."""
    return all(
        np.percentile(values, each) >= np.percentile(best, each) - slack
        for each in (50.0, LOW_PERCENT)
    )


def _travel_and_precision(
    comparison: _Comparison, chosen: list[_Choice]
) -> tuple[list[float], list[float]]:
    """The least travel and then the coarsest setting of each of ``chosen`` that cost little, the
    others at their best."""
    best = comparison.strehl(chosen)
    travels: list[float] = []
    for number, choice in enumerate(chosen):
        reach = max(choice.highest_mm, -choice.lowest_mm)
        tried = [each for each in TRAVELS_MM if each < reach] + [reach]
        for travel_mm in tried:
            asked: list[float | None] = [None] * len(chosen)
            asked[number] = travel_mm
            if travel_mm == reach or _costs_little(comparison.strehl(chosen, asked), best):
                travels.append(travel_mm)
                break
    limited = comparison.strehl(chosen, travels)
    precisions: list[float] = []
    for number in range(len(chosen)):
        for precision_mm in PRECISIONS_MM:
            if precision_mm > travels[number]:
                continue
            fineness = [0.0] * len(chosen)
            fineness[number] = precision_mm
            if precision_mm == PRECISIONS_MM[-1] or _costs_little(
                comparison.strehl(chosen, travels, fineness), limited
            ):
                precisions.append(precision_mm)
                break
    return travels, precisions


def _best_of(
    comparison: _Comparison, chosen: list[_Choice]
) -> tuple[_Choice | None, dict[int, float]]:
    """The adjustment that adds most to ``chosen``, and the median with each (by its place in
    ``choices``)."""
    medians = {
        place: float(np.median(comparison.strehl([*chosen, choice])))
        for place, choice in enumerate(comparison.choices)
        if choice not in chosen
    }
    if not medians:
        return None, medians

    def liked(place: int) -> float:
        preferred = comparison.choices[place].kind == GAP
        return medians[place] + (GAP_PREFERENCE if preferred else 0.0)

    return comparison.choices[max(medians, key=liked)], medians


def _error_of_gain(before: np.ndarray, after: np.ndarray) -> float:
    """The standard error of the difference of two medians over the same builds, from drawing
    the builds again."""
    picks = np.random.default_rng(0).integers(0, len(before), (RESAMPLES, len(before)))
    gains = np.median(after[picks], axis=1) - np.median(before[picks], axis=1)
    return float(np.std(gains))


def _lens(state: OpticalState, index: int) -> str:
    """A part in words, counted from 1; the lenses in one housing (``sealed_parts``) are one."""
    kind = "mirror" if isinstance(state.elements[index], PlacedMirror) else "lens"
    return f"{kind} {part_number(state, index)} ({part_name(state, index)})"


def _gap_words(state: OpticalState, index: int) -> str:
    if is_gap_inside(state, index):
        return f"the focus of the {part_name(state, index)}"
    number = part_number(state, index)
    return f"the {ORDINALS[number - 1]} gap (between lens {number} and lens {number + 1})"


def _body(state: OpticalState, index: int) -> int:
    """Whose errors move a part: the element's, or those of its housing as one body."""
    members = sealed_indices(state, index)
    return index if members is None else body_index(members[0])


def _real_count(state: OpticalState) -> int:
    """How many elements are parts to mount. The ideal lens at the end of a relay is not: it
    stands for the objective (``relay_measures``)."""
    last = state.elements[-1]
    ideal = isinstance(last, PlacedLens) and last.is_paraxial and len(state.elements) > 1
    return len(state.elements) - int(ideal)


def _choices(state: OpticalState, model: BuildModel, without_gap: int | None) -> list[_Choice]:
    """All that could be adjusted: each gap but the one that sets the focus, and each lens."""
    choices = []
    for index in range(_real_count(state) - 1):
        if index == without_gap or is_gap_inside(state, index):
            continue
        front, back = state.elements[index], state.elements[index + 1]
        room_mm = back.z - front.back_z - touching_gap_mm(front, back) - MIN_COMPENSATOR_GAP_MM
        choices.append(
            _Choice(
                _gap_words(state, index),
                GAP,
                part_number(state, index),
                [model.coordinates.index((index, "gap_mm"))],
                -min(GAP_SEARCH_SPAN_MM, max(room_mm, 0.0)),
                GAP_SEARCH_SPAN_MM,
                index,
            )
        )
    for index in range(_real_count(state)):
        if starts_inside(state, index):
            continue  # its part is moved as one
        columns = [
            model.coordinates.index((_body(state, index), error))
            for error in ("decentre_x_mm", "decentre_y_mm")
        ]
        choices.append(
            _Choice(
                f"the centring of {_lens(state, index)}",
                CENTRING,
                part_number(state, index),
                columns,
                -CENTRING_SPAN_MM,
                CENTRING_SPAN_MM,
                index,
            )
        )
    return choices


def _moves(state: OpticalState) -> list[Coordinate]:
    gaps: list[Coordinate] = [(index, "gap_mm") for index in range(_real_count(state) - 1)]
    return gaps + [
        (_body(state, index), error)
        for index in range(_real_count(state))
        if not starts_inside(state, index)
        for error in ("decentre_x_mm", "decentre_y_mm")
    ]


def _advice(
    state: OpticalState,
    model: BuildModel,
    focus_what: str,
    focus_gap: int | None,
    traced: Callable[[dict[int, ElementErrors]], float],  # one that a worker can be sent
    scale_of: Callable[[OpticalState], float],
    builds: int,
    progress: Progress,
    stop: Stop,
    focus_scale: float = 1.0,
) -> AdjustmentAdvice:
    """What the public functions share. ``traced``: a build's worst Strehl ratio from the
    full analysis; ``scale_of``: a design's focal length or ratio; ``focus_scale``: how far what
    sets the focus moves for each mm of the model's."""

    def tell(fraction: float, text: str) -> None:
        if stop():
            raise Stopped
        progress(fraction, text)

    generator = np.random.default_rng(state.tolerances.seed)
    errors = model.draw(builds, generator)
    offsets = generator.uniform(-1.0, 1.0, errors.shape)
    comparison = _Comparison(model, errors, offsets, _choices(state, model, focus_gap))

    alone, travel = model.worst_strehl(errors)
    chosen: list[_Choice] = []
    ladder = [alone]
    tried: list[TriedAdjustment] = []
    next_gain = 0.0
    travels: list[float] = []
    precisions: list[float] = []
    while True:
        tell(0.4 + 0.1 * len(chosen), "What to make adjustable")
        best, medians = _best_of(comparison, chosen)
        before = float(np.median(ladder[-1]))
        if not chosen:
            tried = [
                TriedAdjustment(
                    comparison.choices[place].what,
                    comparison.choices[place].kind,
                    comparison.choices[place].number,
                    median,
                    median - before,
                )
                for place, median in medians.items()
            ]
        if best is None:
            break
        next_gain = max(medians.values()) - before
        if len(chosen) == MOST_ADJUSTMENTS:
            break
        if next_gain < WORTH_STREHL:
            break
        limits = _travel_and_precision(comparison, [*chosen, best])
        values = comparison.strehl([*chosen, best], *limits)
        usable_gain = float(np.median(values)) - before
        if usable_gain < WORTH_STREHL:  # with no more travel and fineness than it needs
            next_gain = usable_gain
            break
        chosen.append(best)
        travels, precisions = limits
        ladder.append(values)

    # Some of the builds traced: with the focus alone, and with all that is worth it
    left = comparison.as_set(chosen, travels, precisions)

    def traced_builds(jobs: list[np.ndarray], count: int, gone: float) -> list[np.ndarray]:
        """The worst Strehl ratios of the first ``count`` builds of each of ``jobs``, traced; ``gone`` of the
        progress was made before, and this is a fifth of it."""
        strehls = []
        for number, rows in enumerate(jobs):
            values = []
            wanted = [errors_of(model.coordinates, row) for row in rows[:count]]
            results = in_order(_strehl_by, traced, wanted)
            for build in range(count):
                tell(
                    gone + 0.2 * (number + build / count) / len(jobs),
                    f"Tracing build {build + 1} of {count}",
                )
                values.append(next(results))
            strehls.append(np.array(values))
        return strehls

    count = min(CHECKED_BUILDS, builds)
    ends = [(errors, alone), *([(left, ladder[-1])] if chosen else [])]
    differences = [
        float(np.mean(seen - modelled[:count]))
        for seen, (_, modelled) in zip(
            traced_builds([rows for rows, _ in ends], count, 0.6), ends, strict=True
        )
    ]
    model_error = abs(differences[-1] - differences[0])
    if max(map(abs, differences)) > MODEL_OFF_STREHL:
        count = builds = min(TRACED_IF_OFF, builds)
        rungs = [
            comparison.as_set(chosen[:number], travels[:number], precisions[:number])
            for number in range(len(chosen) + 1)
        ]
        ladder = traced_builds(rungs, count, 0.8)
        gains = np.diff([np.median(each) for each in ladder])
        worth = next(
            (number for number, gain in enumerate(gains) if gain < WORTH_STREHL), len(gains)
        )
        chosen, ladder, model_error = chosen[:worth], ladder[: worth + 1], 0.0
        tried, next_gain = [], 0.0  # the model's, so not to be relied on
        alone, left = ladder[0], rungs[worth]

    needed = []
    for number, choice in enumerate(chosen):
        before_it, with_it = ladder[number], ladder[number + 1]
        scale_change = 0.0
        if choice.kind == GAP:
            longer = with_gap_longer(state, choice.element_index, travels[number])
            scale_change = 100.0 * abs(scale_of(longer) / scale_of(state) - 1.0)
        needed.append(
            Adjustment(
                what=choice.what,
                kind=choice.kind,
                number=choice.number,
                travel_mm=travels[number],
                shorter_mm=min(travels[number], -choice.lowest_mm),
                precision_mm=precisions[number],
                strehl_before=float(np.median(before_it)),
                strehl_with=float(np.median(with_it)),
                low_strehl_with=float(np.percentile(with_it, LOW_PERCENT)),
                gain=float(np.median(with_it) - np.median(before_it)),
                gain_error=math.hypot(_error_of_gain(before_it, with_it), model_error),
                scale_change_percent=scale_change,
            )
        )
    focus_travel_mm = focus_scale * float(np.percentile(np.abs(travel), 90.0))
    focus_precision_mm = _focus_precision(model, left, offsets[:, 0], focus_scale)
    adjusted = {choice.element_index for choice in chosen if choice.kind == GAP}
    advice = AdjustmentAdvice(
        advice="",
        focus_what=focus_what,
        focus_travel_mm=next(
            (each for each in FOCUS_TRAVELS_MM if each >= focus_travel_mm), focus_travel_mm
        ),
        focus_precision_mm=focus_precision_mm,
        strehl_focus_only=float(np.median(alone)),
        low_strehl_focus_only=float(np.percentile(alone, LOW_PERCENT)),
        needed=needed,
        tried=tried,
        fixed_gaps=[
            part_number(state, index)
            for index in range(_real_count(state) - 1)
            if index != focus_gap and index not in adjusted and not is_gap_inside(state, index)
        ],
        next_gain=max(next_gain, 0.0),
        builds=builds,
        checked_builds=count,
        model_difference=max(differences, key=abs),
    )
    return replace(advice, advice=advice_sentence(advice))


def _focus_precision(
    model: BuildModel, left: np.ndarray, offsets: np.ndarray, scale: float = 1.0
) -> float:
    """The coarsest setting of the focus that costs little."""
    best, _ = model.worst_strehl(left)
    for precision_mm in PRECISIONS_MM:
        if _costs_little(
            model.worst_strehl(left, precision_mm / scale * offsets)[0], best, FOCUS_SLACK_STREHL
        ):
            return precision_mm
    return PRECISIONS_MM[-1]


def travel_words(travel_mm: float) -> str:
    """How far something is moved, to two figures, e.g. "0.15 mm" or "230 mm"."""
    return f"{float(f'{travel_mm:.2g}'):g} mm"


def advice_sentence(advice: AdjustmentAdvice) -> str:
    """The advice in plain words."""
    said = []
    if not advice.needed:
        best = f" (the best adjustment adds {advice.next_gain:.3f})" if advice.tried else ""
        said.append(
            "Nothing but the focus needs to be adjustable: median Strehl ratio as built "
            f"{advice.strehl_focus_only:.2f}{best}."
        )
    for number, each in enumerate(advice.needed):
        start = "Make" if number == 0 else "Then make"
        doubt = "" if each.is_sure else f" (not sure: give or take {each.gain_error:.2f})"
        said.append(
            f"{start} {each.what} adjustable, {each.range_words}"
            f"{' in x and in y' if each.kind == CENTRING else ''}, set to "
            f"{each.precision_mm:g} mm: median Strehl ratio as built "
            f"{each.strehl_before:.2f} → {each.strehl_with:.2f}{doubt}."
        )
    if advice.needed:
        said.append("The rest can be fixed.")
        if len(advice.needed) == MOST_ADJUSTMENTS and advice.next_gain >= WORTH_STREHL:
            said.append(f"(A further adjustment would add {advice.next_gain:.2f}.)")
    if advice.fixed_gaps:
        named = [ORDINALS[number - 1] for number in advice.fixed_gaps]
        gaps = f"The {' and the '.join(named)} gap{'s' if len(named) > 1 else ''}"
        said.append(f"{gaps} can be {'plain spacers' if len(named) > 1 else 'a plain spacer'}.")
    said.append(
        f"The focus is always set: {advice.focus_what}, ±{travel_words(advice.focus_travel_mm)}, to "
        f"{advice.focus_precision_mm:g} mm."
    )
    if advice.builds == advice.checked_builds:
        said.append(
            f"(So poor a design is known only roughly: from {advice.builds} builds, each traced in "
            "full.)"
        )
    return " ".join(said)


def beside_as_built(
    advice: AdjustmentAdvice, median_strehl: float, low_strehl: float, adjusted_gap: int | None
) -> AdjustmentAdvice:
    """The advice with its Strehl ratios counted from the one a design is listed with, so that one
    thing has one number: the advice has builds of its own, whose median is a little different.
    What each adjustment adds stays as it was found.

    Parameters
    ----------
    advice : AdjustmentAdvice
        As worked out.
    median_strehl, low_strehl : float
        The design's (``AsBuilt.median_strehl``, ``AsBuilt.low_strehl``).
    adjusted_gap : int or None
        The gap that is set in it beside the focus (``AsBuilt.adjusted_gap``). If that is not the
        first adjustment of the advice, the two are different things: no number is changed, and the
        advice says what the listed one is.
    """
    if adjusted_gap is None:
        alike, alike_low = advice.strehl_focus_only, advice.low_strehl_focus_only
    elif advice.needed and (advice.needed[0].kind, advice.needed[0].number) == (GAP, adjusted_gap):
        alike, alike_low = advice.needed[0].strehl_with, advice.needed[0].low_strehl_with
    else:
        listed = (
            f"(The {median_strehl:.2f} it is ranked by is with the {ORDINALS[adjusted_gap - 1]} gap "
            "set in each build too.)"
        )
        return replace(advice, advice=f"{advice.advice} {listed}")

    def moved(strehl: float) -> float:
        return min(max(strehl + median_strehl - alike, 0.0), 1.0)

    def low_moved(strehl: float) -> float:
        return min(max(strehl + low_strehl - alike_low, 0.0), 1.0)

    advice = replace(
        advice,
        strehl_focus_only=moved(advice.strehl_focus_only),
        low_strehl_focus_only=low_moved(advice.low_strehl_focus_only),
        needed=[
            replace(
                each,
                strehl_before=moved(each.strehl_before),
                strehl_with=moved(each.strehl_with),
                low_strehl_with=low_moved(each.low_strehl_with),
            )
            for each in advice.needed
        ],
        tried=[replace(each, strehl_with=moved(each.strehl_with)) for each in advice.tried],
    )
    return replace(advice, advice=advice_sentence(advice))


def _collected(work: Callable[[], AdjustmentAdvice]) -> AdjustmentAdvice:
    """Do some work that builds many optics, and free them (see ``searched_design.as_built``)."""
    gc.freeze()
    try:
        return work()
    finally:
        gc.unfreeze()
        gc.collect()


def _strehl_by(traced: Callable[[dict[int, ElementErrors]], float], errors: dict) -> float:
    return traced(errors)


def _traced_image(state: OpticalState, grid: FieldGrid, errors: dict[int, ElementErrors]) -> float:
    return float(strehl_of_build(state, grid, errors).min())


def _traced_beam(
    state: OpticalState,
    lights: Sequence[AnyField],
    spacing: Spacing,
    one_spacing: bool,
    errors: dict[int, ElementErrors],
) -> float:
    return min(strehl_of_expander(state, errors, lights, spacing, one_spacing)[0])


def imaging_advice(
    state: OpticalState,
    wavelengths_nm: Sequence[float],
    builds: int = BUILDS,
    progress: Progress | None = None,
    stop: Stop | None = None,
    source_per_focus: float | None = None,
) -> AdjustmentAdvice:
    """What to make adjustable in a design with an image (module docstring).

    Parameters
    ----------
    state : OpticalState
        The design; it is not changed.
    wavelengths_nm : sequence of float
        Where each build is judged, by the worst of them.
    builds : int
        How many are compared.
    progress, stop : callable, optional
        As ``searched_design.as_built``.
    source_per_focus : float, optional
        For a collimator in front of an ideal lens (``turned_design.to_judge``), whose light is set
        parallel by moving the source: how far that moves for each mm of the image plane.

    Raises
    ------
    ValueError
        If the design cannot be toleranced.
    Stopped
        If ``stop`` returned True.
    """
    report = progress or (lambda fraction, text: None)

    def work() -> AdjustmentAdvice:
        report(0.0, "What each error does")
        grid = field_grid(state, [float(each) for each in wavelengths_nm])
        model = imaging_model(state, grid, error_terms(state, []), _moves(state))

        traced = partial(_traced_image, state, grid)

        def focal_length(design: OpticalState) -> float:
            seen = compute_design_summary(design)
            if source_per_focus is not None:  # the ideal lens's over the collimator's
                return 1.0 / abs(float(seen.magnification or math.nan))
            return float(seen.effective_focal_length_mm or math.nan)

        return _advice(
            state,
            model,
            "the distance to the image" if source_per_focus is None else "moving the source",
            None,
            traced,
            focal_length,
            builds,
            report,
            stop or (lambda: False),
            1.0 if source_per_focus is None else source_per_focus,
        )

    return _collected(work)


def relay_advice(
    state: OpticalState,
    wavelengths_nm: Sequence[float],
    spacing_gap: int,
    spacing_per_focus: float,
    builds: int = BUILDS,
    progress: Progress | None = None,
    stop: Stop | None = None,
    along_y: bool = False,
) -> AdjustmentAdvice:
    """What to make adjustable in a scan lens and a tube lens in front of an ideal lens
    (``relay_measures.build_relay``), beside the distance between the two, which makes the light
    parallel. That distance is gap ``spacing_gap``; moving the image plane behind the ideal lens by
    1 mm does the same as ``spacing_per_focus`` mm of it. ``along_y`` is that of
    ``tolerancing.field_grid``. The other arguments, and the exceptions,
    are those of ``imaging_advice``."""
    report = progress or (lambda fraction, text: None)

    def work() -> AdjustmentAdvice:
        report(0.0, "What each error does")
        grid = field_grid(state, [float(each) for each in wavelengths_nm], along_y)
        model = imaging_model(state, grid, error_terms(state, []), _moves(state))

        traced = partial(_traced_image, state, grid)

        def magnification(design: OpticalState) -> float:
            return 1.0 / float(compute_design_summary(design).effective_focal_length_mm or math.nan)

        return _advice(
            state,
            model,
            f"the distance between scan lens and tube lens ({_gap_words(state, spacing_gap)}), for "
            "parallel light",
            spacing_gap,
            traced,
            magnification,
            builds,
            report,
            stop or (lambda: False),
            spacing_per_focus,
        )

    return _collected(work)


def expander_advice(
    state: OpticalState,
    lights: Sequence[AnyField],
    spacing: Spacing,
    one_spacing: bool,
    builds: int = BUILDS,
    progress: Progress | None = None,
    stop: Stop | None = None,
) -> AdjustmentAdvice:
    """What to make adjustable in a beam expander beside the gap that makes its light parallel
    (``expander_measures.Spacing``). The arguments are as those of ``imaging_advice`` and
    ``expander_measures.expander_as_built``; so are the exceptions."""
    report = progress or (lambda fraction, text: None)

    def work() -> AdjustmentAdvice:
        report(0.0, "What each error does")
        terms = error_terms(state, [spacing.gap])
        model = expander_model(state, list(lights), terms, _moves(state), spacing.gap, one_spacing)

        traced = partial(_traced_beam, state, lights, spacing, one_spacing)

        def ratio(design: OpticalState) -> float:
            seen = compute_collimation(design)
            return float(seen.output_diameter_mm / seen.input_diameter_mm)

        return _advice(
            state,
            model,
            f"{_gap_words(state, spacing.gap)}, for parallel light",
            spacing.gap,
            traced,
            ratio,
            builds,
            report,
            stop or (lambda: False),
        )

    return _collected(work)
