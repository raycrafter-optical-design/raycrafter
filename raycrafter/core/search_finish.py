"""The last steps that the tube lens, scan lens and expander searches share (#593): for each design
listed what to make adjustable (``adjustments``), and the best design with each number of lenses
(``lens_counts``). It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, TypeVar

from raycrafter.core.adjustments import (
    BUILDS,
    CHECKED_BUILDS,
    WORTH_STREHL,
    AdjustmentAdvice,
    Progress,
    Stop,
    beside_as_built,
)
from raycrafter.core.lens_counts import (
    LENS_COUNTS,
    SEARCHES_DIFFER,
    lens_count_advice,
    quality_by_lens_count,
)
from raycrafter.core.searched_design import AsBuilt, Stopped
from raycrafter.core.tube_lens_result import FoundDesign, TubeLensResult
from raycrafter.core.work_sharing import in_order, workers_at_work

ADJUSTMENTS_SHARE = 0.12  # of a search's time, taken from that of the builds
NOT_ASKED_SENTENCE = "Compensators were not looked for (adjustments=False)."
NEEDS_BUILDS_SENTENCE = (
    "Compensators were not looked for: that needs the quality as built (as_built=True)."
)

Advise = Callable[[FoundDesign, Progress, Stop], AdjustmentAdvice]


_Any = TypeVar("_Any")

# Where one wavelength is used at a time (#636), the best for all wavelengths in one focus too:
TOGETHER_BUILT = 3  # built in full, beside those for one at a time
TOGETHER_LISTED = 2  # and listed of these


def adjustments_share(as_built: bool, adjustments: bool, share: float = ADJUSTMENTS_SHARE) -> float:
    """What share of a search's time the advice on adjustments takes: ``share``, if it is given."""
    return share if as_built and adjustments else 0.0


@dataclass(frozen=True)
class StepShares:
    """What share of its progress bar a search gives each step; they add up to 1.

    Attributes
    ----------
    by_count : dict of int to float
        The search itself, for each number of lenses, in order.
    check : float
        The best designs through RayCrafter's own analyses.
    build : float
        The quality as built; 0 if it is not asked for.
    adjust : float
        What to make adjustable; 0 if it is not asked for.
    """

    by_count: dict[int, float]
    check: float
    build: float
    adjust: float

    @property
    def search(self) -> float:
        """All numbers of lenses together."""
        return sum(self.by_count.values())


def step_shares(
    request: Any,
    built: float,
    searched: float,
    weights: Mapping[int, float],
    adjust: float = ADJUSTMENTS_SHARE,
) -> StepShares:
    """The shares for a request (its numbers of lenses, ``as_built`` and ``adjustments``).

    Parameters
    ----------
    request : TubeLensRequest or ExpanderRequest
    built : float
        What the builds and the advice on adjustments take of all.
    searched : float
        What the search takes of the rest; the checks take what is left.
    weights : mapping of int to float
        How long each number of lenses takes, one against another.
    adjust : float
        What the advice on adjustments takes of all; it is part of ``built``.
    """
    counts = range(request.fewest_lenses, request.most_lenses + 1)
    adjust = adjustments_share(request.as_built, request.adjustments, adjust)
    build = built - adjust if request.as_built else 0.0
    rest = 1.0 - build - adjust
    total = sum(weights[count] for count in counts)
    by_count = {count: rest * searched * weights[count] / total for count in counts}
    return StepShares(by_count, rest * (1.0 - searched), build, adjust)


def in_turn(lists: Sequence[Sequence[_Any]], are_same: Callable[[_Any, _Any], bool]) -> list[_Any]:
    """What is in the lists, the first of each, then the second of each and so on, nothing twice. The
    lists are the most promising designs for one wavelength at a time and for all in one focus: their
    merits do not compare."""
    chosen: list[_Any] = []
    for place in range(max(map(len, lists), default=0)):
        for each in lists:
            if place < len(each) and not any(are_same(each[place], other) for other in chosen):
                chosen.append(each[place])
    return chosen


def strehl_together(design: FoundDesign) -> float:
    """The Strehl ratio with all wavelengths in one focus: of the median build where it is known."""
    built = design.measures.as_built
    if built is not None and built.in_one_focus:
        return built.in_one_focus[-1].median_strehl
    return min(design.measures.strehl_in_one_focus or design.measures.strehl)


class BestSoFar:
    """Tells whoever asked of each design that is better than all before it.

    Parameters
    ----------
    on_better : callable or None
        Called with the design.
    """

    def __init__(self, on_better: Callable[[FoundDesign], None] | None) -> None:
        self.on_better = on_better
        self.score: tuple[int, float] = (-1, 0.0)

    def add(self, design: FoundDesign) -> None:
        """A design has been measured, or judged as built."""
        if self.on_better is not None and design.score > self.score:
            self.score = design.score
            self.on_better(design)


def judge_in_turn(
    designs: Sequence[FoundDesign],
    compared: Sequence[FoundDesign],
    build: Callable[[FoundDesign, Progress, AsBuilt | None], None],
    progress: Progress,
    best_so_far: BestSoFar,
    word: str = "design",
) -> bool:
    """Work out the quality as built of the designs, then of those they are compared with. True if it
    was stopped before the end.

    Parameters
    ----------
    designs, compared : sequence of FoundDesign
    build : callable
        Works it out for one, given how to report progress and the best of the designs before it (None for
        one to compare with, which gets every build). It raises ``Stopped`` to end it all.
    progress : callable
        The fraction is that of this step.
    best_so_far : BestSoFar
        Told of each of ``designs``.
    word : str
        What one is called in the progress.
    """
    jobs = [*designs, *compared]
    best: AsBuilt | None = None
    for number, design in enumerate(jobs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(jobs),
                f"As built, {word} {number + 1} of {len(jobs)} ({name}): {text}",
            )

        found = number < len(designs)
        try:
            build(design, tell, best if found else None)
        except Stopped:
            return True
        if found:
            best_so_far.add(design)
        built = design.measures.as_built
        if built is not None and (best is None or built.median_strehl > best.median_strehl):
            best = built
    return False


def _adjustments_sentence(has_image: bool) -> str:
    """What ``FoundDesign.adjustments`` compares, for ``covered``."""
    focus = "the image plane" if has_image else "the one gap that makes the light parallel"
    ranking = (
        " In the ranking one gap may be set as well (as_built.adjusted_gap says which)."
        if has_image
        else ""
    )
    return (
        f"Compensators (adjustments): each design is compared on the same {BUILDS} "
        f"simulated builds with only {focus} set, then with one more gap set or one lens centred, "
        f"then two; an adjustment that adds less than {WORTH_STREHL:g} is left out. "
        f"{CHECKED_BUILDS} of the builds were traced to check. What each adds is counted from the "
        "Strehl ratio in the ranking." + ranking
    )


def _advised(advise: Advise, design: FoundDesign) -> AdjustmentAdvice | ValueError:
    """The advice for one design, or why there is none: the designs after it still have theirs."""
    try:
        return advise(design, lambda fraction, text: None, lambda: False)
    except ValueError as reason:
        return reason


@dataclass(frozen=True)
class AdviceFor:
    """An ``Advise`` of what a search asked for, which a worker process can be sent."""

    function: Callable[..., AdjustmentAdvice]  # of the design, the request, progress and stop
    request: Any

    def __call__(self, design: FoundDesign, progress: Progress, stop: Stop) -> AdjustmentAdvice:
        return self.function(design, self.request, progress, stop)


def advise_designs(
    designs: Sequence[FoundDesign],
    advise: Advise,
    asked: tuple[bool, bool],
    covered: list[str],
    progress: Progress,
    stop: Stop,
    has_image: bool = True,
) -> bool:
    """Work out what to make adjustable in each of ``designs`` and say in ``covered`` what was
    compared. True if it was stopped before the end; the designs left have no ``adjustments``.

    Parameters
    ----------
    designs : sequence of FoundDesign
        Those that are listed.
    advise : callable
        The advice for one of them, given how to report progress and when to stop. With an
        ``AdviceFor`` the designs are shared between worker processes, if there are any.
    asked : (bool, bool)
        The request's ``as_built`` and ``adjustments``.
    covered : list of str
        Added to.
    progress, stop : callable
        The fraction is that of this step.
    has_image : bool
        False for a beam expander.
    """
    as_built, adjustments = asked
    if not designs:
        return False
    if not adjustments:
        covered.append(NOT_ASKED_SENTENCE)
        return False
    if not as_built:
        covered.append(NEEDS_BUILDS_SENTENCE)
        return False
    # Between workers, a design each; else with word of how far each has got
    shared = None
    if isinstance(advise, AdviceFor) and workers_at_work() and len(designs) > 1:
        shared = in_order(_advised, advise, designs, stop)
    for number, design in enumerate(designs):

        def tell(fraction: float, text: str, number: int = number, name: str = design.name) -> None:
            progress(
                (number + fraction) / len(designs),
                f"What to adjust, design {number + 1} of {len(designs)} ({name}): {text}",
            )

        try:
            if stop():
                raise Stopped
            if shared is None:
                advice = advise(design, tell, stop)
            else:
                tell(0.0, "What each error does")
                found = next(shared, None)
                if found is None:
                    raise Stopped
                if isinstance(found, ValueError):
                    raise found
                advice = found
            built = design.measures.as_built
            if built is not None:
                # Without an image the gap that is set is what the advice calls the focus
                beside_focus = built.adjusted_gap if has_image else None
                advice = beside_as_built(
                    advice, built.median_strehl, built.low_strehl, beside_focus
                )
            design.adjustments = advice
        except Stopped:
            covered.append(
                f"Stopped while looking for compensators: {number} of "
                f"{len(designs)} designs have it."
            )
            return True
        except ValueError as reason:
            design.notes.append(f"The compensators are not known: {reason}")
    covered.append(_adjustments_sentence(has_image))
    return False


def _light_through(design: FoundDesign) -> float | None:
    """The share of the light that glass and coatings let through, at the worst colour."""
    known = [share for share in design.measures.transmission if share is not None]
    return min(known) if known and len(known) == len(design.measures.transmission) else None


def other_coatings_sentence(judged: Sequence[FoundDesign]) -> str:
    """What lenses without a coating for the wavelengths gain, from the designs of one search with
    any coating (``COATED_JUDGED`` of its designs without such lenses are judged in any case)."""
    coated = [design for design in judged if design.all_coated]
    others = [design for design in judged if not design.all_coated]
    if not coated or not others:
        return ""
    one, other = (max(some, key=lambda design: design.score) for some in (coated, others))
    if one.score[0] != other.score[0]:  # one was judged as built, the other was not
        return ""
    gain = other.score[1] - one.score[1]
    how = "as built" if one.score[0] else "on paper"
    figures = f"Strehl ratio {other.score[1]:.2f} {how}, {one.score[1]:.2f} without them"
    if gain >= SEARCHES_DIFFER:
        # The coated designs that this search came upon are not the best there are: for a scan and tube
        # lens together 0.64, where a search among coated lenses alone finds 0.85
        said = (
            f"Lenses without a coating for these colours gain at most {gain:.2f} here: {figures}, "
            "and a search with coatings for the colours alone may find better"
        )
    else:
        said = (
            f"Lenses without a coating for these colours gain nothing to speak of here: {figures}"
        )
    through, coated_through = _light_through(other), _light_through(one)
    if through is not None and coated_through is not None:
        said += (
            f". They let {100.0 * through:.0f} % of the light through instead of "
            f"{100.0 * coated_through:.0f} %"
        )
    return f"{said}."


def compare_lens_counts(
    result: TubeLensResult,
    judged: Sequence[FoundDesign],
    beside: Sequence[tuple[FoundDesign | None, str]],
    searched: Sequence[int],
    impossible: dict[int, str] | None = None,
    counts: Sequence[int] = LENS_COUNTS,
    most_possible: int | None = None,
    first: FoundDesign | None = None,
) -> None:
    """Fill in a result's best design with each number of lenses, the advice, and what lenses
    without a coating for the wavelengths gain.

    Parameters
    ----------
    result : TubeLensResult
        Changed.
    judged, searched, impossible, counts, first
        As ``lens_counts.quality_by_lens_count``.
    beside : sequence of (FoundDesign or None, str)
        The simple designs it is compared with, those there are.
    most_possible : int, optional
        As ``lens_counts.lens_count_advice``.
    """
    if not judged:
        return
    result.other_coatings = other_coatings_sentence(judged)
    if result.other_coatings:
        result.covered.append(result.other_coatings)
    known = [(design, what) for design, what in beside if design is not None]
    result.by_lens_count = quality_by_lens_count(
        judged, known, searched, impossible, result.designs, counts, result.stopped, first=first
    )
    rows = result.by_lens_count
    if result.stopped and sum(row.strehl is not None for row in rows) < 2:
        return  # ended before there was anything to choose between
    result.lens_count_advice = lens_count_advice(rows, most_possible=most_possible)
