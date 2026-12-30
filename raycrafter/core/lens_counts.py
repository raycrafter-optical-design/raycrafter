"""Quality against number of lenses, for one request (#593): the best design found with each number
of lenses side by side, and whether another lens is worth it.

``quality_by_lens_count`` makes it from the designs that a search has already judged; nothing is
searched again. A number of lenses that the search left out (``fewest_lenses``, ``most_lenses``) is said
to be so. The figure is the median Strehl ratio as built that the search ranks by.

Another lens costs money, light, length and work, so it has to add ``WORTH_A_LENS``, and more than so
few builds can be wrong by; near ties go to fewer lenses. A difference no larger than that between
two searches of the same question is called "about the same".

A search that ranks by another figure has its own ``CountRule`` and its own kind of row (the light on
a detector: ``collection_results.LIGHT_RULE``). It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import asdict, dataclass
from typing import Any

from raycrafter.core.searched_design import GOOD_STREHL, LIKELY_ERRORS, _plain

LENS_COUNTS = (1, 2, 3)
AS_GOOD_STREHL = 0.01
WORTH_A_LENS = 0.05  # what a further lens must add to the Strehl ratio
MORE_LENSES = "Further lenses may gain more."
BEST = "Best design"
BEST_OF_FEWER = (
    "Best design with fewer lenses"  # one with more is a little better, but not worth it
)
SEARCHES_DIFFER = 0.01  # two searches of one question may find this much more or less
A_NEEDED_LENS = 0.2  # from here, or where it makes the design good, it is said to be needed
ENDED = "not known, as the search was ended before"
NONE_JUDGED = "searched, but none was found, or none that RayCrafter's check let through"
COUNT_WORDS = {
    1: "one lens",
    2: "two lenses",
    3: "three lenses",
    4: "four lenses",
    5: "five lenses",
    6: "six lenses",
}
ORDINALS = {2: "second", 3: "third", 4: "fourth", 5: "fifth", 6: "sixth"}


@dataclass
class LensCountQuality:
    """The best design with one number of lenses. It is flat: numbers and words only.

    Attributes
    ----------
    lenses : int
    searched : bool
        False if this number was not part of the search.
    name : str
        The design's parts, front to back; empty if there is none.
    position : int
        Where it stands in the result's ``designs``, from 1; 0 if it is not among them.
    strehl : float or None
        What the numbers of lenses are compared by: the median as built (its worst point of the
        field and worst wavelength), or without builds the Strehl ratio on paper.
    strehl_error : float
        The standard error of that median; 0 on paper.
    as_built : bool
        Which of the two ``strehl`` is.
    strehl_on_paper, length_mm : float or None
    different_parts : int
        How many different parts there are to buy.
    light_passed : float or None
        What glass and coatings pass at the worst wavelength (0 to 1); None if not known.
    gdd_fs2 : float or None
        What the glass adds to a pulse's dispersion; None if not known.
    compared : int
        How many designs of this number of lenses were judged in the same way.
    note : str
        Why there is no design, or what is particular about it.
    """

    lenses: int
    searched: bool
    name: str = ""
    position: int = 0
    strehl: float | None = None
    strehl_error: float = 0.0
    as_built: bool = False
    strehl_on_paper: float | None = None
    length_mm: float | None = None
    different_parts: int = 0
    light_passed: float | None = None
    gdd_fs2: float | None = None
    compared: int = 0
    note: str = ""

    @property
    def figure(self) -> float | None:
        """What the numbers of lenses are compared by."""
        return self.strehl

    @property
    def figure_error(self) -> float:
        """Its uncertainty."""
        return self.strehl_error

    @property
    def figure_on_paper(self) -> float | None:
        """The figure to compare by if not every row has one as built."""
        return self.strehl_on_paper

    def to_plain(self) -> dict:
        """As plain data, for JSON."""
        return _plain(asdict(self))


def _of_design(
    design: Any, position: int, searched: bool, compared: int, note: str = ""
) -> LensCountQuality:
    """A ``tube_lens_result.FoundDesign`` as a row."""
    measures = design.measures
    built = measures.as_built
    passed = [each for each in measures.transmission if each is not None]
    pulse = design.space_and_pulse
    return LensCountQuality(
        lenses=len(design.parts),
        searched=searched,
        name=design.name,
        position=position,
        strehl=design.score[1],
        strehl_error=0.0 if built is None else built.median_error,
        as_built=built is not None,
        strehl_on_paper=min(measures.strehl),
        length_mm=measures.length_mm,
        different_parts=len({(part.vendor, part.part_number) for part in design.parts}),
        light_passed=min(passed) if len(passed) == len(measures.transmission) and passed else None,
        gdd_fs2=None if pulse is None else pulse.gdd_fs2,
        compared=compared,
        note=note,
    )


@dataclass(frozen=True)
class CountRule:
    """By which figure numbers of lenses are compared, and what a further lens must add to it.

    Attributes
    ----------
    row : callable
        A design as a row: from the design, its place in the list, whether its number of lenses was
        searched, how many were compared, and a note. A row has ``lenses``, ``searched``, ``name``,
        ``note``, ``as_built``, ``figure``, ``figure_error`` and ``figure_on_paper``.
    none : callable
        The row of a number of lenses with no design: from the number, whether it was searched, and
        a note.
    score : callable
        Of a design: (class, figure); of designs of the same class the higher figure is better.
    length_mm, lens_count : callable
        Of a design.
    as_good : float
        Designs this near the best are as good: the shortest of them is shown.
    worth : float
        What a further lens must add.
    differ : float
        What two searches of the same question may differ by: a gain within it is none that can be
        relied on, and is called "about the same".
    needed, good : float
        A lens that adds ``needed``, or brings the figure to ``good``, is called needed.
    figure : callable
        The words for a figure.
    reach : (str, str)
        What one lens, or several, do with it: "Two lenses" + this + the figure.
    how : (str, str)
        Behind a figure: as built, and on paper.
    """

    row: Callable[..., Any] = _of_design
    none: Callable[..., Any] = LensCountQuality
    score: Callable[[Any], tuple[float, float]] = lambda design: design.score
    length_mm: Callable[[Any], float] = lambda design: design.measures.length_mm
    lens_count: Callable[[Any], int] = lambda design: len(design.parts)
    as_good: float = AS_GOOD_STREHL
    worth: float = WORTH_A_LENS
    differ: float = SEARCHES_DIFFER
    needed: float = A_NEEDED_LENS
    good: float = GOOD_STREHL
    figure: Callable[[float], str] = lambda value: f"{value:.2f}"
    reach: tuple[str, str] = (
        "reaches a Strehl ratio of about {}",
        "reach a Strehl ratio of about {}",
    )
    how: tuple[str, str] = (" as built", " on paper")


STREHL_RULE = CountRule()


def quality_by_lens_count(
    designs: Sequence[Any],
    beside: Sequence[tuple[Any, str]],
    searched: Sequence[int],
    impossible: dict[int, str] | None = None,
    listed: Sequence[Any] = (),
    counts: Sequence[int] = LENS_COUNTS,
    ended: bool = False,
    rule: CountRule = STREHL_RULE,
    first: Any = None,
) -> list[Any]:
    """The best design of each number of lenses.

    Parameters
    ----------
    designs : sequence of FoundDesign
        All that the search judged, listed or not.
    beside : sequence of (FoundDesign, str)
        Simple designs it judged for comparison, and what each is: taken where the search did not
        look at their number of lenses, or found nothing better.
    searched : sequence of int
        The numbers of lenses the search looked at.
    impossible : dict, optional
        Numbers of lenses that cannot do the task, and why.
    listed : sequence of FoundDesign, optional
        Those the user is shown: taken before others as good.
    counts : sequence of int, optional
        The numbers of lenses to have a row for.
    ended : bool, optional
        True if the search was ended early: a number of lenses without a design may well have one.
    rule : CountRule, optional
    first : FoundDesign, optional
        One of ``designs`` to take for its number of lenses if none has a higher figure, though a
        shorter one may be as good.

    Returns
    -------
    list of LensCountQuality, or of the rows that ``rule`` makes.
    """
    positions = {id(design): place for place, design in enumerate(listed, start=1)}
    rows = []
    for count in counts:
        if impossible and count in impossible:
            rows.append(rule.none(count, False, note=impossible[count]))
            continue
        was_searched = count in searched
        found = [each for each in designs if rule.lens_count(each) == count]
        extra = [(each, what) for each, what in beside if rule.lens_count(each) == count]
        known = [each for each in [*found, *(each for each, _ in extra)] if each is not None]
        if not known:
            note = "not searched"
            if was_searched:
                note = ENDED if ended else NONE_JUDGED
            rows.append(rule.none(count, was_searched, note=note))
            continue
        highest = max(rule.score(each) for each in known)
        # Of designs as good as the best for any use, one that is listed, then the shortest
        as_good = [
            each
            for each in known
            if rule.score(each)[0] == highest[0]
            and rule.score(each)[1] >= highest[1] - rule.as_good
        ]
        best = min(as_good, key=lambda each: (id(each) not in positions, rule.length_mm(each)))
        if any(each is first for each in known) and rule.score(first) == highest:
            best = first
        note = next((what for each, what in extra if each is best), "")
        if not was_searched:
            note = f"not searched: this is {note}"
        same_kind = sum(rule.score(each)[0] == rule.score(best)[0] for each in known)
        rows.append(rule.row(best, positions.get(id(best), 0), was_searched, same_kind, note))
    return rows


def lens_count_advice(
    rows: Sequence[Any], rule: CountRule = STREHL_RULE, most_possible: int | None = None
) -> str:
    """How many lenses to take, in plain words.

    Parameters
    ----------
    rows : sequence of LensCountQuality, or of the rows that ``rule`` makes
    rule : CountRule, optional
    most_possible : int, optional
        The most lenses that this kind of search can be asked for: if the last one that was allowed
        was worth it, and more can be, the advice says that more lenses may gain more.
    """
    known = [row for row in rows if row.figure is not None]
    if not known:
        return ""
    is_built = all(row.as_built for row in known)
    how = rule.how[0] if is_built else rule.how[1]

    def value(row: Any) -> float:
        figure = row.figure if is_built else row.figure_on_paper
        assert figure is not None
        return figure

    def one_more(row: Any) -> str:
        """What the lens brings that makes ``row`` of ``chosen``."""
        before, now = rule.figure(value(chosen)), rule.figure(value(row))
        gain = value(row) - value(chosen)
        error = math.hypot(row.figure_error, chosen.figure_error) if is_built else 0.0
        lens = f"dding a {ORDINALS[row.lenses]}"
        # "this" is the figure said last: with another in between it is said again
        rises = f"it increases this {'' if said[-1] is start else f'from {before} '}to {now}"
        if gain <= -rule.differ - 1e-9:
            return f" A{lens} gains nothing."
        if abs(gain) <= rule.differ + 1e-9 or before == now:
            return f" A{lens} makes little difference ({now})."
        if gain < rule.worth:
            return f" A{lens} is not worthwhile, as {rises.replace('it ', 'it only ', 1)}."
        if gain <= LIKELY_ERRORS * error:
            return f" A{lens} may bring {now}, but that is too close to call."
        needed = value(chosen) < rule.good and (value(row) >= rule.good or gain >= rule.needed)
        is_so = (
            f"dding a {ORDINALS[row.lenses]} is {'needed' if needed else 'worthwhile'}, as {rises}."
        )
        return f"; a{is_so}" if said[-1] is start else f" A{is_so}"

    chosen = known[0]
    count = COUNT_WORDS[chosen.lenses].capitalize()
    start = f"{count} {rule.reach[chosen.lenses > 1].format(rule.figure(value(chosen)))}{how}"
    said = [start]
    for row in known[1:]:
        words = one_more(row)
        if said[-1] is start and not words.startswith(";"):
            words = "." + words
        said.append(words)
        if "worthwhile, as it increases" in words or "needed, as" in words:
            chosen = row
    said = ["".join(said) + "." * (len(said) == 1)]
    left_out = [row for row in rows if row.figure is None or not row.searched]
    for row in left_out:
        if row.note == NONE_JUDGED:
            said.append(f"No design with {COUNT_WORDS[row.lenses]} was found.")
        elif row.note and row.figure is None:
            said.append(f"{COUNT_WORDS[row.lenses].capitalize()}: {row.note}.")
        elif row.note:
            said.append(f"({COUNT_WORDS[row.lenses].capitalize()} {row.note}.)")
    most = max((row.lenses for row in rows if row.searched), default=chosen.lenses)
    if (
        most_possible is not None
        and most < most_possible
        and chosen.lenses == most
        and chosen is not known[0]
    ):
        said.append(MORE_LENSES)
    is_best = rule.figure(value(chosen)) == rule.figure(max(map(value, known)))
    said.append(f"{BEST if is_best else BEST_OF_FEWER}: {chosen.name}.")
    return " ".join(said)


def lens_count_table(rows: Sequence[LensCountQuality]) -> str:
    """The rows for printing."""
    lines = [
        f"{'lenses':<8}{'built':>7}{'paper':>7}{'long mm':>9}{'different':>11}{'passes %':>10}"
        f"{'GDD fs2':>9}  parts"
    ]
    for row in rows:
        if row.strehl is None:
            lines.append(f"{row.lenses:<8}{row.note}")
            continue
        built = f"{row.strehl:.2f}" if row.as_built else "-"
        passes = "-" if row.light_passed is None else f"{100.0 * row.light_passed:.1f}"
        gdd = "-" if row.gdd_fs2 is None else f"{row.gdd_fs2:.0f}"
        note = f"  ({row.note})" if row.note else ""
        lines.append(
            f"{row.lenses:<8}{built:>7}{row.strehl_on_paper:>7.2f}{row.length_mm:>9.0f}"
            f"{row.different_parts:>11}{passes:>10}{gdd:>9}  {row.name}{note}"
        )
    return "\n".join(lines)
