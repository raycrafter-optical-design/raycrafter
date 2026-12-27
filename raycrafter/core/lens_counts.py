"""Quality against number of lenses, for one request (#593): the best design found with one, two
and three lenses side by side, and whether another lens is worth it.

``quality_by_lens_count`` makes it from the designs that a search has already judged; nothing is
searched again. A number of lenses that the search left out (``fewest_lenses``, ``most_lenses``) is said
to be so. The figure is the median Strehl ratio as built that the search ranks by.

Another lens costs money, light, length and work, so it has to add ``WORTH_A_LENS``, and more than so
few builds can be wrong by; near ties go to fewer lenses. It has no Qt code.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from typing import Any

from raycrafter.core.searched_design import GOOD_STREHL, LIKELY_ERRORS, _plain

LENS_COUNTS = (1, 2, 3)
AS_GOOD_STREHL = 0.01
WORTH_A_LENS = 0.05  # what a further lens must add to the Strehl ratio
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


def quality_by_lens_count(
    designs: Sequence[Any],
    beside: Sequence[tuple[Any, str]],
    searched: Sequence[int],
    impossible: dict[int, str] | None = None,
    listed: Sequence[Any] = (),
    counts: Sequence[int] = LENS_COUNTS,
    ended: bool = False,
) -> list[LensCountQuality]:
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
    """
    positions = {id(design): place for place, design in enumerate(listed, start=1)}
    rows = []
    for count in counts:
        if impossible and count in impossible:
            rows.append(LensCountQuality(count, False, note=impossible[count]))
            continue
        was_searched = count in searched
        found = [each for each in designs if len(each.parts) == count]
        extra = [(each, what) for each, what in beside if len(each.parts) == count]
        known = [each for each in [*found, *(each for each, _ in extra)] if each is not None]
        if not known:
            note = "not searched"
            if was_searched:
                note = ENDED if ended else NONE_JUDGED
            rows.append(LensCountQuality(count, was_searched, note=note))
            continue
        highest = max(each.score for each in known)
        # Of designs as good as the best for any use, one that is listed, then the shortest
        as_good = [
            each
            for each in known
            if each.score[0] == highest[0] and each.score[1] >= highest[1] - AS_GOOD_STREHL
        ]
        best = min(as_good, key=lambda each: (id(each) not in positions, each.measures.length_mm))
        note = next((what for each, what in extra if each is best), "")
        if not was_searched:
            note = f"not searched: this is {note}"
        same_kind = sum(each.score[0] == best.score[0] for each in known)
        rows.append(_of_design(best, positions.get(id(best), 0), was_searched, same_kind, note))
    return rows


def lens_count_advice(rows: Sequence[LensCountQuality]) -> str:
    """How many lenses to take, in plain words."""
    known = [row for row in rows if row.strehl is not None]
    if not known:
        return ""
    how = "as built" if all(row.as_built for row in known) else "on paper"

    def value(row: LensCountQuality) -> float:
        strehl = row.strehl if how == "as built" else row.strehl_on_paper
        assert strehl is not None
        return strehl

    chosen = known[0]
    said = [f"{COUNT_WORDS[chosen.lenses].capitalize()}: {value(chosen):.2f} {how}."]
    for row in known[1:]:
        gain = value(row) - value(chosen)
        error = math.hypot(row.strehl_error, chosen.strehl_error) if how == "as built" else 0.0
        change = f"{value(chosen):.2f} → {value(row):.2f} {how}"
        lens = f"A {ORDINALS[row.lenses]} lens"
        if gain < WORTH_A_LENS:
            verdict = f"gains {gain:.2f}" if gain >= 0.005 else "gains nothing"
            if round(gain, 2) >= WORTH_A_LENS:  # e.g. 0.047: "gains 0.05" would contradict the rule
                verdict = f"gains just under {WORTH_A_LENS:.2f}"
            said.append(f"{lens} {verdict} ({change}): not worth it.")
        elif gain <= LIKELY_ERRORS * error:
            said.append(f"{lens} may gain {gain:.2f} ({change}), too close to call: not worth it.")
        else:
            needed = value(chosen) < GOOD_STREHL and (
                value(row) >= GOOD_STREHL or gain >= A_NEEDED_LENS
            )
            said.append(f"{lens} is {'needed' if needed else 'worth it'}: {change}.")
            chosen = row
    left_out = [row for row in rows if row.strehl is None or not row.searched]
    for row in left_out:
        if row.note and row.strehl is None:
            said.append(f"{COUNT_WORDS[row.lenses].capitalize()}: {row.note}.")
        elif row.note:
            said.append(f"({COUNT_WORDS[row.lenses].capitalize()} {row.note}.)")
    said.append(f"Take {COUNT_WORDS[chosen.lenses]}: {chosen.name}.")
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
