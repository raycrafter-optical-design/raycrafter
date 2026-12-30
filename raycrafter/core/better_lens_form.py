"""The form of the search for a better lens in the place of one lens of the present design (#593).

Unlike the other forms (``search_forms``) it is made for the design on the bench: which of its lenses
can be swapped, what the design is for, and what it does now. The light and its wavelengths are the
design's own, so the form does not ask for them. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from raycrafter.core.folded_drawing import FoldedDrawing
from raycrafter.core.search_form import (
    AT_MOST,
    CHOICE,
    NUMBER,
    Box,
    Row,
    SearchForm,
    Values,
    number,
)
from raycrafter.core.search_forms import (
    BETTER_LENS,
    FREE_SPACE,
    PULSE,
    maker_words,
    makers_row,
    pulse_row,
    shared_hints,
    shared_problem,
    space_row,
    time_words,
    within_box,
)
from raycrafter.core.search_limits import BEFORE, BEHIND, BETWEEN
from raycrafter.core.search_sketch import Sketch

LENS, TASK, KIND, TIMES, LONGEST = "lens", "task", "kind", "times", "limit_length"  # the rows
TIMES_WITHIN = "times_within"
TIMES_DECIMALS = 3
SPACE_PLACES = {
    BEFORE: "in front of this lens",
    BEHIND: "behind this lens",
    BETWEEN: "between any two lenses",
}
UNADJUSTED = "not adjusted: its magnification may change"
ROUND_MM = 10.0  # the length to start with is the present one, up to the next of these


def better_lens_form(
    lenses: tuple[tuple[int, str], ...],
    chosen: int,
    tasks: Mapping[str, str],
    likely: str,
    times_now: Mapping[str, float | None],
    length_mm: float,
    wavelengths: str,
    drawing: FoldedDrawing,
    slow_part: str,
    has_two_lenses: bool = True,
) -> SearchForm:
    """Another lens in the place of one lens of the present design.

    Parameters
    ----------
    lenses : tuple of (int, str)
        The lenses that can be swapped: each one's place among the elements, and its name.
    chosen : int
        The place of the lens whose menu was used.
    tasks : mapping of str to str
        What the design may be for: ``DesignRequest.task`` and its words.
    likely : str
        The task to start with.
    times_now : mapping of str to float or None
        For the tasks that have it, how many times the design makes the beam wider, or the image
        larger, now; None where it is not adjusted, so that its figure means nothing.
    length_mm : float
        The present design's length, as ``DesignRequest.longest_mm`` has it.
    wavelengths : str
        Those of the design, in words.
    drawing : FoldedDrawing
        The present design's (``search_report.drawing_of``).
    slow_part : str
        A part of the design that makes the search much slower; empty if there is none.
    has_two_lenses : bool
        False if there is no place between two lenses, to keep free.
    """
    names: dict[Any, str] = dict(lenses)

    def times_of(values: Values) -> float | None:
        times = times_now.get(values[TASK])
        return None if times is None else round(times, TIMES_DECIMALS)

    def outlook(values: Values) -> list[tuple[str, str]]:
        return [
            (
                "Your own lens is in the comparison",
                "With its gaps set again and, where that helps, turned round: that alone may be "
                "enough.",
            ),
            (
                f"With your design's own light, {wavelengths}",
                "Every lens is judged in the light and at the places that your design has.",
            ),
            (
                "No builds are simulated",
                "The figures are those of the design with every part in its place. What parts off their "
                "places cost, the tolerance analysis says once the lens is on the bench.",
            ),
            (
                "It can take much longer than a few minutes",
                f"Your design has {slow_part}, which is slow to trace. End it early with the best "
                "so far whenever you like.",
            )
            if slow_part
            else time_words("1 to 2 minutes"),
        ]

    def hints(values: Values) -> dict[str, str]:
        said = shared_hints(values)
        if times_now.get(values[TASK], 1.0) is None:
            said[TASK] = UNADJUSTED
        return said

    def folded(values: Values) -> str:
        words = [maker_words(values)]
        words.append(f"up to {values['longest']:g} mm long" if values[LONGEST] else "any length")
        if values[FREE_SPACE]:
            words.append(f"{values['free_mm']:g} mm free {SPACE_PLACES[values['free_where']]}")
        if values[PULSE]:
            words.append(f"pulses up to {values['stretched_fs']:g} fs")
        return ", ".join(words)

    start = times_now.get(likely)
    places = tuple(place for place in SPACE_PLACES if has_two_lenses or place != BETWEEN)
    return SearchForm(
        BETTER_LENS,
        "A better lens",
        "Tries the lenses of the catalogue in the place of one of yours.",
        rows=(
            Row(
                LENS,
                "Lens to swap",
                (Box(LENS, CHOICE, chosen, choices=lenses, tip="Which lens"),),
                "marked in the drawing",
            ),
            Row(
                TASK,
                "The design is to",
                (
                    Box(
                        TASK,
                        CHOICE,
                        likely,
                        choices=tuple(tasks.items()),
                        tip="What it is judged by",
                    ),
                ),
            ),
            Row(
                TIMES,
                "Magnification",
                (
                    Box(
                        TIMES,
                        NUMBER,
                        round(start or 1.0, TIMES_DECIMALS),
                        "\u00d7",
                        (-1000.0, 1000.0),
                        TIMES_DECIMALS,
                        follows=times_of,
                        tip="Of the whole design",
                    ),
                    within_box(TIMES_WITHIN, 1.0),
                ),
                "as it is now, unless you type another",
                shown=lambda values: times_now.get(values[TASK]) is not None,
            ),
            Row(
                KIND,
                "Kind of lens",
                (
                    Box(
                        "same_kind",
                        CHOICE,
                        False,
                        choices=((False, "any kind"), (True, "the kind of yours")),
                        tip="An achromat for an achromat, or any lens",
                    ),
                ),
                "the other lenses stay, the gaps beside it change",
            ),
        ),
        more=(
            makers_row(),
            Row(
                LONGEST,
                "Longest design",
                (number("longest", ROUND_MM * (length_mm // ROUND_MM + 1), " mm", (1.0, 5000.0)),),
                f"now {length_mm:.0f} mm",
                switch=False,
                held=AT_MOST,
            ),
            space_row(places, 50.0, SPACE_PLACES),
            pulse_row(),
        ),
        sketch=lambda values: Sketch(design=drawing, chosen=values[LENS]),
        asked=lambda values: f"in place of {names[values[LENS]]}, to {tasks[values[TASK]]}",
        outlook=outlook,
        hints=hints,
        folded=folded,
        problem=shared_problem,
    )
