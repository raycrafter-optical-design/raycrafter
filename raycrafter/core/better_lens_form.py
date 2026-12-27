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
    maker_words,
    makers_row,
    time_words,
    within_box,
)
from raycrafter.core.search_sketch import Sketch

LENS, TASK, KIND, TIMES, LONGEST = "lens", "task", "kind", "times", "limit_length"  # the rows
TIMES_WITHIN = "times_within"
TIMES_DECIMALS = 3
UNADJUSTED = "not adjusted now, so its magnification may change a little"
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
                "The figures are those of the design itself. What to expect in practice, "
                "tolerancing says once the lens is on the bench.",
            ),
            (
                "It can take much longer than five minutes",
                f"Your design has {slow_part}, which is slow to trace. End it early with the best "
                "so far whenever you like.",
            )
            if slow_part
            else time_words("1 to 5 minutes"),
        ]

    start = times_now.get(likely)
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
        ),
        sketch=lambda values: Sketch(design=drawing, chosen=values[LENS]),
        asked=lambda values: f"in place of {names[values[LENS]]}, to {tasks[values[TASK]]}",
        outlook=outlook,
        hints=lambda values: {TASK: UNADJUSTED} if times_now.get(values[TASK], 1.0) is None else {},
        folded=lambda values: (
            maker_words(values)
            + (f", up to {values['longest']:g} mm long" if values[LONGEST] else ", any length")
        ),
        problem=lambda values: (
            ("", "")
            if values["thorlabs"] or values["edmund"]
            else ("makers", "Choose at least one maker")
        ),
    )
