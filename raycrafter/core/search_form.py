"""The form of a search for lenses, as plain data (#593): what is asked, in which words, with which
starting values, and what the window says beside each value.

Each search describes its form with a ``SearchForm``; the window (``raycrafter.gui.search_values``)
draws it. A form has a few rows that must be right, and more rows, folded away, whose starting
values suit most designs. ``search_forms`` holds the forms, and the rows that all of them share.

It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import Any

from raycrafter.core.search_sketch import Sketch

# The kinds of box
NUMBER = "number"  # a number box
CHOICE = "choice"  # a drop-down
JOINED = "joined"  # joined buttons, for two to five short choices
TICK = "tick"  # a tick box with its own text
HOUSING = "housing"  # a button for the drawing and sizes of the detector chosen in front of it
TEXT = "text"  # a line of text

Values = Mapping[str, Any]

SHORTEST_WAVELENGTH_NM = 180.0  # of the light that catalogue lenses are made for
LONGEST_WAVELENGTH_NM = 12000.0
FROM_NM, TO_NM = "from_nm", "to_nm"  # the boxes of the range of wavelengths
WAVELENGTHS_IN_A_RANGE = 5


@dataclass(frozen=True)
class Box:
    """One box of a row.

    Attributes
    ----------
    key : str
        Its value's name in the values of the form.
    kind : str
        ``NUMBER``, ``CHOICE``, ``JOINED``, ``TICK``, ``TEXT`` or ``HOUSING``.
    start : Any
        The starting value: a number, the value of a choice, True or False, or a text; of a
        ``HOUSING`` box a detector as plain data (``detector_parts.own_plain``). Its key is also
        the choice, in the box in front of it, that stands for a detector of the user's own.
    unit : str
        After the number, with its space; for a text box, a label behind it.
    sign : str
        In front of a number, in its box, with its space: "\u00b1 " for an angle either side of
        the axis. The value stays the plain number.
    limits : (float, float)
        Of a number.
    decimals : int
    choices : tuple of (Any, str)
        Each value and what it is called.
    text : str
        Of a tick box; for any other box, the words in front of it.
    tip : str
        A few words that name the box.
    follows : callable or None
        For a limit that depends on other values: what it is, from the values of the form, as long
        as the user has not typed one; None leaves it as it is. ``start`` is what it gives for the
        starting values.
    shown : callable or None
        For a box that only some values of the others need: whether it is shown, from the values.
        None: always.
    empty : str
        For a number that need not be given: what stands in the box for its least value, 0.
    refused : callable or None
        For a ``JOINED`` box: the choices that cannot be used with the values of the others, each
        with the reason. They are greyed. If the one chosen becomes one of them, the next one down
        takes its place, until it can be used again.
    before : callable or None
        For a box that searches saved earlier had not: what they went by, from their values.
    """

    key: str
    kind: str
    start: Any
    unit: str = ""
    limits: tuple[float, float] = (0.0, 10000.0)
    decimals: int = 0
    choices: tuple[tuple[Any, str], ...] = ()
    text: str = ""
    tip: str = ""
    follows: Callable[[Values], Any] | None = None
    shown: Callable[[Values], bool] | None = None
    empty: str = ""
    sign: str = ""
    refused: Callable[[Values], dict[Any, str]] | None = None
    before: Callable[[Values], Any] | None = None


EITHER_SIDE = "\u00b1 "  # ``Box.sign`` of an angle either side of the axis


def number(
    key: str,
    start: float,
    unit: str,
    limits: tuple[float, float],
    decimals: int = 0,
    text: str = "",
    tip: str = "",
    empty: str = "",
    sign: str = "",
) -> Box:
    """A number box."""
    return Box(
        key, NUMBER, start, unit, limits, decimals, text=text, tip=tip, empty=empty, sign=sign
    )


# How strictly a search holds to a number
EXACTLY, AT_MOST, AT_LEAST, UP_TO = "exactly", "at most", "at least", "all up to this"
WITHIN = "within"  # in front of a box with the allowance
HELD = (EXACTLY, AT_MOST, AT_LEAST, UP_TO)


@dataclass(frozen=True)
class Row:
    """A row of the form: a name, one or more boxes, and a few words beside them.

    Attributes
    ----------
    key : str
    name : str
    boxes : tuple of Box
    hint : str
        Shown beside the boxes, unless ``SearchForm.hints`` has something for these values.
    switch : bool or None
        True or False for a row that is switched on by a tick box in front of its name (its
        value is under the row's own key), and starts so; None for a row that always counts.
    held : str
        For a row with a number to type, how strictly the search holds to it, one of ``HELD``; it
        is shown before the hint. Empty where a box says it: "within" 1 %, "at most" 120 fs.
    shown : callable or None
        As ``Box.shown``, for the whole row.
    words_below : bool
        True for words that help to choose: they stand under the boxes, where a sentence has room.
    """

    key: str
    name: str
    boxes: tuple[Box, ...]
    hint: str = ""
    switch: bool | None = None
    held: str = ""
    shown: Callable[[Values], bool] | None = None
    words_below: bool = False


def _no_hints(_values: Values) -> dict[str, str]:
    return {}


def _no_problem(_values: Values) -> tuple[str, str]:
    return "", ""


def _nothing_missing() -> str:
    return ""


@dataclass(frozen=True)
class Family:
    """Searches that share one card on the first page. Their forms start with a drop-down that goes
    from one to the other; each keeps values of its own.

    Attributes
    ----------
    name, sentence : str
        Of the card, as ``SearchForm``'s.
    row : str
        What stands in front of the drop-down.
    choices : tuple of (str, str)
        The key of each form, and what it is called in the drop-down. The card shows the drawing of the
        first.
    """

    name: str
    sentence: str
    row: str
    choices: tuple[tuple[str, str], ...]


@dataclass(frozen=True)
class SearchForm:
    """The form of one search.

    Attributes
    ----------
    key : str
        The search's name in the program.
    name : str
        What is built, e.g. "Tube lens".
    sentence : str
        What it does, in one short sentence, for the first page.
    rows, more : tuple of Row
        The few that must be right, and those folded away.
    sketch : callable
        The drawing of what the values mean, from the values.
    asked : callable
        From the values, what is asked for in one line.
    outlook : callable
        From the values, what can be said before the search: how long it takes, and the most that
        any lenses could do. Each a heading and a sentence.
    folded : callable
        From the values, what the folded rows say, in one line.
    hints : callable
        From the values, the words beside a row, by its key.
    problem : callable
        From the values, the key of the row that makes no sense and why; two empty texts if the
        search can start. A key that no row has is for what is wrong elsewhere, as on the bench.
    family : Family or None
        Those it shares a card with.
    missing : callable
        What the bench lacks for this search, as a sentence for its card, which is then greyed;
        empty if it can be chosen.
    """

    key: str
    name: str
    sentence: str
    rows: tuple[Row, ...]
    more: tuple[Row, ...]
    sketch: Callable[[Values], Sketch]
    asked: Callable[[Values], str]
    outlook: Callable[[Values], list[tuple[str, str]]]
    folded: Callable[[Values], str]
    hints: Callable[[Values], dict[str, str]] = _no_hints
    problem: Callable[[Values], tuple[str, str]] = _no_problem
    family: Family | None = None
    missing: Callable[[], str] = _nothing_missing

    @property
    def every_row(self) -> tuple[Row, ...]:
        """All rows, the folded ones last."""
        return self.rows + self.more

    def starting_values(self) -> dict[str, Any]:
        """Every value as the form starts with it."""
        values: dict[str, Any] = {}
        for row in self.every_row:
            if row.switch is not None:
                values[row.key] = row.switch
            for box in row.boxes:
                values[box.key] = box.start
        return values


def with_follower(form: SearchForm, box_key: str, follows: Callable[[Values], float]) -> SearchForm:
    """The form with one number that follows the others until it is typed (``Box.follows``)."""

    def changed(row: Row) -> Row:
        boxes = tuple(
            replace(box, follows=follows, start=follows(form.starting_values()))
            if box.key == box_key
            else box
            for box in row.boxes
        )
        return replace(row, boxes=boxes)

    return replace(form, rows=tuple(map(changed, form.rows)), more=tuple(map(changed, form.more)))


def without_rows(form: SearchForm, *keys: str) -> SearchForm:
    """The form without the rows of these keys, for a search that does not take them. What the form
    says of its values is worked out as if they were left as they start."""
    start = form.starting_values()

    def filled(values: Values) -> dict[str, Any]:
        return {**start, **values}

    return replace(
        form,
        rows=tuple(row for row in form.rows if row.key not in keys),
        more=tuple(row for row in form.more if row.key not in keys),
        sketch=lambda values: form.sketch(filled(values)),
        asked=lambda values: form.asked(filled(values)),
        outlook=lambda values: form.outlook(filled(values)),
        folded=lambda values: form.folded(filled(values)),
        hints=lambda values: {
            key: words for key, words in form.hints(filled(values)).items() if key not in keys
        },
        problem=lambda values: form.problem(filled(values)),
    )


def wavelengths_of(values: Values) -> tuple[float, ...]:
    """The wavelengths (nm) a search works with, for the range that the form gives: its two ends
    and those between them, evenly spread; one if the ends are the same.

    The worst Strehl ratio of an achromat f = 200 mm over 450 to 650 nm, looked at closely
    (17 wavelengths), is up to 0.08 below that of the ends and the middle alone, and 0.02 below
    that of five (``WAVELENGTHS_IN_A_RANGE``): between the ends its focus goes there and back.

    Raises
    ------
    ValueError
        If the range is the wrong way round.
    """
    shortest, longest = float(values[FROM_NM]), float(values[TO_NM])
    if shortest > longest:
        raise ValueError("The second wavelength must be the longer one")
    if shortest == longest:
        return (shortest,)
    step = (longest - shortest) / (WAVELENGTHS_IN_A_RANGE - 1)
    return tuple(round(shortest + step * n, 1) for n in range(WAVELENGTHS_IN_A_RANGE))
