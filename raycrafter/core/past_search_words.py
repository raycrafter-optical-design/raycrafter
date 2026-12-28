"""What the list of past searches says of each, in words (#593): its values, those that differ from the
search before it, its best design, and when it was run. See ``saved_searches``. It has no Qt code.
"""

from __future__ import annotations

from collections.abc import Sequence
from datetime import date, datetime, timedelta
from typing import Any

from raycrafter.core.saved_searches import SaidValue, SavedSearch, counted_values
from raycrafter.core.search_form import HOUSING, NUMBER, TEXT, TICK, Box, SearchForm, Values
from raycrafter.core.search_report import SearchReport, design_figures

MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
NO_DESIGN = "no design"
SWITCHED = {True: "yes", False: "no"}


def said_values(form: SearchForm, values: Values, with_hidden: bool) -> tuple[SaidValue, ...]:
    """Each value that counts (``counted_values``, which has ``with_hidden``), in words."""
    counted = counted_values(form, values, with_hidden)
    said = []
    for row in form.every_row:
        if row.switch is not None and row.key in counted:
            said.append(SaidValue(row.key, row.name, SWITCHED[bool(counted[row.key])], False))
        for box in row.boxes:
            # A maker's detector has a housing that the user did not choose
            is_makers = box.kind == HOUSING and values[row.boxes[0].key] != box.key
            if box.key in counted and not is_makers:
                is_in_line = _is_in_line(form, box, values)
                said.append(SaidValue(box.key, row.name, _in_words(box, counted), is_in_line))
    return tuple(said)


def _in_words(box: Box, values: Values) -> str:
    """A box's value as the form shows it."""
    value = values[box.key]
    if box.kind == NUMBER:
        number = f"{value:.{box.decimals}f}"
        shown = box.empty if box.empty and not value else f"{box.sign}{number}{box.unit}"
        return f"{box.text} {shown}".strip()
    if box.kind == TICK:
        return box.text if value else f"not {box.text}"
    if box.kind == HOUSING:
        return "its housing"
    if box.kind == TEXT:
        return f"{value} {box.unit}".strip()
    return dict(box.choices).get(value, str(value))


def _is_in_line(form: SearchForm, box: Box, values: Values) -> bool:
    """True if the line of what is asked would read otherwise with another value in the box."""
    value = values[box.key]
    others: list[Any] = [each for each, _name in box.choices if each != value]
    if box.kind == NUMBER:
        others = [value + 1.0]
    elif box.kind == TICK:
        others = [not value]
    try:
        return any(form.asked({**values, box.key: each}) != form.asked(values) for each in others)
    except (ValueError, ArithmeticError, LookupError):  # another value that makes no sense there
        return False


def value_pieces(saved: SavedSearch, older: SavedSearch | None) -> list[tuple[str, bool]]:
    """What was asked for, in pieces to be put one behind the other; True for one that is not so in
    the ``older`` search. A value that differs and is not in the line of what was asked comes
    after it, with its name."""
    pieces = saved.asked.split(", ")
    if older is None:
        return [(piece, False) for piece in pieces]
    before = set(older.asked.split(", "))
    shown = [(piece, piece not in before) for piece in pieces]
    then = {each.key: each.words for each in older.said}
    rows: dict[str, list[str]] = {}
    for each in saved.said:
        differs = then.get(each.key) != each.words or (
            older.values.get(each.key) != saved.values.get(each.key) and each.key in saved.values
        )
        if differs and not each.is_in_line:
            rows.setdefault(each.row, []).append(each.words)
    return shown + [(f"{name}: {', '.join(words)}", True) for name, words in rows.items()]


def older_of_its_kind(searches: Sequence[SavedSearch], place: int) -> SavedSearch | None:
    """The next older search of the same kind, in a list with the newest first."""
    kind = searches[place].search
    return next((each for each in searches[place + 1 :] if each.search == kind), None)


def best_of(report: SearchReport) -> tuple[str, str]:
    """What a report's designs are compared by, in short, and that figure of its first design; two empty
    texts if it has none."""
    if not report.designs:
        return "", ""
    measure, design = report.measure, report.designs[0]
    if design.value is None:  # the search was ended before it was judged
        return _short(measure.name), design_figures(measure, design, brief=True)
    in_practice = " in practice" if measure.in_practice else ""
    return _short(measure.name), measure.text(design.value) + in_practice


def _short(name: str) -> str:
    """The measure's name up to its first comma: "Light on the detector, in a mount"."""
    return name.partition(",")[0]


def found_words(saved: SavedSearch) -> str:
    """What it found, in a sentence."""
    if not saved.designs:
        return "It found no design that does all of this."
    if saved.designs == 1:
        return f"It found 1 design: {saved.measure} {saved.best}."
    return f"It found {saved.designs} designs. The best: {saved.measure} {saved.best}."


def _day(then: datetime, today: date) -> str:
    day = f"{then.day} {MONTHS[then.month - 1]}"
    return day if then.year == today.year else f"{day} {then.year}"


def when_in_list(saved_at: float, now: datetime | None = None) -> str:
    """When it was, for the list: "today 21:40", "yesterday 14:02", "26 Dec"."""
    then, today = datetime.fromtimestamp(saved_at), (now or datetime.now()).date()
    if then.date() == today:
        return f"today {then:%H:%M}"
    if then.date() == today - timedelta(days=1):
        return f"yesterday {then:%H:%M}"
    return _day(then, today)


def when_in_sentence(saved_at: float, now: datetime | None = None) -> str:
    """When it was, for a sentence: "28 Dec at 21:40"."""
    then = datetime.fromtimestamp(saved_at)
    return f"{_day(then, (now or datetime.now()).date())} at {then:%H:%M}"
