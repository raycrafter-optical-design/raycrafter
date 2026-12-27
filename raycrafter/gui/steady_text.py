"""Numbers that change without anything beside them moving, for lines that are painted.

In most fonts a 1 is narrower than an 8, and 100 is wider than 99. A line laid out by the width of
its text therefore jumps left and right while a number in it changes. ``SteadyWidths`` keeps the
room given to each number, and ``draw_steady`` gives every digit the same room.
"""

from __future__ import annotations

import re

from PyQt6.QtGui import QFontMetrics, QPainter

DIGITS = "0123456789"
DIGITS_OF_SLACK = 2.5  # a number keeps its room until it is narrower than that by this many digits
_PIECES = re.compile(r"\d|\D+")
_PERCENT = re.compile(r"^\d{1,3}(\.\d)?(?=\s?%)")


def digit_width(metrics: QFontMetrics) -> int:
    """The room of one digit: that of the widest."""
    return max(metrics.horizontalAdvance(digit) for digit in DIGITS)


def steady_width(text: str, metrics: QFontMetrics) -> int:
    """The width of a text whose digits all take the same room."""
    digits = sum(character in DIGITS for character in text)
    others = sum(metrics.horizontalAdvance(piece) for piece in re.findall(r"[^0-9]+", text))
    return digits * digit_width(metrics) + others


def draw_steady(
    painter: QPainter, x: int, baseline: int, text: str, metrics: QFontMetrics
) -> None:
    """Draw a text whose digits all take the same room, each in the middle of its own."""
    room = digit_width(metrics)
    for piece in _PIECES.findall(text):
        width = metrics.horizontalAdvance(piece)
        if piece in DIGITS:
            painter.drawText(x + (room - width) // 2, baseline, piece)
            x += room
        else:
            painter.drawText(x, baseline, piece)
            x += width


def _room_for_most(number: re.Match[str]) -> str:
    return number.group() if number.group() == "100.0" else "88.8"


class SteadyWidths:
    """The room that each number of a line has been given.

    A number that grows gets more room at once. One that shrinks keeps its room, unless it is much
    narrower (``DIGITS_OF_SLACK``), so that one long value does not take the room for good. A
    value that starts with a percentage has room for 88.8 % from the start (41 % may become
    0.4 %); only 100.0 % needs more.
    """

    def __init__(self) -> None:
        self._font = ""
        self._widths: dict[str, int] = {}

    def width(
        self, name: str, text: str, metrics: QFontMetrics, font: str, is_value: bool = True
    ) -> int:
        """The room for ``text``, the present value of the number called ``name``. A sentence with
        a number in it (``is_value`` False), such as a warning, gets no such room."""
        if font != self._font:  # e.g. another text size: the widths kept are of the old one
            self._font = font
            self._widths.clear()
        widest = _PERCENT.sub(_room_for_most, text) if is_value else text
        needed = steady_width(widest, metrics)
        kept = self._widths.setdefault(name, needed)
        slack = DIGITS_OF_SLACK * digit_width(metrics)
        if needed > kept or kept - needed > slack:
            self._widths[name] = needed
        return self._widths[name]
