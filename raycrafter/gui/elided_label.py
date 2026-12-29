"""One-line labels that never show part of a number.

A plain label that is aligned to the right loses the start of its text when it is too narrow, and
"Ø 2.5 mm" then reads "5 mm". ``ElidedLabel`` is for words: with too little room its text ends in
"…", and a number that would be cut is left out. ``WholeLabel`` is for a readout: it shows all of it
or nothing.
"""

from __future__ import annotations

import re

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFontMetrics, QResizeEvent
from PyQt6.QtWidgets import QLabel, QSizePolicy

# A number with its unit: "2 m…" for 2 mm would be another length
NUMBER = re.compile(r"[+\-−±]?\d[\d.,]*(?:\s?(?:[^\W\d]+|[%°×]))?(?<![.,])")
SPARE_PX = 2  # the last letter of a slanted or bold font may reach past its own width


def shortened(text: str, metrics: QFontMetrics, room_px: int) -> str:
    """``text``, or as much of its start as fits in ``room_px`` with "…" behind it, never ending
    inside a number or its unit ("450 to 6…" would read as another number)."""
    shown = metrics.elidedText(text, Qt.TextElideMode.ElideRight, room_px)
    if shown == text or not shown.endswith("…"):
        return shown
    kept = shown.removesuffix("…")
    for number in NUMBER.finditer(text):
        if number.start() < len(kept) < number.end():
            return kept[: number.start()].rstrip() + "…"
    return shown


class ElidedLabel(QLabel):
    """A one-line label that shortens its text with "…" when it has too little room, so a long
    name or note never widens the panel or runs past its edge. Shortened, its tooltip is its
    whole text."""

    def __init__(self) -> None:
        super().__init__()
        self.full_text = ""
        self.label_tooltip = ""  # the tooltip while the text is whole
        self.setMinimumWidth(1)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

    def set_full_text(self, text: str) -> None:
        """Show ``text``, shortened to fit."""
        self.full_text = text
        self._show_elided()

    def setToolTip(self, text: str) -> None:  # noqa: N802 (Qt's name)
        self.label_tooltip = text
        self._show_elided()

    def resizeEvent(self, event: QResizeEvent) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._show_elided()

    def full_width(self) -> int:
        """The width (px) at which nothing is cut."""
        self.ensurePolished()  # until then the font is not the style sheet's
        frame = self.width() - self.contentsRect().width()
        return self.fontMetrics().horizontalAdvance(self.full_text) + frame + SPARE_PX

    def _show_elided(self) -> None:
        self.ensurePolished()
        room = self.contentsRect().width()
        shown = self._text_within(room)
        if shown != self.text():
            self.setText(shown)
        super().setToolTip(self.label_tooltip if shown == self.full_text else self.full_text)

    def _text_within(self, room_px: int) -> str:
        return shortened(self.full_text, self.fontMetrics(), room_px)


class WholeLabel(ElidedLabel):
    """A readout that shows its whole text, or nothing where that does not fit; it is then only in
    the tooltip."""

    def _text_within(self, room_px: int) -> str:
        fits = self.fontMetrics().horizontalAdvance(self.full_text) <= room_px
        return self.full_text if fits else ""
