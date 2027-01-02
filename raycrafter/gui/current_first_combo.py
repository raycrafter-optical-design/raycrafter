"""RayCrafter's drop-down: its entries stay in one order, the one they were added in.

Every drop-down in RayCrafter is a ``CurrentFirstComboBox`` (a test checks that no plain
``QComboBox`` is made). The name dates from when the list opened with the current choice on
top (#454).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QPaintEvent
from PyQt6.QtWidgets import (
    QComboBox,
    QListView,
    QStyle,
    QStyleOptionComboBox,
    QStylePainter,
    QWidget,
)

from raycrafter.gui.elided_label import shortened

TEXT_MARGIN_PX = 2  # that Qt leaves on the text's sides


class CurrentFirstComboBox(QComboBox):
    """A drop-down with a styled list, the same width as the box, in a fixed order.

    Parameters
    ----------
    parent : QWidget, optional
        The parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # A plain list view: the native macOS popup ignores the style sheet (the highlighted
        # entry's text was unreadable) and moves the list so that the current entry sits over
        # the box, so the entries jumped about as one was picked.
        self.setView(QListView())
        # True for a box too narrow for its longest entries: its list is then wider than it.
        self.list_shows_whole_entries = False
        self.text_alignment = Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter

    def set_text_alignment(self, alignment: Qt.AlignmentFlag) -> None:
        """Where the box draws the current choice's text (left by default)."""
        self.text_alignment = alignment
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the box as QComboBox does, but with the text where ``text_alignment`` says.

        (QComboBox has no alignment setting of its own.) With nothing chosen it shows the
        placeholder text, as the tolerance dialog's mount does.
        """
        painter = QStylePainter(self)
        painter.setPen(self.palette().color(self.palette().ColorRole.Text))
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        option.textAlignment = self.text_alignment
        if self.currentIndex() < 0:
            option.currentText = self.placeholderText()
        option.currentText = self.shown_text(option)
        painter.drawComplexControl(QStyle.ComplexControl.CC_ComboBox, option)
        painter.drawControl(QStyle.ControlElement.CE_ComboBoxLabel, option)

    def shown_text(self, option: QStyleOptionComboBox) -> str:
        """What the box shows of the text of ``option``: too long a text keeps its start and ends
        in "…", as right-aligned it would otherwise lose its start ("olarising")."""
        return shortened(option.currentText, self.fontMetrics(), self._text_room_px(option))

    def _text_room_px(self, option: QStyleOptionComboBox) -> int:
        """How wide a text the box has room for."""
        room = self.style().subControlRect(
            QStyle.ComplexControl.CC_ComboBox,
            option,
            QStyle.SubControl.SC_ComboBoxEditField,
            self,
        )
        return room.width() - (TEXT_MARGIN_PX if self.list_shows_whole_entries else 0)

    def width_for_entries(self) -> int:
        """How wide the box must be to show any of its entries whole."""
        self.ensurePolished()  # the style sheet's font and padding
        option = QStyleOptionComboBox()
        self.initStyleOption(option)
        metrics = self.fontMetrics()
        longest_px = max(
            (metrics.horizontalAdvance(self.itemText(row)) for row in range(self.count())),
            default=0,
        )
        return longest_px + 1 + self.width() - self._text_room_px(option)

    def showPopup(self) -> None:
        """Open the list, as wide as the box (or its entries: ``list_shows_whole_entries``)."""
        view = self.view()
        assert view is not None  # set when the box was made
        width_px = self.width()
        if self.list_shows_whole_entries:
            width_px = max(width_px, view.sizeHintForColumn(0) + 2 * view.frameWidth())
        view.setMinimumWidth(width_px)
        super().showPopup()
