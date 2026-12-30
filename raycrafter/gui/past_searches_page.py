"""The list of past searches in the search window (#593).

``PastSearchesPage`` has a row for each saved search, the newest first: what was built, its values,
the figure of its best design, and when it was run. What differs from the search of the same kind before
it is in bold, as many are run with one value changed. A click, or Enter, shows the result; "Change
values" goes to the form. The page only shows and asks: the window (``search_window``) does it.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from html import escape

from PyQt6.QtCore import QRectF, QSize, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QResizeEvent
from PyQt6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.past_search_words import (
    NO_DESIGN,
    older_of_its_kind,
    value_pieces,
    when_in_list,
)
from raycrafter.core.saved_searches import SavedSearch
from raycrafter.gui import trash
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX
from raycrafter.gui.result_files import OPEN_RESULTS, OPEN_TIP
from raycrafter.gui.search_detail import words_label
from raycrafter.gui.tool_icons import delete_icon

CHANGE_VALUES, CLEAR_ALL = "Change values", "Clear all"
NONE_LEFT = "No searches are saved."
CROSS_PX, MARKER_PX, LEAST_VALUES_PX = 22, 4, 130


def pieces_html(pieces: Sequence[tuple[str, bool]]) -> str:
    """The values of a search, those that differ in bold."""
    return ", ".join(f"<b>{escape(text)}</b>" if bold else escape(text) for text, bold in pieces)


class PastRow(QFrame):
    """One past search.

    Parameters
    ----------
    saved : SavedSearch
    older : SavedSearch or None
        The one before it of the same kind.
    marks : sequence of str
        Why it does not stand in for a new search.
    why_not_change : str
        Why its values cannot be changed; empty if they can.

    Signals
    -------
    opened(), change_wanted(), remove_wanted()
    step_wanted(int)
        Go to the row above (-1) or below (1).
    """

    opened = pyqtSignal()
    change_wanted = pyqtSignal()
    remove_wanted = pyqtSignal()
    step_wanted = pyqtSignal(int)

    def __init__(
        self,
        saved: SavedSearch,
        older: SavedSearch | None,
        marks: Sequence[str],
        why_not_change: str,
    ) -> None:
        super().__init__()
        self.saved = saved
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setCursor(Qt.CursorShape.PointingHandCursor)
        self.setAttribute(Qt.WidgetAttribute.WA_Hover)
        self.kind = words_label()
        marked = f' <span style="color: {palette.TEXT_MUTED};">{escape(" · ".join(marks))}</span>'
        self.kind.setText(f"<b>{escape(saved.name)}</b>" + (f"&nbsp; {marked}" if marks else ""))
        self.values = words_label("sliderLabel")
        self.values.setText(pieces_html(value_pieces(saved, older)))
        self.values.setMinimumWidth(LEAST_VALUES_PX)
        self.best = QLabel(f"<b>{escape(saved.best)}</b>" if saved.designs else NO_DESIGN)
        self.measure = QLabel(saved.measure)
        self.measure.setObjectName("hintLabel")
        self.when = QLabel(when_in_list(saved.saved_at))
        self.when.setObjectName("sliderLabel")
        self.change_button = QPushButton(CHANGE_VALUES)
        self.change_button.setObjectName("slimButton")
        self.change_button.setFixedHeight(BOX_HEIGHT_PX + 4)
        self.change_button.setAutoDefault(False)
        self.change_button.setEnabled(not why_not_change)
        self.change_button.setToolTip(why_not_change)
        self.cross = QPushButton()
        self.cross.setIcon(delete_icon(12))
        self.cross.setFlat(True)
        self.cross.setAutoDefault(False)
        self.cross.setFixedSize(QSize(CROSS_PX, CROSS_PX))
        self.cross.setToolTip(
            f"Move this search to the {trash.TRASH_NAME}"
            if trash.THERE_IS_ONE
            else "Delete this search"
        )
        self.cross.setAccessibleName(f"Remove {saved.name}, {saved.asked}")
        self.setAccessibleName(
            ", ".join(
                filter(None, (saved.name, saved.asked, saved.measure, saved.best, self.when.text()))
            )
        )

        words = QVBoxLayout()
        words.setSpacing(1)
        words.addWidget(self.kind)
        words.addWidget(self.values)
        self.figure = QWidget()
        under = QVBoxLayout(self.figure)
        under.setContentsMargins(0, 0, 0, 0)
        under.setSpacing(1)
        under.addWidget(self.best)
        under.addWidget(self.measure)
        self.measure.setVisible(bool(saved.measure))
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 8, 8, 8)
        row.setSpacing(14)
        row.addLayout(words, 1)
        row.addWidget(self.figure, 0, Qt.AlignmentFlag.AlignVCenter)
        row.addWidget(self.when)
        row.addWidget(self.change_button)
        row.addWidget(self.cross)
        self.change_button.clicked.connect(self.change_wanted)
        self.cross.clicked.connect(self.remove_wanted)

    def mousePressEvent(self, event: QMouseEvent | None) -> None:
        """Wait for the release, as a button does."""
        if event is not None:
            event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent | None) -> None:
        """A click anywhere but on its buttons shows the result."""
        if (
            event is not None
            and event.button() == Qt.MouseButton.LeftButton
            and self.rect().contains(event.position().toPoint())
        ):
            self.opened.emit()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Enter or Space shows the result, Delete removes it, the arrows go to the next row."""
        key = None if event is None else event.key()
        if key in (Qt.Key.Key_Return, Qt.Key.Key_Enter, Qt.Key.Key_Space):
            self.opened.emit()
        elif key in (Qt.Key.Key_Delete, Qt.Key.Key_Backspace):
            self.remove_wanted.emit()
        elif key in (Qt.Key.Key_Up, Qt.Key.Key_Down):  # or the scroll area would take them
            self.step_wanted.emit(1 if key == Qt.Key.Key_Down else -1)
        else:
            super().keyPressEvent(event)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """The row the keyboard is at, and the one under the pointer, as in the list of designs."""
        painter = QPainter(self)
        whole = QRectF(self.rect())
        if self.hasFocus():
            painter.fillRect(whole, QColor(palette.TOOL_CHOSEN))
            marker = QRectF(0, 0, MARKER_PX, whole.height())
            painter.fillRect(marker, QColor(palette.TOOL_MARKER))
        elif self.underMouse():
            painter.fillRect(whole, QColor(palette.ACCENT_TINT))
        rule = QRectF(0, whole.height() - 1, whole.width(), 1)
        painter.fillRect(rule, QColor(palette.BORDER_SOFT))
        painter.end()


class _Listed(QWidget):
    """What scrolls: no higher than its rows are at its width. Qt would keep the room that they need
    at their narrowest."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802  (Qt's name)
        rows = self.layout()
        if rows is None:
            return super().minimumSizeHint()
        width = rows.minimumSize().width()
        return QSize(width, rows.heightForWidth(max(self.width(), width)))

    def resizeEvent(self, event: QResizeEvent | None) -> None:  # noqa: N802  (Qt's name)
        super().resizeEvent(event)
        self.updateGeometry()


class PastSearchesPage(QWidget):
    """See the module docstring.

    Signals
    -------
    opened(object)
        Show the result of this ``SavedSearch``.
    change_wanted(object)
        Go to the form with the values of this one.
    remove_wanted(object)
        Remove this one.
    clear_wanted()
        Remove them all; the window asks first.
    open_wanted()
        Open results from a file.
    """

    opened = pyqtSignal(object)
    change_wanted = pyqtSignal(object)
    remove_wanted = pyqtSignal(object)
    clear_wanted = pyqtSignal()
    open_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.rows: list[PastRow] = []
        self.none_left = words_label("sliderLabel")
        self.none_left.setText(NONE_LEFT)
        self.none_left.setContentsMargins(14, 12, 14, 12)
        listed = _Listed()
        self.column = QVBoxLayout(listed)
        self.column.setContentsMargins(1, 1, 1, 1)
        self.column.setSpacing(0)
        self.column.addWidget(self.none_left)
        self.column.addStretch(1)
        self.scroller = QScrollArea()
        self.scroller.setObjectName("searchScroller")
        self.scroller.setWidgetResizable(True)
        self.scroller.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.scroller.setWidget(listed)
        paper = QFrame()
        paper.setObjectName("searchPaper")
        inside = QVBoxLayout(paper)
        inside.setContentsMargins(1, 1, 1, 1)
        inside.addWidget(self.scroller)
        self.clear_button = QPushButton(CLEAR_ALL)
        self.clear_button.setAutoDefault(False)
        self.clear_button.clicked.connect(self.clear_wanted)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(paper, 1)
        self.open_button = QPushButton(OPEN_RESULTS)
        self.open_button.setAutoDefault(False)
        self.open_button.setToolTip(OPEN_TIP)
        self.open_button.clicked.connect(self.open_wanted)
        under = QHBoxLayout()
        under.addWidget(self.open_button)
        under.addStretch(1)
        under.addWidget(self.clear_button)
        layout.addLayout(under)

    def show_searches(
        self,
        searches: Sequence[SavedSearch],
        marks: Sequence[Sequence[str]],
        why_not_change: Sequence[str],
    ) -> None:
        """List these, the newest first; ``marks`` and ``why_not_change`` are those of each
        (``PastRow``). The keyboard stays at its place in the list."""
        place = self._place_of_keyboard() or 0
        for row in self.rows:
            self.column.removeWidget(row)
            row.hide()
            row.deleteLater()
        self.rows = []
        for number, saved in enumerate(searches):
            older = older_of_its_kind(searches, number)
            row = PastRow(saved, older, marks[number], why_not_change[number])
            row.opened.connect(partial(self.opened.emit, saved))
            row.change_wanted.connect(partial(self.change_wanted.emit, saved))
            row.remove_wanted.connect(partial(self.remove_wanted.emit, saved))
            row.step_wanted.connect(partial(self._step, number))
            self.column.insertWidget(number, row)
            self.rows.append(row)
        self._line_up()
        self.none_left.setVisible(not self.rows)
        self.clear_button.setEnabled(bool(self.rows))
        if self.isVisible():
            self.take_focus(place)

    def _line_up(self) -> None:
        """Make each column as wide as the widest text in it, in the font of this computer."""
        for column in ([row.figure for row in self.rows], [row.when for row in self.rows]):
            for widget in column:
                widget.ensurePolished()
                for label in widget.findChildren(QLabel):
                    label.ensurePolished()
            widest = max((widget.sizeHint().width() for widget in column), default=0)
            for widget in column:
                widget.setFixedWidth(widest)

    def _place_of_keyboard(self) -> int | None:
        """The row that has the keyboard, itself or one of its buttons."""
        window = self.window()
        focused = None if window is None else window.focusWidget()
        places = (
            n for n, row in enumerate(self.rows) if row is focused or row.isAncestorOf(focused)
        )
        return None if focused is None else next(places, None)

    def take_focus(self, place: int = 0) -> None:
        """Put the keyboard in a row, or in the last one if there are not so many."""
        if self.rows:
            row = self.rows[min(place, len(self.rows) - 1)]
            row.setFocus(Qt.FocusReason.OtherFocusReason)
            self.scroller.ensureWidgetVisible(row, 0, 0)

    def _step(self, row: int, way: int) -> None:
        if 0 <= row + way < len(self.rows):
            self.take_focus(row + way)
