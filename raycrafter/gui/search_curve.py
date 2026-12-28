"""The Strehl ratio of a design across the image, as a small figure with its table (#593).

``CurveView`` shows a ``core.search_report.Curve``: a line for the design at its worst colour, and
at each angle that tolerancing looked at a pale bar for eight builds in ten with a dot at the middle
one, as on the scales of the list. A line marks where it begins to be sharp. The table gives the
same in numbers; its rows have the colours of the rays in the drawing beside it.

The report knows three angles. What lies between is asked for once a design is shown
(``CurveAsker``) and is worked out in the search's process, a second or two; it is kept from then.
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PyQt6.QtCore import QObject, QPointF, QRectF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QBoxLayout, QGridLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.search_curve import ROWS_APART
from raycrafter.core.search_report import Curve, CurvePoint, ReportedDesign, RunningCurve
from raycrafter.gui.design_drawing import RAY_COLOURS
from raycrafter.gui.style import colour_with_alpha

LEFT_PX, RIGHT_PX, TOP_PX, FOOT_PX = 30, 12, 8, 34
BAR_PX = 9  # the width of the bar for eight builds in ten
DOT_PX = 3.2
BAR_ALPHA = 70
WORDS_PX = 14  # the height of the words at the line
SWATCH = "\u25cf"
ANGLE_UNIT = "\u00b0"
NOT_KNOWN = "\u2013"
ASK_MS = 100
WORKING = "Working out the angles between\u2026"
FAILED = "The angles between could not be worked out."
MOST_ROWS = 6


def curve_rows(curve: Curve) -> list[tuple[CurvePoint, str]]:
    """The points in the table, each with the colour of its rays in the drawing; "" for none."""
    apart = ROWS_APART if len(curve.points) > MOST_ROWS else 1
    rows = list(curve.points[::apart])
    drawn = {0: 0, len(rows) // 2: 1, len(rows) - 1: 2} if curve.unit == "\u00b0" else {}
    return [
        (point, RAY_COLOURS[drawn[number]] if number in drawn else "")
        for number, point in enumerate(rows)
    ]


class CurveFigure(QWidget):
    """The figure alone."""

    def __init__(self) -> None:
        super().__init__()
        self.curve: Curve | None = None
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Preferred)
        self.setMinimumSize(170, 104)

    def sizeHint(self) -> QSize:
        """Wider than high."""
        return QSize(260, 118)

    def show_curve(self, curve: Curve) -> None:
        """Paint this one."""
        self.curve = curve
        self.setAccessibleName(f"Strehl ratio against the {curve.across.lower()}")
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Paint the axes, the bars and the line."""
        curve = self.curve
        if curve is None or len(curve.points) < 2:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        small = self.font()
        small.setPixelSize(11)
        painter.setFont(small)
        box = QRectF(self.rect()).adjusted(LEFT_PX, TOP_PX, -RIGHT_PX, -FOOT_PX)
        first, last = curve.points[0].at, curve.points[-1].at

        def place(at: float, value: float) -> QPointF:
            across = (at - first) / (last - first)
            return QPointF(box.left() + across * box.width(), box.bottom() - value * box.height())

        self._axes(painter, curve, box, place)
        practice = QColor(palette.ACCENT)
        painter.setPen(Qt.PenStyle.NoPen)
        for point in curve.points:
            if point.low is None or point.high is None or point.practice is None:
                continue
            top, foot = place(point.at, point.high), place(point.at, point.low)
            painter.setBrush(colour_with_alpha(palette.ACCENT, BAR_ALPHA))
            bar = QRectF(top.x() - BAR_PX / 2, top.y() - 1, BAR_PX, foot.y() - top.y() + 2)
            painter.drawRoundedRect(bar, 3, 3)
            painter.setBrush(practice)
            painter.drawEllipse(place(point.at, point.practice), DOT_PX, DOT_PX)
        line = [place(each.at, each.design) for each in curve.points if each.design is not None]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        dashed = Qt.PenStyle.DotLine if curve.can_be_finer else Qt.PenStyle.SolidLine
        painter.setPen(QPen(practice, 1.6, dashed))
        painter.drawPolyline(QPolygonF(line))
        painter.setPen(QPen(practice, 1.4))
        painter.setBrush(QColor(palette.PAPER))
        for point, _colour in curve_rows(curve):
            if point.design is not None:
                painter.drawEllipse(place(point.at, point.design), DOT_PX, DOT_PX)
        painter.end()

    def _axes(
        self,
        painter: QPainter,
        curve: Curve,
        box: QRectF,
        place: Callable[[float, float], QPointF],
    ) -> None:
        """The frame, its numbers, and the line where it begins to be sharp."""
        first, last = curve.points[0].at, curve.points[-1].at
        painter.setPen(QPen(QColor(palette.BORDER), 1.0))
        painter.drawLine(box.bottomLeft(), box.bottomRight())
        painter.drawLine(box.bottomLeft(), box.topLeft())
        good_y = place(first, curve.good).y()
        painter.setPen(QPen(QColor(palette.IMAGE), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(QPointF(box.left(), good_y), QPointF(box.right(), good_y))
        flags = Qt.AlignmentFlag
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        for value in (0.0, 0.5, 1.0):
            y = place(first, value).y()
            words = QRectF(0, y - 8, LEFT_PX - 5, 16)
            painter.drawText(words, flags.AlignRight | flags.AlignVCenter, f"{value:g}")
        middle = 0.5 * (first + last)
        for at, side in (
            (first, flags.AlignLeft),
            (middle, flags.AlignHCenter),
            (last, flags.AlignRight),
        ):
            x = place(at, 0.0).x()
            left = {flags.AlignLeft: x - 4, flags.AlignHCenter: x - 40}.get(side, x - 76)
            words = QRectF(left, box.bottom() + 3, 80, 14)
            painter.drawText(words, side, _at(at, curve))
        foot = QRectF(box.left(), box.bottom() + 17, box.width(), 15)
        painter.drawText(foot, flags.AlignHCenter, curve.across)
        painter.setPen(QColor(palette.IMAGE))
        words = f"{curve.good:g}: {curve.good_words}"
        width = painter.fontMetrics().horizontalAdvance(words) + 2.0
        painter.drawText(_clear_place(curve, box, good_y, width, place), flags.AlignLeft, words)


def _clear_place(
    curve: Curve,
    box: QRectF,
    good_y: float,
    width: float,
    place: Callable[[float, float], QPointF],
) -> QRectF:
    """Where the words at the line of ``curve.good`` are farthest from the curve: over or under
    the line, at its left or its right end."""
    line = [place(each.at, each.design) for each in curve.points if each.design is not None]
    for one, other in list(zip(line, line[1:], strict=False)):  # so that none is stepped over
        line += [one + (other - one) * share for share in (0.25, 0.5, 0.75)]

    def clear_px(words: QRectF) -> float:
        beside = [at for at in line if words.left() - 5 <= at.x() <= words.right() + 5]
        away = (max(words.top() - at.y(), at.y() - words.bottom()) for at in beside)
        return min(away, default=math.inf)

    lefts = (box.left() + 7, box.right() - width - 7)
    places = [
        QRectF(left, top, width, WORDS_PX)
        for top in (good_y + 2, good_y - WORDS_PX - 1)
        for left in lefts
    ]
    return max(places, key=clear_px)


def worst_words(curve: Curve) -> str:
    """Why the figures in practice here are not the one in the list; empty without any."""
    if all(point.practice is None for point in curve.points):
        return ""
    place = curve.across.lower()
    return (
        f"In the list: the worst {place} of each build. In the curve: each {place} by itself, so "
        "never lower."
    )


class CurveView(QWidget):
    """The figure and its table, side by side or one over the other.

    Parameters
    ----------
    upright : bool
        True to put the table under the figure.
    """

    def __init__(self, upright: bool) -> None:
        super().__init__()
        self.is_upright = upright
        self.figure = CurveFigure()
        self.table = QGridLayout()
        self.table.setHorizontalSpacing(12)
        self.table.setVerticalSpacing(2)
        self.state = QLabel()
        self.state.setObjectName("hintLabel")
        beside = QVBoxLayout()
        beside.addLayout(self.table)
        beside.addWidget(self.state)
        beside.addStretch(1)
        way = QBoxLayout.Direction.TopToBottom if upright else QBoxLayout.Direction.LeftToRight
        shown = QBoxLayout(way)
        shown.setSpacing(12)
        shown.addWidget(self.figure, 1)
        shown.addLayout(beside)
        self.worst = QLabel()
        self.worst.setObjectName("hintLabel")
        self.worst.setWordWrap(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(shown, 1)
        layout.addWidget(self.worst)

    def show_curve(self, curve: Curve | None, failed: bool = False) -> None:
        """Show this curve; None hides the whole."""
        self.setVisible(curve is not None)
        if curve is None:
            return
        self.figure.show_curve(curve)
        waits = curve.can_be_finer
        self.state.setText("" if not waits else FAILED if failed else WORKING)
        said = worst_words(curve)
        self.worst.setText(said)
        self.worst.setVisible(bool(said) and not self.is_upright)  # there the close look says it
        self._fill_table(curve)

    def _fill_table(self, curve: Curve) -> None:
        while self.table.count():
            item = self.table.takeAt(0)
            widget = None if item is None else item.widget()
            if widget is not None:
                widget.hide()
                widget.deleteLater()
        rows = curve_rows(curve)
        has_place = curve.has_places and curve.unit == ANGLE_UNIT
        has_practice = any(point.practice is not None for point, _colour in rows)
        heads = [curve.across, *(["In the image"] if has_place else []), "Design"]
        heads += ["In practice"] if has_practice else []
        for column, words in enumerate(heads):
            self._cell(0, column, words, is_head=True)
        for row, (point, colour) in enumerate(rows, start=1):
            swatch = f'<span style="color: {colour};">{SWATCH}</span> ' if colour else ""
            cells = [f"{swatch}{_at(point.at, curve)}"]
            if has_place:
                cells.append(NOT_KNOWN if point.place_mm is None else f"{point.place_mm:.1f} mm")
            cells.append(_figure(point.design))
            if has_practice:
                cells.append(_figure(point.practice))
            for column, words in enumerate(cells):
                self._cell(row, column, words)

    def _cell(self, row: int, column: int, words: str, is_head: bool = False) -> None:
        label = QLabel(words)
        label.setObjectName("hintLabel" if is_head else "sliderLabel")
        label.setMinimumHeight(label.sizeHint().height())
        self.table.addWidget(label, row, column, Qt.AlignmentFlag.AlignRight)


def _at(value: float, curve: Curve) -> str:
    """An angle with one decimal place, or a wavelength."""
    return f"{value:.1f}{curve.unit}" if curve.unit == ANGLE_UNIT else f"{value:g}{curve.unit}"


def _figure(value: float | None) -> str:
    return NOT_KNOWN if value is None or not math.isfinite(value) else f"{value:.2f}"


class CurveAsker(QObject):
    """Has the finer curve of the design that is shown worked out, one at a time.

    Signals
    -------
    ready(str)
        There is news of the design of that key: ``curve_of`` it, and whether it ``has_failed``.
    """

    ready = pyqtSignal(str)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        # By ``id`` of the design, which is kept with it so that no other gets the same
        self._known: dict[int, tuple[ReportedDesign, Curve]] = {}
        self._failed: dict[int, ReportedDesign] = {}
        self._start: Callable[[ReportedDesign], RunningCurve] | None = None
        self._wanted: ReportedDesign | None = None
        self._asked: ReportedDesign | None = None
        self._running: RunningCurve | None = None
        self._timer = QTimer(self)
        self._timer.setInterval(ASK_MS)
        self._timer.timeout.connect(self._look)

    def curve_of(self, design: ReportedDesign) -> Curve | None:
        """The finest curve there is of this design."""
        return self._known[id(design)][1] if id(design) in self._known else design.curve

    def has_failed(self, design: ReportedDesign) -> bool:
        """True if there will be no finer one."""
        return id(design) in self._failed

    def want(self, design: ReportedDesign, start: Callable[[ReportedDesign], RunningCurve]) -> None:
        """Ask for the finer curve of this design, if there is one that is not known; the latest
        design asked for comes next."""
        curve = self.curve_of(design)
        self._wanted = None
        if curve is None or not curve.can_be_finer or self.has_failed(design):
            return
        if self._asked is design:
            return
        self._wanted, self._start = design, start
        self._timer.start()

    def _look(self) -> None:
        """Take what is ready, and start on what is wanted."""
        if self._running is not None and self._asked is not None:
            design = self._asked
            try:
                curve = self._running.curve()
            except RuntimeError:
                self._failed[id(design)] = design
            else:
                if curve is None:
                    return
                self._known[id(design)] = (design, curve)
            self._running = self._asked = None
            self.ready.emit(design.key)
        elif self._wanted is not None and self._start is not None:
            design, self._wanted = self._wanted, None
            try:
                self._running, self._asked = self._start(design), design
            except ValueError:  # two searches run already
                self._failed[id(design)] = design
                self.ready.emit(design.key)
        else:
            self._timer.stop()
