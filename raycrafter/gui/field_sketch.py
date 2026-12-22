"""An interactive end view of the selected illumination field: where it crosses the plane
across the axis, in x and y, at one scale for both."""

from __future__ import annotations

import math
from collections.abc import Callable

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.plot_geometry import DEFAULT_AXIS_Y_RANGE

# Room below the square for the tick labels, in pixels.
LABEL_ROOM_PX = 14
# The square's half-width is this much more than the side view's half-height, so that it
# shows the same part of space as the side view, with a margin.
SIDE_VIEW_MARGIN = 1.25
# How near the pointer must be to the handle to pick it up, in pixels.
PICK_DISTANCE_PX = 9


def end_view_extent_mm(side_view_half_height_mm: float) -> float:
    """The end view's half-width: a quarter more than the side view's half-height (which the
    lenses set, never the rays), rounded up to a whole mm, or a tenth below 10 mm."""
    extent_mm = SIDE_VIEW_MARGIN * side_view_half_height_mm
    if extent_mm >= 10:
        return float(math.ceil(extent_mm - 1e-9))
    return math.ceil(extent_mm * 10 - 1e-9) / 10


class FieldSketch(QWidget):
    """The end view of the selected field: a square plot of x and y, the same scale on both,
    with the beam (or object point) drawn where it is. Dragging it moves it in x and y.

    The square's half-width (``extent_mm``) follows the side view's height
    (``set_side_view_half_height``), not the beam: a beam beyond it, where there are no
    lenses, is cut off at the edge, and its handle waits on the edge to be dragged back.
    """

    changed = pyqtSignal(str, float)
    drag_finished = pyqtSignal()

    def __init__(self, value: Callable[[str], float], enabled: Callable[[str], bool]) -> None:
        super().__init__()
        self._value = value
        self._enabled = enabled
        self.finite = False
        self.colour = QColor(palette.TOOL_GREEN)
        self.extent_mm = end_view_extent_mm(DEFAULT_AXIS_Y_RANGE[1])
        self.handle: QPointF | None = None  # where the beam's centre is drawn, if it can move
        self._dragging = False
        self._origin = QPointF()
        self._start_values: tuple[float, float] = (0.0, 0.0)
        self._mm_per_pixel = 1.0
        self.setMouseTracking(True)
        self.setMinimumSize(90, 84)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def is_dragging(self) -> bool:
        """Whether the beam is held."""
        return self._dragging

    def end_drag(self) -> None:
        """Let go of the beam, as a release of the mouse does."""
        if self._dragging:
            self._dragging = False
            self.drag_finished.emit()
            self.update()

    def show_field(self, finite: bool, colour: str) -> None:
        """Refresh the type and colour after a model change."""
        self.finite = finite
        self.colour = QColor(colour)
        self.update()

    def set_side_view_half_height(self, half_height_mm: float) -> None:
        """Scale the square to the side view's height, in mm either side of the axis. Not while
        the beam is held: the pointer and the beam would part."""
        if not self._dragging:
            self.extent_mm = end_view_extent_mm(half_height_mm)
            self.update()

    def _names(self) -> tuple[str, str]:
        """The x and y values drawn: an object point's height, or a beam's offset."""
        if self.finite:
            return "height_x_mm", "height_y_mm"
        return "offset_x_mm", "offset_mm"

    def square(self) -> QRectF:
        """The plot's square, as large as the widget allows, with the tick labels below it."""
        side = max(10.0, min(self.width() - 2, self.height() - LABEL_ROOM_PX - 1))
        return QRectF((self.width() - side) / 2, 1, side, side)

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        x_name, y_name = self._names()
        x_mm, y_mm = self._value(x_name), self._value(y_name)
        radius_mm = 0.0 if self.finite else self._value("diameter_mm") / 2
        square = self.square()
        centre = square.center()
        pixels_per_mm = square.width() / (2 * self.extent_mm)
        self._mm_per_pixel = 1 / pixels_per_mm

        self._draw_frame(painter, square)
        point = QPointF(centre.x() + x_mm * pixels_per_mm, centre.y() - y_mm * pixels_per_mm)
        painter.setClipRect(square)
        fill = QColor(self.colour)
        fill.setAlpha(32)
        painter.setBrush(fill)
        painter.setPen(QPen(self.colour, 1))
        drawn_radius = max(3.0, radius_mm * pixels_per_mm)
        painter.drawEllipse(point, drawn_radius, drawn_radius)
        painter.setClipping(False)

        movable = self._enabled(x_name) and self._enabled(y_name)
        # A beam beyond the square keeps its handle on the edge, where it can be picked up.
        on_edge = QPointF(
            min(max(point.x(), square.left()), square.right()),
            min(max(point.y(), square.top()), square.bottom()),
        )
        self.handle = on_edge if movable else None
        if self.handle is not None:
            painter.setPen(QPen(QColor(palette.TOOL_AXIS), 1.3))
            painter.setBrush(QColor(palette.PAPER))
            painter.drawEllipse(self.handle, 3.5, 3.5)

    def _draw_frame(self, painter: QPainter, square: QRectF) -> None:
        """The square, the axes through its centre, ticks at every half extent and the labels."""
        centre = square.center()
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRect(square)
        axis_pen = QPen(QColor(palette.BORDER), 1, Qt.PenStyle.DashLine)
        painter.setPen(axis_pen)
        painter.drawLine(QPointF(square.left(), centre.y()), QPointF(square.right(), centre.y()))
        painter.drawLine(QPointF(centre.x(), square.top()), QPointF(centre.x(), square.bottom()))

        painter.setPen(QPen(QColor(palette.BORDER), 1))
        tick_px = 4.0
        half = square.width() / 4
        for step in (-2, -1, 1, 2):
            x = centre.x() + step * half
            y = centre.y() + step * half
            painter.drawLine(QPointF(x, square.bottom()), QPointF(x, square.bottom() - tick_px))
            painter.drawLine(QPointF(square.left(), y), QPointF(square.left() + tick_px, y))

        font = painter.font()
        font.setPixelSize(10)
        painter.setFont(font)
        painter.setPen(QColor(palette.TEXT_MUTED))
        extent = f"{self.extent_mm:g}"
        below = QRectF(square.left(), square.bottom() + 1, square.width(), LABEL_ROOM_PX - 1)
        top = Qt.AlignmentFlag.AlignTop
        painter.drawText(below, Qt.AlignmentFlag.AlignLeft | top, f"−{extent}")
        painter.drawText(below, Qt.AlignmentFlag.AlignHCenter | top, "mm")
        painter.drawText(below, Qt.AlignmentFlag.AlignRight | top, extent)
        # The axes' names inside the square, at the ends of the axes.
        painter.drawText(QPointF(square.right() - 10, centre.y() - 4), "x")
        painter.drawText(QPointF(centre.x() + 4, square.top() + 11), "y")

    def _near_handle(self, point: QPointF) -> bool:
        if self.handle is None:
            return False
        offset = point - self.handle
        return math.hypot(offset.x(), offset.y()) <= PICK_DISTANCE_PX

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton or not self._near_handle(event.position()):
            return
        self._dragging = True
        self._origin = event.position()
        x_name, y_name = self._names()
        self._start_values = (self._value(x_name), self._value(y_name))
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if not self._dragging:
            near = self._near_handle(event.position())
            self.setCursor(Qt.CursorShape.OpenHandCursor if near else Qt.CursorShape.ArrowCursor)
            return
        delta = event.position() - self._origin
        x_name, y_name = self._names()
        # Screen y grows downwards; the plot's y grows upwards.
        self.changed.emit(x_name, self._start_values[0] + delta.x() * self._mm_per_pixel)
        self.changed.emit(y_name, self._start_values[1] - delta.y() * self._mm_per_pixel)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() == Qt.MouseButton.LeftButton:
            self.end_drag()
