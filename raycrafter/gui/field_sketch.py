"""Interactive, lens-free side and end views of the selected illumination field."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import hypot

from PyQt6.QtCore import QPointF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QMouseEvent, QPainter, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette


@dataclass(frozen=True)
class Handle:
    """A draggable point and the field attributes controlled by its movement."""

    point: QPointF
    attributes: tuple[str, ...]
    label: str
    units_per_pixel: tuple[float, ...]


class FieldSketch(QWidget):
    """A schematic of the selected field, with handles for its numerical controls.

    The two views have illustrative scales, independent of the bench zoom. The
    scale used at mouse press stays fixed until release.
    """

    changed = pyqtSignal(str, float)
    drag_finished = pyqtSignal()
    hint_changed = pyqtSignal(str)

    def __init__(self, value: Callable[[str], float], enabled: Callable[[str], bool]) -> None:
        super().__init__()
        self._value = value
        self._enabled = enabled
        self.finite = False
        self.end_view = False
        self.colour = QColor(palette.TOOL_GREEN)
        self.handles: list[Handle] = []
        self._drag: Handle | None = None
        self._origin = QPointF()
        self._values: tuple[float, ...] = ()
        self.setMouseTracking(True)
        self.setMinimumSize(90, 84)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def is_dragging(self) -> bool:
        """Whether an optical handle is held."""
        return self._drag is not None

    def set_view(self, end_view: bool) -> None:
        """Switch between the meridional and transverse drawings."""
        self.end_view = end_view
        self.update()

    def show_field(self, finite: bool, colour: str) -> None:
        """Refresh the type and colour after a model change."""
        self.finite = finite
        self.colour = QColor(colour)
        self.update()

    def paintEvent(self, event) -> None:  # noqa: N802
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.handles = []
        if self.end_view:
            self._draw_end(painter)
        else:
            self._draw_side(painter)
        for handle in self.handles:
            painter.setPen(QPen(QColor(palette.TOOL_AXIS), 1.3))
            painter.setBrush(QColor(palette.PAPER))
            painter.drawEllipse(handle.point, 3.5, 3.5)

    def _axis(self, painter: QPainter, first: QPointF, last: QPointF, *, dashed=True) -> None:
        pen = QPen(QColor(palette.BORDER), 1)
        if dashed:
            pen.setStyle(Qt.PenStyle.DashLine)
        painter.setPen(pen)
        painter.drawLine(first, last)

    def _handle(self, x, y, attributes, label, scales) -> None:
        if all(self._enabled(name) for name in attributes):
            self.handles.append(Handle(QPointF(x, y), attributes, label, scales))

    def _ray(self, painter: QPainter, first: QPointF, last: QPointF) -> None:
        painter.setPen(QPen(self.colour, 1.15))
        painter.drawLine(first, last)

    def _draw_side(self, painter: QPainter) -> None:
        left, right = 10.0, self.width() - 8.0
        far = right - 12
        centre = self.height() / 2
        extent = max(10.0, centre - 8)
        value = self._value
        position = "height_y_mm" if self.finite else "offset_mm"
        offset = value(position)
        if self.finite:
            aperture = value("numerical_aperture")
            width, angle, vergence = 0.0, 0.0, 0.0
            far_width = extent * aperture / max(0.25, aperture)
            aperture_scale = extent / max(0.25, aperture)
        else:
            width = value("diameter_mm") / 2
            angle = value("angle_deg")
            vergence = value("vergence_dioptres")
            far_width = width
        # Keep large imported values on the page, with a useful scale around ordinary fields.
        units = max(
            8.0, abs(offset) + width, abs(offset) + abs(angle) * 2 + width + abs(vergence) * 2
        )
        scale = extent / units
        y = centre - offset * scale
        near_width = width * scale
        far_y = y - angle * 2 * scale
        if not self.finite:
            far_width = near_width - vergence * 2 * scale
        self._axis(painter, QPointF(0, centre), QPointF(right, centre))
        self._axis(painter, QPointF(left, 5), QPointF(left, self.height() - 5), dashed=False)
        start_top, start_bottom = QPointF(left, y - near_width), QPointF(left, y + near_width)
        end_top, end_bottom = QPointF(far, far_y - far_width), QPointF(far, far_y + far_width)
        # The ray lines continue a little beyond the handles, with no implied optical surface.
        extension = (right - left) / max(1, far - left)

        def ray_end(start: QPointF, end: QPointF) -> QPointF:
            return QPointF(right, start.y() + (end.y() - start.y()) * extension)

        fill = QColor(self.colour)
        fill.setAlpha(20)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fill)
        painter.drawPolygon(
            QPolygonF(
                [
                    start_top,
                    ray_end(start_top, end_top),
                    ray_end(start_bottom, end_bottom),
                    start_bottom,
                ]
            )
        )
        for start, end in (
            (start_top, end_top),
            (QPointF(left, y), QPointF(far, far_y)),
            (start_bottom, end_bottom),
        ):
            self._ray(painter, start, ray_end(start, end))
        self._handle(
            left,
            y,
            (position,),
            "Object height · y" if self.finite else "Vertical offset",
            (-1 / scale,),
        )
        if self.finite:
            self._handle(
                far,
                end_top.y(),
                ("numerical_aperture",),
                "Numerical aperture",
                (-1 / aperture_scale,),
            )
        else:
            width_x = left if near_width >= 12 else left + 22
            width_y = start_top.y() + (end_top.y() - start_top.y()) * (width_x - left) / (
                far - left
            )
            self._handle(width_x, width_y, ("diameter_mm",), "Beam width", (-2 / scale,))
            self._handle(far, far_y, ("angle_deg",), "Beam angle", (-1 / (2 * scale),))
            vergence_x = far if abs(far_width) >= 12 else far - 22
            vergence_y = start_top.y() + (end_top.y() - start_top.y()) * (vergence_x - left) / (
                far - left
            )
            self._handle(
                vergence_x, vergence_y, ("vergence_dioptres",), "Vergence", (1 / (2 * scale),)
            )

    def _draw_end(self, painter: QPainter) -> None:
        centre = QPointF(self.width() / 2, self.height() / 2)
        x_name = "height_x_mm" if self.finite else "offset_x_mm"
        y_name = "height_y_mm" if self.finite else "offset_mm"
        x, y = self._value(x_name), self._value(y_name)
        radius = 0 if self.finite else self._value("diameter_mm") / 2
        scale = max(8.0, min(centre.x(), centre.y()) - 8) / max(
            20, abs(x) + radius, abs(y) + radius
        )
        point = QPointF(centre.x() + x * scale, centre.y() - y * scale)
        self._axis(painter, QPointF(0, centre.y()), QPointF(self.width(), centre.y()))
        self._axis(painter, QPointF(centre.x(), 0), QPointF(centre.x(), self.height()))
        painter.setPen(QColor(palette.TEXT_MUTED))
        painter.drawText(QPointF(self.width() - 10, centre.y() - 4), "x")
        painter.drawText(QPointF(centre.x() + 4, 10), "y")
        fill = QColor(self.colour)
        fill.setAlpha(32)
        painter.setBrush(fill)
        painter.setPen(QPen(self.colour, 1))
        painter.drawEllipse(point, max(3, radius * scale), max(3, radius * scale))
        self._handle(
            point.x(), point.y(), (x_name, y_name), "Position · x and y", (1 / scale, -1 / scale)
        )

    def _nearest(self, point: QPointF) -> Handle | None:
        distances = [
            (hypot(point.x() - h.point.x(), point.y() - h.point.y()), h) for h in self.handles
        ]
        distance, handle = min(distances, key=lambda item: item[0], default=(100, None))
        return handle if distance <= 9 else None

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if event.button() != Qt.MouseButton.LeftButton:
            return
        handle = self._nearest(event.position())
        if handle is not None:
            self._drag = handle
            self._origin = event.position()
            self._values = tuple(self._value(name) for name in handle.attributes)
            self.hint_changed.emit(handle.label)
            event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag is None:
            handle = self._nearest(event.position())
            self.setCursor(Qt.CursorShape.OpenHandCursor if handle else Qt.CursorShape.ArrowCursor)
            self.hint_changed.emit(handle.label if handle else "")
            return
        delta = event.position() - self._origin
        handle = self._drag
        distances = (delta.y(),) if len(handle.attributes) == 1 else (delta.x(), delta.y())
        for name, value, factor, distance in zip(
            handle.attributes, self._values, handle.units_per_pixel, distances, strict=True
        ):
            if self._enabled(name):
                self.changed.emit(name, value + factor * distance)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        if self._drag is not None and event.button() == Qt.MouseButton.LeftButton:
            self._drag = None
            self.drag_finished.emit()
            self.hint_changed.emit("")
