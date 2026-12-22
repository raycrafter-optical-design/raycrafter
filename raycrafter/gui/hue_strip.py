"""A strip of hues for picking the colour a field is drawn in.

It runs right round the colour wheel (red through green and blue to magenta and back), so
it is not mistaken for a spectrum that would set the wavelength. Every colour on it is dark
enough to read on white (``palette.hue_colour``).
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QBrush, QColor, QLinearGradient, QMouseEvent, QPainter, QPaintEvent, QPen
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette

STRIP_HEIGHT_PX = 18
STRIP_MIN_WIDTH_PX = 90
CORNER_PX = 4
MARKER_WIDTH_PX = 6
GRADIENT_STOPS = 48  # enough for the gradient to follow ``palette.hue_colour`` closely
LARGEST_HUE = 0.999  # a hue of 1 would be the red of the left end again
GREY_SATURATION = 0.1  # a colour less saturated than this has no hue to mark


class HueStrip(QWidget):
    """Click or drag along the strip to pick a colour; a marker shows the current hue.

    Signals
    -------
    colour_picked(str)
        The user pressed or dragged on the strip: the ``#rrggbb`` colour under the pointer.
    drag_finished
        The mouse button was released.
    """

    colour_picked = pyqtSignal(str)
    drag_finished = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.marked_hue: float | None = None  # 0 to 1; None for a grey, which has none
        self._dragging = False
        self.setFixedHeight(STRIP_HEIGHT_PX)
        self.setMinimumWidth(STRIP_MIN_WIDTH_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self.setCursor(Qt.CursorShape.PointingHandCursor)

    def show_colour(self, colour: str) -> None:
        """Mark the hue of this ``#rrggbb`` colour (nothing for a grey)."""
        shown = QColor(colour)
        grey = shown.hsvSaturationF() < GREY_SATURATION
        self.marked_hue = None if grey else shown.hsvHueF()
        self.update()

    def is_dragging(self) -> bool:
        """True while the mouse button is held on the strip."""
        return self._dragging

    def end_drag(self) -> None:
        """Let go of the strip, as a release of the mouse does."""
        if self._dragging:
            self._dragging = False
            self.drag_finished.emit()

    def hue_at(self, x_px: float) -> float:
        """The hue (0 to 1) at a horizontal position on the strip, in its own pixels."""
        return min(max(x_px / max(self.width(), 1), 0.0), LARGEST_HUE)

    def mousePressEvent(self, event: QMouseEvent) -> None:  # noqa: N802 (Qt's name)
        """A left press picks the colour under the pointer and starts a drag."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = True
            self._pick(event.position().x())

    def mouseMoveEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """Dragging goes on picking."""
        if self._dragging:
            self._pick(event.position().x())

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:  # noqa: N802
        """The drag ends."""
        if event.button() == Qt.MouseButton.LeftButton:
            self.end_drag()

    def _pick(self, x_px: float) -> None:
        colour = palette.hue_colour(self.hue_at(x_px))
        self.show_colour(colour)
        self.colour_picked.emit(colour)

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802
        """The gradient of hues, and the marker: a small pale frame at the current hue."""
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        gradient = QLinearGradient(QPointF(0, 0), QPointF(self.width(), 0))
        for stop in range(GRADIENT_STOPS + 1):
            fraction = stop / GRADIENT_STOPS
            gradient.setColorAt(fraction, QColor(palette.hue_colour(fraction * LARGEST_HUE)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(gradient))
        painter.drawRoundedRect(QRectF(0, 2, self.width(), self.height() - 4), CORNER_PX, CORNER_PX)

        if self.marked_hue is None:
            return
        centre = self.marked_hue * self.width()
        left = min(max(centre - MARKER_WIDTH_PX / 2, 1.0), self.width() - MARKER_WIDTH_PX - 1.0)
        frame = QRectF(left, 1, MARKER_WIDTH_PX, self.height() - 2)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen_colour, pen_width in ((palette.TEXT, 3.5), (palette.PAPER, 1.8)):
            painter.setPen(QPen(QColor(pen_colour), pen_width))
            painter.drawRoundedRect(frame, 2, 2)
