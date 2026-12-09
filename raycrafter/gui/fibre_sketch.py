"""A small drawing of the light guide's end, in the field editor under its sliders.

``FibreSketch`` draws the guide from the side: the fibre coming in from the left, its core a
band along the middle, and from the core's face the cone of its NA, its edges at the true
half-angle in the medium at the source plane, one edge pair in each wavelength's colour. The
labels give the core's diameter, the NA with the half-angle, and the wavelengths. The core's
width is not to scale (a 0.2 mm core beside a 10 mm cone would be a line), the angle is.

Text and lines take the widget's own palette (its WindowText), and the fibre is a translucent
wash, as in ``phantom_sketch``. Every label is elided to the room it has.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

MARGIN_PX = 6
MIN_HEIGHT_PX = 110
FIBRE_LENGTH_SHARE = 0.25  # of the width, the fibre to the left of its face
FIBRE_MAX_PX = 80
CLADDING_SHARE = 0.34  # of the drawing's height, the fibre's outside
CORE_SHARE = 0.45  # of the cladding's height: not to scale
WASH_ALPHA = 60  # of the fibre's fill (0 to 255)
CONE_ALPHA = 35  # of the cone's fill
EDGE_SPREAD_PX = 2  # between the edges of successive wavelengths, so each shows
FONT_SCALE = 0.85  # of the widget's font, for the labels


class FibreSketch(QWidget):
    """The drawing; ``show_guide`` gives it what to draw and repaints it."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setMinimumSize(120, MIN_HEIGHT_PX)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.diameter_mm = 0.0
        self.numerical_aperture = 0.0
        self.half_angle_deg = 0.0
        self.medium = ""
        self.wavelengths: list[tuple[float, str]] = []  # (nm, hex colour)

    def show_guide(
        self,
        diameter_mm: float,
        numerical_aperture: float,
        half_angle_deg: float,
        medium: str,
        wavelengths: list[tuple[float, str]],
    ) -> None:
        """Draw a guide with this core and NA, whose cone has this half-angle (degrees) in this
        medium (its name, for the label), at these wavelengths (nm, each with its colour)."""
        self.diameter_mm, self.numerical_aperture = diameter_mm, numerical_aperture
        self.half_angle_deg, self.medium = half_angle_deg, medium
        self.wavelengths = wavelengths
        self.setToolTip(self.description())
        self.update()

    def description(self) -> str:
        """The drawing in words: what it shows."""
        listed = ", ".join(f"{nm:g}" for nm, _colour in self.wavelengths)
        return (
            f"Light guide: core {self.diameter_mm:.3g} mm, NA {self.numerical_aperture:.3g} "
            f"(±{self.half_angle_deg:.1f}° in {self.medium}), {listed} nm"
        )

    # ------------------------------------------------------------------ painting

    def paintEvent(self, _event: QPaintEvent | None) -> None:  # noqa: N802 (Qt's name)
        if not self.wavelengths:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        font = QFont(self.font())
        font.setPointSizeF(max(self.font().pointSizeF() * FONT_SCALE, 8.0))
        painter.setFont(font)
        line_px = painter.fontMetrics().height()
        ink = self.palette().color(self.foregroundRole())

        area = QRectF(self.rect()).adjusted(MARGIN_PX, MARGIN_PX, -MARGIN_PX, -MARGIN_PX)
        # A line of text above (the NA) and below (the core, then the wavelengths).
        drawing = area.adjusted(0, line_px + 2, 0, -2 * line_px - 4)
        middle_y = drawing.center().y()
        face_x = drawing.left() + min(drawing.width() * FIBRE_LENGTH_SHARE, FIBRE_MAX_PX)
        cladding_half = drawing.height() * CLADDING_SHARE / 2
        core_half = cladding_half * CORE_SHARE

        self._draw_cone(painter, drawing, face_x, middle_y, core_half)
        self._draw_fibre(painter, drawing, face_x, middle_y, cladding_half, core_half, ink)

        painter.setPen(ink)
        na_text = f"NA {self.numerical_aperture:.3g}: ±{self.half_angle_deg:.1f}° in {self.medium}"
        self._text(painter, QRectF(face_x, area.top(), area.right() - face_x, line_px), na_text)
        core_box = QRectF(area.left(), drawing.bottom() + 2, area.width(), line_px)
        self._text(painter, core_box, f"core ⌀ {self.diameter_mm:.3g} mm (width not to scale)")
        self._draw_wavelengths(painter, QRectF(core_box.translated(0, line_px + 2)), ink)
        painter.end()

    def _draw_cone(
        self, painter: QPainter, drawing: QRectF, face_x: float, middle_y: float, core_half: float
    ) -> None:
        """The cone from the core's face, at the true half-angle, as long as fits the drawing;
        its edges once per wavelength, each a little further out, in that wavelength's colour."""
        slope = math.tan(math.radians(min(max(self.half_angle_deg, 0.1), 89.0)))
        spread_px = EDGE_SPREAD_PX * (len(self.wavelengths) - 1)
        room = drawing.height() / 2 - core_half - spread_px
        length = min(drawing.right() - face_x, max(room, 1.0) / slope)
        painter.save()
        painter.setClipRect(drawing)
        top, bottom = middle_y - core_half, middle_y + core_half
        first_colour = QColor(self.wavelengths[0][1])
        wash = QColor(first_colour)
        wash.setAlpha(CONE_ALPHA)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(wash)
        painter.drawPolygon(
            QPolygonF(
                [
                    QPointF(face_x, top),
                    QPointF(face_x + length, top - length * slope),
                    QPointF(face_x + length, bottom + length * slope),
                    QPointF(face_x, bottom),
                ]
            )
        )
        for number, (_nm, colour) in enumerate(self.wavelengths):
            spread = number * EDGE_SPREAD_PX
            painter.setPen(QPen(QColor(colour), 1.4))
            end_x = face_x + length
            painter.drawLine(QPointF(face_x, top), QPointF(end_x, top - length * slope - spread))
            painter.drawLine(
                QPointF(face_x, bottom), QPointF(end_x, bottom + length * slope + spread)
            )
        painter.restore()

    @staticmethod
    def _draw_fibre(
        painter: QPainter,
        drawing: QRectF,
        face_x: float,
        middle_y: float,
        cladding_half: float,
        core_half: float,
        ink: QColor,
    ) -> None:
        """The fibre from the left edge to its face: cladding, and the core along its middle."""
        cladding = QRectF(
            drawing.left(), middle_y - cladding_half, face_x - drawing.left(), 2 * cladding_half
        )
        core = QRectF(cladding.left(), middle_y - core_half, cladding.width(), 2 * core_half)
        wash = QColor(ink)
        wash.setAlpha(WASH_ALPHA)
        painter.setPen(QPen(ink, 1.0))
        painter.setBrush(wash)
        painter.drawRect(cladding)
        wash.setAlpha(WASH_ALPHA * 2)
        painter.setBrush(wash)
        painter.drawRect(core)

    def _draw_wavelengths(self, painter: QPainter, box: QRectF, ink: QColor) -> None:
        """The wavelengths, each after a swatch of its colour."""
        x = box.left()
        swatch_px = box.height() * 0.6
        metrics = painter.fontMetrics()
        for nm, colour in self.wavelengths:
            text = f"{nm:g} nm"
            needed = swatch_px + 3 + metrics.horizontalAdvance(text) + 8
            if x + needed > box.right():
                painter.setPen(ink)
                self._text(painter, QRectF(x, box.top(), box.right() - x, box.height()), "…")
                return
            swatch = QRectF(x, box.center().y() - swatch_px / 2, swatch_px, swatch_px)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(colour))
            painter.drawRect(swatch)
            painter.setPen(ink)
            painter.drawText(
                QRectF(swatch.right() + 3, box.top(), needed, box.height()),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                text,
            )
            x += needed

    @staticmethod
    def _text(painter: QPainter, box: QRectF, text: str) -> None:
        """Text at the left of the box, elided to its width."""
        elided = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, int(box.width())
        )
        painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
