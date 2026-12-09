"""A small drawing of the light guide's end, in the field editor under its sliders.

``FibreSketch`` draws the guide from the side: the fibre coming in from the left, its core a
band along the middle, and from the core's face the cone of its NA, its edges at the true
half-angle in the medium at the source plane, one edge pair in each wavelength's colour. The
labels, to the right of the drawing so that it reads however little height it has, give the
NA with the half-angle and the core's diameter (the wavelengths are listed beside it, in the
list's place). The core's width is not to scale (a 0.2 mm core beside a 10 mm cone would be a
line), the angle is.

Text and lines take the widget's own palette (its WindowText), and the fibre is a translucent
wash, as in ``phantom_sketch``. Every label is elided to the room it has.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

MARGIN_PX = 6
MIN_HEIGHT_PX = 56  # three lines of labels
TEXT_SHARE = 0.45  # of the width, for the labels on the right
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
        text_left = area.right() - area.width() * TEXT_SHARE
        drawing = QRectF(area.left(), area.top(), text_left - 8 - area.left(), area.height())
        middle_y = drawing.center().y()
        face_x = drawing.left() + min(drawing.width() * FIBRE_LENGTH_SHARE, FIBRE_MAX_PX)
        cladding_half = drawing.height() * CLADDING_SHARE / 2
        core_half = cladding_half * CORE_SHARE

        self._draw_cone(painter, drawing, face_x, middle_y, core_half)
        self._draw_fibre(painter, drawing, face_x, middle_y, cladding_half, core_half, ink)

        painter.setPen(ink)
        lines = [
            f"NA {self.numerical_aperture:.3g}: ±{self.half_angle_deg:.1f}° in {self.medium}",
            f"core ⌀ {self.diameter_mm:.3g} mm",
            "(core width not to scale)",
        ]
        top = middle_y - len(lines) * line_px / 2
        for number, line in enumerate(lines):
            box = QRectF(text_left, top + number * line_px, area.right() - text_left, line_px)
            self._text(painter, box, line)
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

    @staticmethod
    def _text(painter: QPainter, box: QRectF, text: str) -> None:
        """Text at the left of the box, elided to its width."""
        elided = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, int(box.width())
        )
        painter.drawText(box, Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, elided)
