"""Light-guide section below the field editor's ray controls.

The cone uses the half-angle in the source medium. The core is enlarged for
legibility. The caption stays with the drawing as the panel changes size.
"""

from __future__ import annotations

import math

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.gui.style import serif_family

MARGIN_PX = 6
MIN_HEIGHT_PX = 84
FULL_CAPTION_HEIGHT_PX = 108  # below this, only the NA line: the core's size is in its box
FIBRE_LENGTH_SHARE = 0.25  # of the width, the fibre to the left of its face
FIBRE_MAX_PX = 80
CLADDING_SHARE = 0.34  # of the drawing's height, the fibre's outside
CORE_SHARE = 0.45  # of the cladding's height: not to scale
CONE_ALPHA = 35  # of the cone's fill
EDGE_SPREAD_PX = 2  # between the edges of successive wavelengths, so each shows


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
        font = QFont(serif_family())
        font.setPixelSize(14)
        painter.setFont(font)
        line_px = painter.fontMetrics().height() + 2
        area = QRectF(self.rect()).adjusted(MARGIN_PX, MARGIN_PX, -MARGIN_PX, -MARGIN_PX)
        lines = 3 if self.height() >= FULL_CAPTION_HEIGHT_PX else 1
        drawing = area.adjusted(0, 0, 0, -lines * line_px - 6)
        middle_y = drawing.center().y()
        face_x = drawing.left() + min(drawing.width() * FIBRE_LENGTH_SHARE, FIBRE_MAX_PX)
        cladding_half = min(22, drawing.height() * CLADDING_SHARE / 2)
        core_half = cladding_half * CORE_SHARE
        ink = QColor(palette.TOOL_INK)
        self._draw_cone(painter, drawing, face_x, middle_y, core_half)
        self._draw_fibre(painter, drawing, face_x, middle_y, cladding_half, core_half, ink)

        painter.setPen(ink)
        box = QRectF(area.left(), drawing.bottom() + 6, area.width(), line_px)
        font.setBold(True)
        painter.setFont(font)
        self._text(
            painter,
            box,
            f"NA {self.numerical_aperture:.3g}   ·   ±{self.half_angle_deg:.1f}° in {self.medium}",
        )
        if lines == 1:
            painter.end()
            return
        font.setBold(False)
        painter.setFont(font)
        self._text(painter, box.translated(0, line_px), f"Core diameter  {self.diameter_mm:.3g} mm")
        font.setItalic(True)
        font.setPixelSize(12)
        painter.setFont(font)
        painter.setPen(QColor(palette.TOOL_AXIS))
        self._text(painter, box.translated(0, 2 * line_px), "Core width not to scale")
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
        painter.setPen(QPen(ink, 1.2))
        painter.setBrush(QColor(palette.TOOL_BRASS))
        painter.drawRect(cladding)
        painter.save()
        painter.setClipRect(cladding)
        painter.setPen(QPen(QColor(palette.TOOL_HATCH), 0.7))
        for x in range(int(cladding.left()), int(face_x + cladding.height()), 5):
            painter.drawLine(
                QPointF(x, cladding.top()), QPointF(x - cladding.height(), cladding.bottom())
            )
        painter.restore()
        painter.setBrush(QColor(palette.TOOL_GLASS))
        painter.drawRect(core)

    @staticmethod
    def _text(painter: QPainter, box: QRectF, text: str) -> None:
        """Text centred in the box, elided to its width."""
        elided = painter.fontMetrics().elidedText(
            text, Qt.TextElideMode.ElideRight, int(box.width())
        )
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, elided)
