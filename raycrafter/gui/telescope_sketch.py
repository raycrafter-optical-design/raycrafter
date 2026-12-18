"""Illustrations for the three telescope UI prototypes. All coordinates are drawing units.

Nothing here constructs a prescription or traces rays. The paths are illustrations of
the selected configuration, including the deliberately internal focus of a flat SCT.
"""

from __future__ import annotations

from dataclasses import dataclass

from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QColor, QFont, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui.style import serif_family

REFRACTOR = "Refractor"
SCT = "Schmidt-Cassegrain (SCT)"
HUBBLE = "Hubble Space Telescope"
ACHROMAT = "Achromat"
DOUBLET = "ED doublet apochromat"
TRIPLET = "Triplet apochromat"
CONVEX = "Convex"
FLAT = "Flat, same primary"
REDESIGNED = "Flat, slower primary"
ASPHERE = "Schmidt asphere"
ORIGINAL = "Original (as flown)"
FOCAL_PLANE = "Focal plane"
EYEPIECE = "Eyepiece"
EYE = "Eyepiece and eye"

INK = QColor(palette.TOOL_INK)
BRASS = QColor(palette.TOOL_BRASS)
GLASS = QColor(palette.TOOL_GLASS)
LIGHT = QColor(palette.TOOL_LIGHT)
BLUE = QColor(palette.TOOL_WATER)
RAY = QColor(palette.TOOL_RAY)
PAPER = QColor(palette.PAPER)


@dataclass(frozen=True)
class SketchOptions:
    """Selections which affect the schematic drawing only."""

    kind: str
    view: str
    aperture_inches: float
    ratio: float
    objective: str = ACHROMAT
    primary_ratio: float = 2
    secondary: str = CONVEX
    corrector: str = ASPHERE
    back_focus: float = 100
    mirror: str = ORIGINAL


class TelescopeSketch(QWidget):
    """A section drawing in the same inks as the Newtonian preview."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(560, 218)
        self.options: SketchOptions | None = None

    def paintEvent(self, event: QPaintEvent | None) -> None:  # noqa: N802
        options = self.options
        if options is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor(palette.BORDER), 1))
        painter.setBrush(PAPER)
        painter.drawRoundedRect(QRectF(self.rect()).adjusted(0.5, 0.5, -0.5, -0.5), 7, 7)
        font = QFont(serif_family())
        font.setPixelSize(14)
        painter.setFont(font)
        painter.translate(0, 110)
        painter.setPen(QPen(QColor(palette.TEXT_MUTED), 0.9, Qt.PenStyle.DashLine))
        painter.drawLine(14, 0, 545, 0)
        if options.kind == REFRACTOR:
            self._refractor(painter, options)
        else:
            self._reflector(painter, options)
        painter.end()

    @staticmethod
    def _caption(painter: QPainter, x: float, y: float, text: str) -> None:
        painter.setPen(INK)
        painter.drawText(QRectF(x - 110, y - 10, 220, 20), Qt.AlignmentFlag.AlignCenter, text)

    @staticmethod
    def _metal(painter: QPainter, box: QRectF, fill: QColor = BRASS) -> None:
        """A cut face with fine diagonal engraving."""
        painter.save()
        painter.setPen(QPen(INK, 1.1))
        painter.setBrush(fill)
        painter.drawRect(box)
        painter.setClipRect(box.adjusted(0.7, 0.7, -0.7, -0.7))
        painter.setPen(QPen(QColor(palette.TOOL_HATCH), 0.65))
        for x in range(int(box.left() - box.height()), int(box.right()), 4):
            painter.drawLine(QPointF(x, box.bottom()), QPointF(x + box.height(), box.top()))
        painter.restore()

    @staticmethod
    def _lens(painter: QPainter, x: float, radius: float, width: float, colour: QColor) -> None:
        path = QPainterPath()
        path.moveTo(x, -radius)
        path.quadTo(x + width, 0, x, radius)
        path.quadTo(x - width, 0, x, -radius)
        painter.setPen(QPen(INK, 1))
        painter.setBrush(colour)
        painter.drawPath(path)

    @staticmethod
    def _ray(painter: QPainter, *points: tuple[float, float]) -> None:
        painter.setPen(QPen(RAY, 1.25))
        painter.drawPolyline(QPolygonF([QPointF(x, y) for x, y in points]))
        x, y = points[0]
        painter.setBrush(RAY)
        painter.drawPolygon(
            QPolygonF([QPointF(x + 14, y), QPointF(x + 8, y - 2), QPointF(x + 8, y + 2)])
        )

    def _tube(self, painter: QPainter, left: float, right: float, radius: float) -> None:
        for sign in (-1, 1):
            y = sign * (radius + 5)
            painter.setPen(QPen(INK, 1))
            painter.setBrush(LIGHT)
            painter.drawRect(QRectF(left, y - 2, right - left, 4))
            for x in (left - 3, right - 15):
                self._metal(painter, QRectF(x, y - 5, 18, 10))

    def _output(self, painter: QPainter, focus: float, view: str) -> None:
        painter.setPen(QPen(QColor(palette.ACCENT_DARK), 2))
        painter.drawLine(QPointF(focus, -14), QPointF(focus, 14))
        if view == FOCAL_PLANE:
            self._caption(painter, focus, 84, "Focal plane")
            return
        for y in (-17, 11):
            self._metal(painter, QRectF(focus + 3, y, 39, 6))
        for x in (focus + 12, focus + 28):
            self._lens(painter, x, 11, 8, GLASS)
        if view == EYE:
            painter.setPen(QPen(INK, 1.3))
            painter.setBrush(LIGHT)
            painter.drawEllipse(QPointF(focus + 75, 0), 18, 17)
            self._lens(painter, focus + 62, 11, 7, BLUE)
            painter.setPen(QPen(RAY, 2))
            painter.drawArc(QRectF(focus + 57, -17, 36, 34), -45 * 16, 90 * 16)
        self._caption(painter, min(480, focus + 36), 84, view)

    def _refractor(self, painter: QPainter, options: SketchOptions) -> None:
        radius = 32 + 2.8 * options.aperture_inches
        front = 76
        focus = 335 + 11 * options.ratio
        body_end = focus - 73.5
        self._tube(painter, front - 32, body_end, radius)
        drawtube = body_end + 14
        for sign in (-1, 1):
            y = sign * radius
            self._metal(painter, QRectF(front - 20, y - 5, 42, 10))
            painter.setPen(QPen(INK, 1))
            painter.drawLine(QPointF(body_end, y), QPointF(drawtube, sign * 16))
            self._metal(painter, QRectF(drawtube, sign * 16 - 3, focus - 12 - drawtube, 6))
        # The positive crown and negative flint share a curved interface.
        r = radius - 2
        x = front - 6 if options.objective == TRIPLET else front
        self._lens(painter, x - 5, r, 17, GLASS if options.objective == ACHROMAT else BLUE)
        flint = QPainterPath(QPointF(x - 5, -r))
        flint.quadTo(x + 12, 0, x - 5, r)
        flint.lineTo(x + 10, r)
        flint.quadTo(x + 4, 0, x + 10, -r)
        flint.closeSubpath()
        painter.setBrush(BLUE if options.objective == ACHROMAT else LIGHT)
        painter.drawPath(flint)
        if options.objective == TRIPLET:
            self._lens(painter, x + 15, r, 12, GLASS)
        for fraction in (-0.87, -0.43, 0.43, 0.87):
            y = radius * fraction
            self._ray(painter, (14, y), (front, y), (focus, 0))
        self._caption(
            painter,
            106,
            -88,
            "Triplet objective" if options.objective == TRIPLET else "Doublet objective",
        )
        self._caption(painter, 102, 84, f"Ø {options.aperture_inches * 25.4:g} mm")
        self._output(painter, focus, options.view)

    def _hubble_body(self, painter: QPainter) -> None:
        """Open aperture door, light shield, instrument bays and paired solar wings."""
        silver = QColor(palette.TOOL_BLADE_LIGHT)
        cells = QColor(palette.TOOL_BLUE)
        painter.setPen(QPen(INK, 1))
        painter.setBrush(silver)
        painter.drawPolygon(
            QPolygonF([QPointF(45, -59), QPointF(9, -98), QPointF(4, -94), QPointF(39, -55)])
        )
        self._metal(painter, QRectF(39, -62, 11, 9))
        for sign in (-1, 1):
            painter.save()
            painter.scale(1, sign)
            painter.setPen(QPen(INK, 1))
            painter.setBrush(silver)
            painter.drawPolygon(
                QPolygonF(
                    [
                        QPointF(x, y)
                        for x, y in ((43, 52), (393, 52), (393, 68), (283, 68), (258, 59), (43, 59))
                    ]
                )
            )
            for x in (43, 120, 184, 256):
                self._metal(painter, QRectF(x, 51, 7, 10))
            for x in range(285, 390, 21):
                painter.setBrush(LIGHT)
                painter.drawRect(QRectF(x, 54, 19, 12))
                painter.drawLine(x + 3, 57, x + 9, 57)
            self._metal(painter, QRectF(391, 10, 10, 58), silver)
            self._metal(painter, QRectF(238, 59, 7, 17))
            for x in (186, 243):
                painter.setPen(QPen(INK, 1.4))
                painter.setBrush(cells)
                painter.drawRect(QRectF(x, 74, 54, 24))
                painter.setPen(QPen(BLUE, 0.7))
                for dx in range(6, 54, 6):
                    painter.drawLine(x + dx, 75, x + dx, 97)
                for dy in (82, 90):
                    painter.drawLine(x + 1, dy, x + 53, dy)
            painter.restore()

    def _reflector(self, painter: QPainter, options: SketchOptions) -> None:
        hubble = options.kind == HUBBLE
        inside = not hubble and options.secondary == FLAT
        flat = not hubble and options.secondary != CONVEX
        radius = 53 if hubble else 39 + 1.25 * options.aperture_inches
        secondary = 89
        primary = 376 if hubble else 300 + 13 * options.primary_ratio
        focus = 440 if hubble else primary + 42 + options.back_focus * 0.15
        if inside:
            focus = secondary + (primary - secondary) * 0.41
        if hubble:
            self._hubble_body(painter)
        else:
            self._tube(painter, 46, primary + 18, radius)
            # Exaggerate the departures from flat so the two choices read at this size.
            plate = QPainterPath()
            plate.moveTo(66, -radius)
            plate.lineTo(66, radius)
            plate.lineTo(74, radius)
            if options.corrector == ASPHERE:
                plate.cubicTo(64, radius * 0.55, 78, radius * 0.5, 76, 0)
                plate.cubicTo(78, -radius * 0.5, 64, -radius * 0.55, 74, -radius)
            else:
                plate.lineTo(74, -radius)
            plate.closeSubpath()
            painter.setPen(QPen(INK, 1))
            painter.setBrush(GLASS)
            painter.drawPath(plate)
        secondary_radius = radius * (0.60 if options.secondary == REDESIGNED else 0.32)
        if not hubble and not flat:
            secondary_radius = radius * (0.25 + 0.7 / options.ratio)
        self._metal(
            painter, QRectF(secondary - 9, -secondary_radius, 9, 2 * secondary_radius), GLASS
        )
        if not flat:
            self._lens(painter, secondary, secondary_radius, 9, GLASS)
        for sign in (-1, 1):
            # The centre of the primary is open for the returning bundle.
            edge = sign * radius
            path = QPainterPath()
            path.moveTo(primary - 8, edge)
            path.quadTo(primary, edge * 0.62, primary, sign * 10)
            path.lineTo(primary + 12, sign * 10)
            path.lineTo(primary + 12, edge)
            path.closeSubpath()
            painter.setPen(QPen(INK, 1.25))
            painter.setBrush(GLASS)
            painter.drawPath(path)
            self._metal(painter, QRectF(primary + 12, min(edge, sign * 10), 6, radius - 10))
            for fraction in (0.74, 0.94):
                ray_y = edge * fraction
                hit = secondary_radius * fraction * 0.88
                end = focus
                if hubble and options.mirror == ORIGINAL and fraction > 0.9:
                    end -= 17
                if not hubble and options.corrector != ASPHERE and fraction > 0.9:
                    end -= 12
                self._ray(
                    painter,
                    (14, ray_y),
                    (primary - 8 * fraction**2, ray_y),
                    (secondary if flat else secondary + 3, sign * hit),
                    (end, 0),
                )
        if hubble:
            self._caption(painter, 106, -88, "Ritchey–Chrétien")
            self._caption(painter, 407, -88, options.mirror)
        else:
            self._caption(painter, 100, -88, options.corrector)
            self._caption(painter, primary, -88, "Primary mirror")
        self._caption(painter, 92, 84, "Flat secondary" if flat else "Convex secondary")
        if inside:
            painter.setPen(QPen(RAY, 2))
            painter.drawEllipse(QPointF(focus, 0), 4, 4)
            self._caption(painter, primary, 84, "Focus inside tube")
        else:
            self._output(painter, focus, options.view)
