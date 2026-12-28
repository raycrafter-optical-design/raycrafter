"""The drawing beside a search's form (#593): what the values mean, following the typing.

``SketchView`` paints a ``core.search_sketch.Sketch``: the places of the lenses to be found as pale
glass in dashed outline, since no lens is chosen yet, the light through them, the lengths, and a
space to be kept free as a hatched band. Its height is stretched where the design is long and thin,
as the side view's is. For a better lens in the present design it paints that design, the lens to
swap in red-brown.
"""

from __future__ import annotations

from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QBrush, QColor, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.search_sketch import (
    DETECTOR,
    IMAGE,
    LIGHT_SOURCE,
    MIRROR,
    PUPIL,
    Sketch,
    SketchCube,
    SketchLens,
    SketchPlane,
    SketchSpan,
)
from raycrafter.gui.design_drawing import RAY_COLOURS, paint_design
from raycrafter.gui.lens_shapes import METAL_ENGRAVING_PITCH_PX, engraving_brush, glass_hatch
from raycrafter.gui.style import colour_with_alpha

MOST_STRETCH = 4.0  # of the height over the length
SIDE_MARGIN_PX = 48
TOP_PX, BOTTOM_PX = 58, 46  # room for the names above and the lengths below
LENS_WIDTH_PX = 13.0
LENS_STEP_PX = 15.0  # from one lens of a group to the next
SPACE_BEYOND_PX = 6  # how far the band of a free space reaches beyond the light
SPACE_NAME_PX = 26  # its name over it: above the names of the planes and lenses
CUBE_WALL_SHARE = 0.17  # of a cube's half width
PLANE_COLOURS = {
    LIGHT_SOURCE: palette.SOURCE,
    PUPIL: palette.BACK_APERTURE,
    IMAGE: palette.IMAGE,
    DETECTOR: palette.DETECTOR,
    MIRROR: palette.FOLD_MIRROR,
}


class SketchView(QWidget):
    """Paints a ``Sketch``, as large as there is room."""

    def __init__(self) -> None:
        super().__init__()
        self.sketch: Sketch | None = None
        self.setMinimumHeight(190)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        """A wide, low drawing."""
        return QSize(420, 260)

    def show_sketch(self, sketch: Sketch) -> None:
        """Draw this one from now on."""
        self.sketch = sketch
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Paint it: cubes, spaces, light, lenses, planes, then the words."""
        sketch = self.sketch
        if sketch is None:
            return
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        if sketch.design is not None:
            box = QRectF(self.rect()).adjusted(24, 24, -24, -24)
            paint_design(painter, sketch.design, box, chosen=sketch.chosen)
            painter.end()
            return
        start, end = sketch.z_range
        across = (self.width() - 2 * SIDE_MARGIN_PX) / max(end - start, 1e-6)
        room = self.height() - TOP_PX - BOTTOM_PX
        up = min(0.5 * room / max(sketch.half_height, 1e-6), MOST_STRETCH * across)
        if sketch.cubes:  # a cube must look like one
            across = up = min(across, up)
        self._across, self._up = across, up
        self._left = 0.5 * (self.width() - across * (end - start)) - across * start
        self._middle = TOP_PX + 0.5 * room
        # A small source or detector has its name clear of the light and the housing
        tallest = max((lens.half_height for lens in sketch.lenses), default=0.0)
        self._names_y = self._middle - up * tallest if sketch.housing else None
        self._foot = self._middle + up * sketch.half_height + 14

        painter.setPen(QPen(QColor(palette.AXIS_LINE), 1.0, Qt.PenStyle.DashLine))
        painter.drawLine(self._at(start, 0.0), self._at(end, 0.0))
        for span in sketch.spans:
            if span.is_space:
                self._space(painter, span, sketch.half_height)
        for cube in sketch.cubes:
            self._cube(painter, cube)
        for ray in sketch.rays:
            colour = RAY_COLOURS[ray.colour % len(RAY_COLOURS)]
            painter.setPen(QPen(colour_with_alpha(colour, 200), 1.1))
            painter.drawPolyline(QPolygonF([self._at(z, y) for z, y in ray.points]))
        for lens in sketch.lenses:
            self._lens(painter, lens)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(QPen(QColor(palette.DETECTOR), 1.2))
        for line in sketch.housing:
            painter.drawPolyline(QPolygonF([self._at(z, y) for z, y in line]))
        taken = [self._plane(painter, plane) for plane in sketch.planes]
        for name in sketch.names:
            middle = self._at(0.5 * (name.start + name.end), name.half_height)
            self._words(
                painter, middle.x(), middle.y() - 12, name.text, palette.LENS_HOVER, tuple(taken)
            )
        for span in sketch.spans:
            if not span.is_space:
                self._length(painter, span)
        painter.end()

    def _at(self, z: float, y: float) -> QPointF:
        return QPointF(self._left + self._across * z, self._middle - self._up * y)

    def _words(
        self,
        painter: QPainter,
        x: float,
        y: float,
        text: str,
        colour: str,
        taken: tuple[QRectF, ...] = (),
    ) -> QRectF:
        """Words centred on x, kept inside the drawing, the middle of their last line at y, or
        higher where other words have ``taken`` that place. Returns their own place."""
        metrics = painter.fontMetrics()
        lines = text.split("\n")
        width = max(metrics.horizontalAdvance(line) for line in lines) + 8
        left = min(max(x - 0.5 * width, 2.0), self.width() - width - 2.0)
        height = metrics.height() * len(lines)
        box = QRectF(left, y + 0.5 * metrics.height() - height, width, height)
        for other in taken:
            if box.intersects(other):
                box.moveBottom(other.top())
        painter.fillRect(box, colour_with_alpha(palette.PAPER, 215))  # over a band or the light
        painter.setPen(QColor(colour))
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, text)
        return box

    def _lens(self, painter: QPainter, lens: SketchLens) -> None:
        """The place of a lens or a group: pale glass, dashed, as it is still to be found."""
        middle = self._at(lens.z, 0.0)
        half = max(self._up * lens.half_height, 9.0)
        first = middle.x() - 0.5 * LENS_STEP_PX * (lens.count - 1)
        for number in range(lens.count):
            path = self._lens_shape(first + number * LENS_STEP_PX, middle.y(), half, lens.diverging)
            painter.fillPath(path, QColor(palette.PAPER))
            painter.fillPath(path, colour_with_alpha(palette.LENS, 50))
            painter.fillPath(path, glass_hatch(8, reverse=bool(number % 2)))
            painter.setPen(QPen(QColor(palette.LENS), 1.3, Qt.PenStyle.DashLine))
            painter.drawPath(path)
        if lens.name:
            self._words(painter, middle.x(), middle.y() - half - 12, lens.name, palette.LENS_HOVER)

    @staticmethod
    def _lens_shape(x: float, y: float, half: float, diverging: bool) -> QPainterPath:
        """A lens seen from the side: thick in the middle or, if it spreads light, at its rim."""
        wide = 0.5 * LENS_WIDTH_PX
        path = QPainterPath()
        if diverging:
            path.moveTo(x - wide, y - half)
            path.lineTo(x + wide, y - half)
            path.quadTo(x - 0.4 * wide, y, x + wide, y + half)
            path.lineTo(x - wide, y + half)
            path.quadTo(x + 0.4 * wide, y, x - wide, y - half)
        else:
            path.moveTo(x, y - half)
            path.quadTo(x + 2 * wide, y, x, y + half)
            path.quadTo(x - 2 * wide, y, x, y - half)
        return path

    def _plane(self, painter: QPainter, plane: SketchPlane) -> QRectF:
        """A plane and its name; where the name is."""
        colour = PLANE_COLOURS[plane.what]
        half = plane.half_height
        lean = half * self._up / self._across if plane.what == MIRROR else 0.0
        top, foot = self._at(plane.z + lean, half), self._at(plane.z - lean, -half)
        painter.setPen(
            QPen(QColor(colour), 4.0 if plane.what == DETECTOR else 2.4, cap=Qt.PenCapStyle.FlatCap)
        )
        painter.drawLine(top, foot)
        y = top.y() if self._names_y is None else min(top.y(), self._names_y)
        x = self._at(plane.z, 0.0).x()
        return self._words(
            painter, x, y - 14, self._name_beside_lenses(painter, x, plane.name), colour
        )

    def _name_beside_lenses(self, painter: QPainter, x: float, name: str) -> str:
        """A plane's name, on two lines where on one it would run into a lens beside it."""
        assert self.sketch is not None
        width = painter.fontMetrics().horizontalAdvance(name) + 8
        left = min(max(x - 0.5 * width, 2.0), self.width() - width - 2.0)  # as ``_words`` has it
        in_the_way = any(
            abs(self._at(lens.z, 0.0).x() - (left + 0.5 * width))
            < 0.5 * width + 0.5 * LENS_STEP_PX * (lens.count - 1) + 0.5 * LENS_WIDTH_PX
            for lens in self.sketch.lenses
        )
        words = name.split(" ")
        if not in_the_way or len(words) < 2:
            return name
        half = (len(words) + 1) // 2
        return " ".join(words[:half]) + "\n" + " ".join(words[half:])

    def _cube(self, painter: QPainter, cube: SketchCube) -> None:
        """A cage cube cut through: brass walls with an opening for the light, and its dichroic."""
        corner = self._at(cube.z - cube.half_width, cube.half_width)
        side = 2.0 * self._up * cube.half_width
        outside = QRectF(corner.x(), corner.y(), side, side)
        wall = CUBE_WALL_SHARE * 0.5 * side
        path = QPainterPath()
        path.setFillRule(Qt.FillRule.OddEvenFill)
        path.addRect(outside)
        path.addRect(outside.adjusted(wall, wall, -wall, -wall))
        openings = QPainterPath()
        half_open = 0.62 * 0.5 * side
        openings.addRect(
            QRectF(outside.left() - 1, self._middle - half_open, side + 2, 2 * half_open)
        )
        path = path.subtracted(openings)
        painter.fillRect(outside, colour_with_alpha(palette.CUBE_FOOTPRINT, 50))
        painter.fillPath(path, QColor(palette.TOOL_BRASS))
        painter.fillPath(path, engraving_brush(METAL_ENGRAVING_PITCH_PX))
        painter.setPen(QPen(QColor(palette.TOOL_INK), 0.9))
        painter.drawPath(path)
        self._words(
            painter, outside.center().x(), outside.top() - 12, cube.name, palette.TEXT_SECONDARY
        )

    def _space(self, painter: QPainter, span: SketchSpan, half_height: float) -> None:
        """A space kept free: a hatched band between dashed edges."""
        top, foot = self._at(span.start, half_height), self._at(span.end, -half_height)
        band = QRectF(top, foot).adjusted(0, -SPACE_BEYOND_PX, 0, SPACE_BEYOND_PX)
        painter.fillRect(band, colour_with_alpha(palette.TOOL_CHOSEN, 80))
        brush = QBrush(colour_with_alpha(palette.ACCENT, 70), Qt.BrushStyle.BDiagPattern)
        painter.fillRect(band, brush)
        painter.setPen(QPen(QColor(palette.ACCENT), 1.2, Qt.PenStyle.DashLine))
        painter.drawLine(band.topLeft(), band.bottomLeft())
        painter.drawLine(band.topRight(), band.bottomRight())
        self._words(
            painter, band.center().x(), band.top() - SPACE_NAME_PX, span.text, palette.ACCENT_DARK
        )

    def _length(self, painter: QPainter, span: SketchSpan) -> None:
        start, end = self._at(span.start, 0.0).x(), self._at(span.end, 0.0).x()
        y = self._foot
        painter.setPen(QPen(QColor(palette.GAP_LINE), 1.0))
        painter.drawLine(QPointF(start, y), QPointF(end, y))
        for x in (start, end):
            painter.drawLine(QPointF(x, y - 4), QPointF(x, y + 4))
        self._words(painter, 0.5 * (start + end), y + 13, span.text, palette.TEXT_SECONDARY)
