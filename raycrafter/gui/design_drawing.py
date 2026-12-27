"""A whole design as one small drawing (#593): lenses, cubes, detector and rays, true to scale.

``paint_design`` paints a ``FoldedDrawing`` (the core's own outlines, cuts and rays, bent at each
mirror) with a painter, in the look of the side view: glass washed and hatched, cut metal in
engraved brass. It is for pictures to compare, in lists and beside figures: nothing in it can be
picked or moved. ``DesignPicture`` is a widget with one such drawing, and the lengths under it.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence

import numpy as np
from PyQt6.QtCore import QPointF, QRectF, QSize, Qt
from PyQt6.QtGui import QColor, QPainter, QPainterPath, QPaintEvent, QPen, QPolygonF
from PyQt6.QtWidgets import QSizePolicy, QWidget

from raycrafter import palette
from raycrafter.core.folded_drawing import ElementDrawing, FoldedDrawing, Polyline
from raycrafter.core.search_report import Length
from raycrafter.gui.lens_shapes import METAL_ENGRAVING_PITCH_PX, engraving_brush, glass_hatch
from raycrafter.gui.style import colour_with_alpha

# The fields' rays, from the axis outwards.
RAY_COLOURS = (palette.RAY, palette.MARGINAL_RAY, palette.TOOL_RAY)
RAY_ALPHA = 190
GLASS_ALPHA = 60
CHOSEN_ALPHA = 105  # of a lens that is pointed out
HATCH_PITCH_PX = 8
SMALLEST_HATCHED_PX = 40  # a lens lower than this is only washed
LENGTH_ROW_PX = 38  # under the drawing, for its lengths: two lines of text
LENGTH_TICK_PX = 4
BEYOND_SHARE = 0.10  # how much of the light in front and behind is shown, of the design's size

Extent = tuple[float, float, float, float]  # left, right, bottom, top, in mm


def drawing_extent(drawing: FoldedDrawing) -> Extent:
    """What must be seen of a design, in its own mm: its parts, its source and its image or
    detector. Of light that comes from farther away, or goes on, only a short piece."""
    parts = [piece for element in drawing.elements for piece in (*element.bodies, *element.lines)]
    ends = [*parts, *drawing.housing, *drawing.source]
    ends += [piece for piece in (drawing.image, drawing.detector) if piece is not None]
    left, right, bottom, top = _extent(ends)
    rays = [ray for field in drawing.rays for ray in field]
    if rays:
        first, last, low, high = _extent(rays)
        piece = BEYOND_SHARE * max(right - left, top - bottom)
        left, right = min(left, max(first, left - piece)), max(right, min(last, right + piece))
        bottom, top = min(bottom, max(low, bottom - piece)), max(top, min(high, top + piece))
    return left, right, bottom, top


def _extent(pieces: Iterable[Polyline]) -> Extent:
    across = np.concatenate([piece[0] for piece in pieces])
    up = np.concatenate([piece[1] for piece in pieces])
    return (
        float(np.nanmin(across)),
        float(np.nanmax(across)),
        float(np.nanmin(up)),
        float(np.nanmax(up)),
    )


def common_scale(extents: Sequence[Extent], width_px: float, height_px: float) -> float:
    """The pixels per mm at which every one of these drawings fits a box, so that they can be
    compared by eye."""
    widest = max(right - left for left, right, _bottom, _top in extents)
    tallest = max(top - bottom for _left, _right, bottom, top in extents)
    return min(width_px / widest, height_px / tallest)


def paint_design(
    painter: QPainter,
    drawing: FoldedDrawing,
    box: QRectF,
    pixels_per_mm: float | None = None,
    chosen: int | None = None,
    centred: bool = True,
) -> tuple[float, float]:
    """Paint a design into a box.

    Parameters
    ----------
    painter : QPainter
    drawing : FoldedDrawing
    box : QRectF
    pixels_per_mm : float, optional
        The scale; as large as fits the box if it is not given.
    chosen : int, optional
        The element to point out, by its index.
    centred : bool
        False to start at the left of the box, so that lengths can be compared down a list.

    Returns
    -------
    (float, float)
        Where the design's z = 0 is, in pixels from the left, and the pixels per mm.
    """
    left, right, bottom, top = drawing_extent(drawing)
    scale = pixels_per_mm or common_scale([(left, right, bottom, top)], box.width(), box.height())
    spare = box.width() - scale * (right - left)
    origin_x = box.left() + (0.5 * spare if centred else 0.0) - scale * left
    origin_y = box.center().y() + 0.5 * scale * (bottom + top)

    def line(piece: Polyline) -> QPolygonF:
        return QPolygonF(
            [
                QPointF(origin_x + scale * z, origin_y - scale * y)
                for z, y in zip(piece[0], piece[1])
                if math.isfinite(z) and math.isfinite(y)
            ]
        )

    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    drawn = QRectF(
        QPointF(origin_x + scale * left, origin_y - scale * top),
        QPointF(origin_x + scale * right, origin_y - scale * bottom),
    )
    painter.setClipRect(drawn.adjusted(-2, -2, 2, 2))
    if drawing.axis is not None:
        painter.setPen(QPen(QColor(palette.AXIS_LINE), 0.8, Qt.PenStyle.DashLine))
        painter.drawPolyline(line(drawing.axis))
    metal = [element for element in drawing.elements if element.kind == "cube"]
    for element in metal:
        _paint_cube(painter, element, line)
    small = scale * (top - bottom) < SMALLEST_HATCHED_PX
    for number, rays in enumerate(drawing.rays):
        colour = RAY_COLOURS[number % len(RAY_COLOURS)]
        painter.setPen(QPen(colour_with_alpha(colour, RAY_ALPHA), 0.7 if small else 1.0))
        for ray in rays:
            painter.drawPolyline(line(ray))
    for element in drawing.elements:
        if element.kind != "cube":
            _paint_element(painter, element, line, small, element.index == chosen)
    if drawing.image is not None and drawing.detector is None:
        painter.setPen(QPen(QColor(palette.IMAGE), 1.2 if small else 2.0))
        painter.drawPolyline(line(drawing.image))
    painter.setPen(QPen(QColor(palette.SOURCE), 2.0 if small else 4.0, cap=Qt.PenCapStyle.FlatCap))
    for piece in drawing.source:
        painter.drawPolyline(line(piece))
    painter.setPen(QPen(QColor(palette.DETECTOR_HOUSING), 1.2))
    for piece in drawing.housing:
        painter.drawPolyline(line(piece))
    if drawing.detector is not None:
        width = 3.0 if small else 5.0
        painter.setPen(QPen(QColor(palette.DETECTOR), width, cap=Qt.PenCapStyle.FlatCap))
        painter.drawPolyline(line(drawing.detector))
    painter.restore()
    return origin_x, scale


def _paint_cube(painter: QPainter, element: ElementDrawing, line) -> None:
    """A cage cube cut through its middle: engraved brass."""
    path = QPainterPath()
    path.setFillRule(Qt.FillRule.OddEvenFill)
    for body in element.bodies:
        path.addPolygon(line(body))
        path.closeSubpath()
    painter.fillPath(path, QColor(palette.TOOL_BRASS))
    painter.fillPath(path, engraving_brush(METAL_ENGRAVING_PITCH_PX))
    painter.setPen(QPen(QColor(palette.TOOL_INK), 0.8))
    for edge in element.lines:
        painter.drawPolyline(line(edge))


def _paint_element(
    painter: QPainter, element: ElementDrawing, line, small: bool, is_chosen: bool
) -> None:
    """A lens, or anything else that is drawn with lines."""
    colour = palette.TOOL_RAY if is_chosen else palette.LENS
    for number, body in enumerate(element.bodies):
        path = QPainterPath()
        path.addPolygon(line(body))
        path.closeSubpath()
        painter.fillPath(
            path, colour_with_alpha(colour, CHOSEN_ALPHA if is_chosen else GLASS_ALPHA)
        )
        if not small:
            painter.fillPath(path, glass_hatch(HATCH_PITCH_PX, reverse=bool(number % 2)))
    ink = palette.TOOL_RAY if is_chosen else palette.TOOL_INK
    width = 0.8 if small else 1.2
    if element.kind in ("mirror", "paraxial"):
        ink, width = palette.FOLD_MIRROR, 1.6 * width
    painter.setPen(QPen(QColor(ink), width))
    for piece in element.lines:
        painter.drawPolyline(line(piece))


def paint_lengths(
    painter: QPainter, lengths: Sequence[Length], origin_x: float, scale: float, y: float
) -> None:
    """Lengths in a row under a drawing: each a fine line with ticks at its ends and its text under
    the middle, a line lower where it would run into the one before it."""
    painter.save()
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)
    metrics = painter.fontMetrics()
    taken_to = -math.inf
    for length in lengths:
        start, end = origin_x + scale * length.start_mm, origin_x + scale * length.end_mm
        painter.setPen(QPen(QColor(palette.GAP_LINE), 1.0))
        painter.drawLine(QPointF(start, y), QPointF(end, y))
        for x in (start, end):
            painter.drawLine(QPointF(x, y - LENGTH_TICK_PX), QPointF(x, y + LENGTH_TICK_PX))
        text_width = metrics.horizontalAdvance(length.text)
        painter.setPen(QColor(palette.TEXT_SECONDARY))
        middle = 0.5 * (start + end)
        left = middle - 0.5 * text_width - 3
        lower = metrics.height() - 2 if left < taken_to else 0
        taken_to = left + text_width + 9 if not lower else taken_to
        box = QRectF(left, y + 3 + lower, text_width + 6, metrics.height())
        painter.drawText(box, Qt.AlignmentFlag.AlignCenter, length.text)
    painter.restore()


class DesignPicture(QWidget):
    """One design's drawing, as large as the widget allows, on plain paper."""

    def __init__(self, height_px: int) -> None:
        super().__init__()
        self.drawing: FoldedDrawing | None = None
        self.lengths: tuple[Length, ...] = ()
        self.chosen: int | None = None
        self.setMinimumHeight(height_px)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

    def sizeHint(self) -> QSize:
        """As high as asked for; the width is what there is."""
        return QSize(320, self.minimumHeight())

    def show_design(
        self,
        drawing: FoldedDrawing | None,
        lengths: tuple[Length, ...] = (),
        chosen: int | None = None,
    ) -> None:
        """Draw this design, with these lengths under it, one element pointed out."""
        self.drawing, self.lengths, self.chosen = drawing, lengths, chosen
        self.update()

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """Paint the drawing, and the lengths under it."""
        if self.drawing is None:
            return
        painter = QPainter(self)
        room = LENGTH_ROW_PX if self.lengths else 0
        box = QRectF(self.rect()).adjusted(8, 6, -8, -6 - room)
        origin_x, scale = paint_design(painter, self.drawing, box, chosen=self.chosen)
        if self.lengths:
            _left, _right, bottom, top = drawing_extent(self.drawing)
            foot = box.center().y() + 0.5 * scale * (top - bottom)
            paint_lengths(painter, self.lengths, origin_x, scale, min(foot + 9, box.bottom() + 6))
        painter.end()
