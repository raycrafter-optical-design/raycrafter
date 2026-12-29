"""The light a beam splitter cube sends the other way, on the side view and its folded drawing (#592).

``CubeWaysMarks`` draws what ``raycrafter.core.cube_ways`` works out: a short dashed stub of the light
the design does not follow, in the fields' own colours, fainter the less of it there is and with an
arrow at its end; and beside each way out the share of the light that takes it, in whole percent. A way
out towards or away from the reader is a small ring with a dot or a cross in the middle of the cube.

It is one graphics item, drawn in screen pixels, so that arrows and words keep their size at any
zoom. The words are put where they cover least of the elements and captions (``place``), and are left
out rather than put on top of one another.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, QSizeF, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetricsF, QPainter, QPen, QPolygonF

from raycrafter import palette
from raycrafter.core.cube_ways import AWAY, CubeWaysDrawing, strength
from raycrafter.core.state import OpticalState, PlacedLens, PlacedMirror
from raycrafter.gui import analysis_modes
from raycrafter.gui.style import colour_with_alpha

SHOWN_KEY = "view/show_cube_ways"  # QSettings key; shown unless switched off
CUBE_WAYS_TEXT = "Light leaving cubes the other way"
Z_VALUE = 20  # over the rays and the glass, under the captions of a hovered plane and the tags
LINE_WIDTH_PX = 1.3
DASHES = [4.0, 3.0]  # on and off, in line widths
ARROW_LENGTH_PX, ARROW_HALF_WIDTH_PX = 9.0, 4.0
RING_RADIUS_PX = 6.0  # of the mark for a way out towards or away from the reader
FONT_SCALE = 0.92
LABEL_PADDING_PX = (3.0, 0.0)  # of the paper behind a label: at its sides, above and below
LABEL_GAP_PX = 4.0  # between a label and the light or face beside it
LABEL_PAPER_ALPHA = 215
BACK_PREFIX = "back "  # of the shares on the way back, where both passes are drawn at one cube
# What a label covers costs, by the share of it covered; and a little for each place less liked. To
# touch an element at all costs more than any place that is clear.
VIEW_COST, LABEL_COST, ELEMENT_COST, LIGHT_COST, ORDER_COST = 50.0, 20.0, 2.0, 1.0, 0.05
TOUCH_COST = 0.5
STEPS_ASIDE = (0.5, 1.0, 1.5)  # how far words may stand aside from a stub's end, in their widths
WORST_COST = 10.0  # a label that would cost more than this is left out


def ways_shown_setting() -> bool:
    """Whether the user has the light leaving cubes drawn: yes, unless switched off."""
    return analysis_modes.window_settings().value(SHOWN_KEY, True, type=bool)


def remember_ways_shown(shown: bool) -> None:
    """Keep the user's choice for the next window."""
    analysis_modes.window_settings().setValue(SHOWN_KEY, shown)


def elements_mm(state: OpticalState) -> list[tuple[float, float, float, float]]:
    """The box each element fills in the straight side view (left, bottom, right, top)."""
    boxes = []
    for element in state.elements:
        if isinstance(element, PlacedLens):
            half = element.outside_semi_diameter_mm
        elif isinstance(element, PlacedMirror):
            half = element.half_width_mm
        else:
            continue
        boxes.append((element.z, -half, element.back_z, half))
    return boxes


@dataclass
class _Label:
    """Words put in place: ``rect`` in the plot item's pixels."""

    text: str
    rect: QRectF


class CubeWaysMarks(pg.GraphicsObject):
    """The stubs, arrows and percentages of every cube of a plot of the bench.

    Attributes
    ----------
    labels : list of _Label
        The words shown and where, for ``paint`` and the tests.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        super().__init__()
        self.plot_item = plot_item
        self.setParentItem(plot_item)
        self.setZValue(Z_VALUE)
        self.setAcceptedMouseButtons(Qt.MouseButton.NoButton)
        self.drawings: list[CubeWaysDrawing] = []
        self.colours: list[str] = []
        self.selected_field = 0
        self.elements_mm: list[tuple[float, float, float, float]] = []
        self.labels: list[_Label] = []
        self.name_the_way_back = False
        self.buttons_px: Callable[[], list[QRectF]] = list  # what else lies over the plot
        self.switched_on = ways_shown_setting()  # set by View > "Light leaving cubes..."
        self.hide()

    def boundingRect(self) -> QRectF:  # noqa: N802 (Qt's name)
        """The plot's data area, which it never leaves."""
        return self.plot_item.vb.geometry()

    def show_ways(
        self,
        drawings: list[CubeWaysDrawing],
        colours: list[str],
        selected_field: int,
        elements_mm: Sequence[tuple[float, float, float, float]],
        name_the_way_back: bool = False,
    ) -> None:
        """Draw these ways out instead of the last ones; none hides the item.

        Parameters
        ----------
        drawings : list of CubeWaysDrawing
        colours : list of str
            Each field's.
        selected_field : int
            Whose colour the arrows have, as the shares are its.
        elements_mm : sequence of tuple
            The boxes the elements fill (left, bottom, right, top), which words are kept off.
        name_the_way_back : bool
            Say which shares are of the way back: where the drawing has one cube for both passes.
        """
        self.drawings = drawings
        self.colours, self.selected_field = colours, selected_field
        self.elements_mm = list(elements_mm)
        self.name_the_way_back = name_the_way_back
        self.setVisible(bool(drawings))
        self.place()

    def clear(self) -> None:
        """Draw nothing."""
        self.show_ways([], [], 0, [])

    # ------------------------------------------------------------------------- placing

    def _to_pixels(self, points: np.ndarray) -> np.ndarray:
        """Points (n, 2) of the drawing (mm) in the plot item's pixels."""
        box = self.plot_item.vb
        (left, right), (bottom, top) = box.viewRange()
        area = box.geometry()
        scale = np.array([area.width() / (right - left), -area.height() / (top - bottom)])
        corner = np.array([area.left(), area.top()])
        return corner + (np.asarray(points, dtype=float) - [left, top]) * scale

    def _font(self) -> QFont:
        font = QFont(self.plot_item.vb.scene().font() if self.scene() else QFont())
        font.setPointSizeF(max(font.pointSizeF() * FONT_SCALE, 8.0))
        font.setWeight(QFont.Weight.DemiBold)
        return font

    def place(self, *_args) -> None:
        """Put the words where they cover least; called again when the view is zoomed or resized."""
        self.labels = []
        self.prepareGeometryChange()
        if not self.drawings or self.plot_item.vb.width() <= 1.0:
            self.update()
            return
        metrics = QFontMetricsF(self._font())
        elements = [self._box_px(each) for each in self.elements_mm]
        captions = self._captions_px() + self.buttons_px()
        for drawing in self.drawings:
            light = self._light_px(drawing)
            for text, places in self._wanted(drawing, metrics):
                if text:
                    self._place_label(text, places, elements, captions, light)
        self.update()

    def _place_label(
        self,
        text: str,
        places: list[QRectF],
        elements: list[QRectF],
        captions: list[QRectF],
        light: list[QRectF],
    ) -> None:
        """Keep the place where ``text`` covers least, unless every one is bad."""
        area = self.boundingRect()
        taken = captions + [label.rect for label in self.labels]

        def cost(number: int) -> float:
            rect = places[number]
            outside = 1.0 - _covered(rect, area)
            return (
                VIEW_COST * outside
                + LABEL_COST * sum(_covered(rect, other) for other in taken)
                + ELEMENT_COST * sum(_covered(rect, other) for other in elements)
                + TOUCH_COST * any(_covered(rect, other) > 0.0 for other in elements)
                + LIGHT_COST * sum(_covered(rect, other) for other in light)
                + ORDER_COST * number
            )

        costs = [cost(number) for number in range(len(places))]
        best = int(np.argmin(costs))
        if costs[best] <= WORST_COST and not any(
            _covered(places[best], label.rect) > 0.0 for label in self.labels
        ):
            self.labels.append(_Label(text, places[best]))

    def _wanted(
        self, drawing: CubeWaysDrawing, metrics: QFontMetricsF
    ) -> list[tuple[str, list[QRectF]]]:
        """The words of one cube, each with the places it could stand, the best liked first: the
        share leaving the other way beside the end of its stub, that going on beside the cube's
        back, away from the stub."""

        def size(text: str) -> np.ndarray:
            width = metrics.horizontalAdvance(text) + 2.0 * LABEL_PADDING_PX[0]
            return np.array([width, metrics.height() + 2.0 * LABEL_PADDING_PX[1]])

        ways = drawing.ways
        prefix = BACK_PREFIX if self.name_the_way_back and ways.is_return else ""
        aside_text, ahead_text = f"{prefix}{ways.aside_text}", f"{prefix}{ways.ahead_text}"
        aside_px, ahead_px = self._half_width_px(drawing)
        # From the axis to the cube's side, across the light going on
        cube_px = self._half_width_px(replace(drawing, half_width_mm=drawing.half_cube_mm))[1]
        ahead = self._to_pixels(np.column_stack(drawing.ahead))
        onwards = ahead[1] - ahead[0]
        if drawing.aside is not None:
            aside = self._to_pixels(np.column_stack(drawing.aside))
            aside_places = _beside(size(aside_text), aside[::-1], onwards, aside_px)
            away = aside[0] - aside[1]
        else:  # above or below the ring, clear of the light going on, which passes behind it
            centre = self._to_pixels(np.array([drawing.centre]))[0]
            away = np.array([-onwards[1], onwards[0]])
            off_px = max(RING_RADIUS_PX, ahead_px)
            places = _beside(size(aside_text), np.array([centre, centre + onwards]), -away, off_px)
            aside_places = places[2:4]  # those right over the ring

        # Never further along: a lens may stand there, and the share is what reaches it
        ahead_places = _beside(size(ahead_text), ahead, away, ahead_px, cube_px)
        if self._is_met_twice(drawing):  # outside a corner it would seem to be of another way out
            step = onwards / np.linalg.norm(onwards) * (metrics.height() + LABEL_GAP_PX)
            further = [place.translated(*step) for place in ahead_places[:2]]
            ahead_places = ahead_places[:2] + further
        return [(aside_text, aside_places), (ahead_text, ahead_places)]

    def _is_met_twice(self, drawing: CubeWaysDrawing) -> bool:
        """Whether light on the way back leaves the same cube where it is drawn (the folded view)."""
        same = [each for each in self.drawings if np.allclose(each.centre, drawing.centre)]
        return len(same) > 1

    def _half_width_px(self, drawing: CubeWaysDrawing) -> tuple[float, float]:
        """Half the width of the light leaving the other way, and of that going on, in pixels."""
        zero, one = self._to_pixels(np.array([[0.0, 0.0], [1.0, 1.0]]))
        per_mm = np.abs(one - zero)
        ahead_h, ahead_v = (abs(end - start) for start, end in drawing.ahead)
        across_ahead = per_mm[1] if ahead_h >= ahead_v else per_mm[0]
        across_aside = per_mm[0] if ahead_h >= ahead_v else per_mm[1]
        return drawing.half_width_mm * across_aside, drawing.half_width_mm * across_ahead

    def _box_px(self, box_mm: tuple[float, float, float, float]) -> QRectF:
        left, bottom, right, top = box_mm
        corners = self._to_pixels(np.array([[left, top], [right, bottom]]))
        return QRectF(QPointF(*corners[0]), QPointF(*corners[1])).normalized()

    def _light_px(self, drawing: CubeWaysDrawing) -> list[QRectF]:
        """The boxes of the light leaving a cube both ways."""
        boxes = []
        for line in (drawing.ahead, drawing.aside):
            if line is None:
                continue
            points = np.column_stack(line)
            half = drawing.half_width_mm
            low, high = points.min(axis=0), points.max(axis=0)
            across = np.array([0.0, half]) if np.ptp(line[0]) > np.ptp(line[1]) else [half, 0.0]
            boxes.append(self._box_px((*(low - across), *(high + across))))
        return boxes

    def _captions_px(self) -> list[QRectF]:
        """The other words on the plot: captions of planes, gaps and tags."""
        boxes = []
        holders = (self.plot_item, self.plot_item.vb.childGroup)
        for item in (each for holder in holders for each in holder.childItems()):
            if isinstance(item, pg.TextItem) and item.isVisible():
                boxes.append(self.plot_item.mapRectFromScene(item.sceneBoundingRect()))
        return boxes

    # ------------------------------------------------------------------------- painting

    def paint(self, painter: QPainter, *_args) -> None:
        """Draw the stubs, then their arrows, then the words."""
        painter.setClipRect(self.boundingRect())
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        for drawing in self.drawings:
            self._paint_light(painter, drawing)
        painter.setFont(self._font())
        for label in self.labels:
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(colour_with_alpha(palette.PAPER, LABEL_PAPER_ALPHA))
            painter.drawRoundedRect(label.rect, 3.0, 3.0)
            painter.setPen(QColor(palette.TEXT))
            painter.drawText(label.rect, Qt.AlignmentFlag.AlignCenter, label.text)

    def _paint_light(self, painter: QPainter, drawing: CubeWaysDrawing) -> None:
        shares = drawing.ways.field_shares
        for lines, colour, share in zip(drawing.lines, self.colours, shares):
            pen = QPen(colour_with_alpha(colour, round(255 * strength(share))), LINE_WIDTH_PX)
            pen.setDashPattern(DASHES)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            painter.setPen(pen)
            for line in lines:
                points = self._to_pixels(np.column_stack(line))
                painter.drawPolyline(QPolygonF([QPointF(*point) for point in points]))
        share = shares[self.selected_field]
        if strength(share) == 0.0 or self.selected_field >= len(self.colours):
            return
        colour = colour_with_alpha(
            self.colours[self.selected_field], round(255 * min(strength(share) + 0.15, 1.0))
        )
        if drawing.aside is None:
            self._paint_ring(painter, drawing, colour)
        else:
            self._paint_arrow(painter, drawing, colour)

    def _paint_arrow(self, painter: QPainter, drawing: CubeWaysDrawing, colour: QColor) -> None:
        """A filled head at the end of the stub. Light that runs back along the design's own has no
        lines, so its arrow has a shaft, beside that light."""
        assert drawing.aside is not None
        start, tip = self._to_pixels(np.column_stack(drawing.aside))
        along = (tip - start) / np.linalg.norm(tip - start)
        across = np.array([-along[1], along[0]])
        if not any(drawing.lines):
            beside = across * (self._half_width_px(drawing)[0] + LABEL_GAP_PX)
            start, tip = start + beside, tip + beside
            painter.setPen(QPen(colour, LINE_WIDTH_PX))
            painter.drawLine(QPointF(*start), QPointF(*(tip + along)))
        head = [
            tip + along * ARROW_LENGTH_PX,
            tip + across * ARROW_HALF_WIDTH_PX,
            tip + along * 0.25 * ARROW_LENGTH_PX,
            tip - across * ARROW_HALF_WIDTH_PX,
        ]
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(colour)
        painter.drawPolygon(QPolygonF([QPointF(*point) for point in head]))

    def _paint_ring(self, painter: QPainter, drawing: CubeWaysDrawing, colour: QColor) -> None:
        """The signs for an arrow seen from behind (a cross) and from in front (a dot)."""
        middle = QPointF(*self._to_pixels(np.array([drawing.centre]))[0])
        painter.setPen(QPen(colour, 1.6))
        painter.setBrush(QColor(palette.PAPER))
        painter.drawEllipse(middle, RING_RADIUS_PX, RING_RADIUS_PX)
        if drawing.out_of_page == AWAY:
            arm = RING_RADIUS_PX * math.sqrt(0.5)
            painter.drawLine(middle + QPointF(-arm, -arm), middle + QPointF(arm, arm))
            painter.drawLine(middle + QPointF(-arm, arm), middle + QPointF(arm, -arm))
        else:
            painter.setBrush(colour)
            painter.drawEllipse(middle, 1.5, 1.5)


def _beside(
    size: np.ndarray,
    line: np.ndarray,
    first_side: np.ndarray,
    off_px: float,
    corner_px: float | None = None,
) -> list[QRectF]:
    """Where words of a size could stand by a way out: beside the light, on the side ``first_side``
    before the other, ``off_px`` being the half width of the light and ``line`` its middle. By the light
    going on (``corner_px`` given, how far the cube's corner is from its middle) they start at the
    cube, or stand outside its corner. By a stub they end at its tip, which ``line`` starts from, or
    straddle it, or stand beyond it, or else a little aside (``STEPS_ASIDE``: the lengths of gaps may
    take the room by a stub that ends low); never further back, where they would seem to belong to
    the cube."""
    along = (line[1] - line[0]) / max(float(np.linalg.norm(line[1] - line[0])), 1e-9)
    across = np.array([-along[1], along[0]])
    if across @ first_side < 0.0:
        across = -across
    half_along, half_across = 0.5 * np.abs(along) @ size, 0.5 * np.abs(across) @ size
    middles = []
    inwards = [half_along + LABEL_GAP_PX] + ([0.0, -half_along] if corner_px is None else [])
    for along_px in inwards:
        for side in (across, -across):
            middles.append(
                line[0] + along * along_px + side * (off_px + LABEL_GAP_PX + half_across)
            )
    if corner_px is None:
        middles.append(line[0] - along * (half_along + LABEL_GAP_PX + ARROW_LENGTH_PX))
        middles += [
            middles[number] + side * shift * 2.0 * half_across
            for shift in STEPS_ASIDE
            for number, side in enumerate((across, -across))
        ]
    else:
        for side in (across, -across):
            middles.append(line[0] + side * (corner_px + LABEL_GAP_PX + half_across))
    return [QRectF(QPointF(*(middle - 0.5 * size)), QSizeF(*size)) for middle in middles]


def _covered(rect: QRectF, other: QRectF) -> float:
    """The share of ``rect`` that ``other`` covers, 0 to 1."""
    both = rect.intersected(other)
    if both.isEmpty() or rect.isEmpty():
        return 0.0
    return both.width() * both.height() / (rect.width() * rect.height())
