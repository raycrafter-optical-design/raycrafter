"""What says which thing is which on the folded side view (#588): the hatching on the back of
each mirror, and tags at the image plane and at the mirror that sends the light back.

``MirrorBack`` hatches the side of a mirror's face that the light does not meet, so that the
face cannot be taken for a plane. ``FoldedTags`` puts each tag beside its line, in screen
pixels, where it stays inside the plot and covers no lens, mirror, other tag or button.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QLineF, QPoint, QPointF, QRectF, QSizeF, Qt
from PyQt6.QtGui import QPainter, QPen
from PyQt6.QtWidgets import QPushButton

from raycrafter import palette
from raycrafter.core.folded_drawing import FoldedDrawing, Polyline
from raycrafter.gui.lens_shapes import MIRROR_LINE_WIDTH_PX
from raycrafter.gui.style import colour_with_alpha
from raycrafter.gui.tag_labels import TAG_TRIM_PX, TagLabel

IMAGE_TAG_FALLBACK = "image"
RETURN_MIRROR_TAG = "return mirror"

# The hatching of a mirror's back, in screen pixels.
HATCH_SPACING_PX = 6.0
HATCH_DEPTH_PX = 6.0  # how far the strokes reach behind the face's line
HATCH_WIDTH_PX = 1.2

# Placing the tags.
TAG_GAP_PX = 3.0  # between a tag and the line it names
SAMPLE_PX = 4.0  # a line is taken as points this far apart
MAXIMUM_SAMPLES = 500  # of one segment: more than a screen is long
LINE_ROOM_PX = 2.0  # half the width kept clear about a thin line
ANCHOR_FRACTIONS = (1.0, 0.0, 0.75, 0.25, 0.5)  # along a line: its ends first
# What covering each costs: another tag or a button is worst, then an element, then light.
TAG_COST, ELEMENT_COST, LIGHT_COST = 1000.0, 10.0, 0.01


class MirrorBack(pg.GraphicsObject):
    """Short slanted strokes on the back of a mirror's face, the same size at any zoom.

    Parameters
    ----------
    line : Polyline
        The face as drawn (mm); a NaN point leaves a gap (the mirror's central hole).
    back : tuple of float
        The unit direction (horizontal, vertical) from the face to its back.
    colour : str
        The mirror's colour.
    """

    def __init__(self, line: Polyline, back: tuple[float, float], colour: str) -> None:
        super().__init__()
        self.line = np.column_stack(line)
        self.back = np.array(back, dtype=float)
        self.colour = colour

    def boundingRect(self) -> QRectF:
        """The face, with room for the strokes at the present zoom."""
        points = self.line[np.isfinite(self.line).all(axis=1)]
        view_box = self.getViewBox()
        if view_box is None or not len(points):
            return QRectF()
        px_h, px_v = view_box.viewPixelSize()
        margin = 2.0 * (HATCH_DEPTH_PX + MIRROR_LINE_WIDTH_PX) * max(px_h, px_v)
        low, high = points.min(axis=0) - margin, points.max(axis=0) + margin
        return QRectF(QPointF(*low), QPointF(*high))

    def viewTransformChanged(self) -> None:
        """A zoom changes how far the strokes reach in mm."""
        self.prepareGeometryChange()
        self.update()

    def strokes(self, to_pixels) -> list[QLineF]:
        """The strokes in pixels; ``to_pixels`` maps a point of the drawing (a ``QPointF``)."""
        origin = to_pixels(QPointF(0.0, 0.0))
        behind = to_pixels(QPointF(*self.back)) - origin
        behind = np.array([behind.x(), behind.y()])
        behind /= np.linalg.norm(behind)
        across = np.array([-behind[1], behind[0]])
        points = [to_pixels(QPointF(*p)) if np.isfinite(p).all() else None for p in self.line]
        segments = [
            (np.array([a.x(), a.y()]), np.array([b.x(), b.y()]))
            for a, b in zip(points, points[1:])
            if a is not None and b is not None
        ]
        if not segments:
            return []
        reach = [float(end @ across) for segment in segments for end in segment]
        low, high = min(reach), max(reach)
        count = max(int((high - low) // HATCH_SPACING_PX), 2)
        lines = []
        for position in low + (np.arange(count) + 0.5) * (high - low) / count:
            # The point of the face at this position that is furthest back.
            found = []
            for start, end in segments:
                from_start, to_end = position - start @ across, end @ across - position
                if from_start * to_end < 0.0 or end @ across == start @ across:
                    continue
                found.append(start + (end - start) * from_start / (from_start + to_end))
            if not found:  # in the mirror's hole
                continue
            foot = max(found, key=lambda point: float(point @ behind))
            foot = foot + behind * 0.5 * MIRROR_LINE_WIDTH_PX
            tip = foot + (behind + across) * HATCH_DEPTH_PX
            lines.append(QLineF(QPointF(*foot), QPointF(*tip)))
        return lines

    def paint(self, painter: QPainter, *_args) -> None:
        """Draw the strokes in device pixels."""
        transform = painter.transform()
        painter.save()
        painter.resetTransform()
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setPen(QPen(colour_with_alpha(self.colour, 255), HATCH_WIDTH_PX))
        painter.drawLines(self.strokes(transform.map))
        painter.restore()


@dataclass
class _Tagged:
    """A tag and the line it names."""

    tag: TagLabel
    line: Polyline


class FoldedTags:
    """The tags of the folded side view.

    Parameters
    ----------
    view : FoldedSideView
        The view they are on. The buttons that lie over it (``view_buttons``) are kept clear.
    """

    def __init__(self, view: pg.PlotWidget) -> None:
        self.view = view
        self.plot_item = view.getPlotItem()
        self.image_tag = self._tag(IMAGE_TAG_FALLBACK, palette.IMAGE)
        self.mirror_tag = self._tag(RETURN_MIRROR_TAG, palette.FOLD_MIRROR)
        self.tagged: list[_Tagged] = []
        self.drawing: FoldedDrawing | None = None
        self.plot_item.vb.sigRangeChanged.connect(self.place)
        self.plot_item.vb.sigResized.connect(self.place)

    def _tag(self, text: str, colour: str) -> TagLabel:
        """A hidden tag, placed by its top-left corner in the plot item's pixels."""
        tag = TagLabel(text, colour, anchor=(0, 0))
        tag.setZValue(90)
        tag.setParentItem(self.plot_item)  # not the view box, which would clip it
        tag.hide()
        return tag

    @property
    def tags(self) -> list[TagLabel]:
        """Every tag, shown or not."""
        return [self.image_tag, self.mirror_tag]

    def show(self, drawing: FoldedDrawing, image_text: str, mirror_colour: str) -> None:
        """Tag a drawing: the image plane, and the mirror that sends the light back if any."""
        self.drawing = drawing
        self.tagged = []
        if drawing.image is not None:
            self.image_tag.setText(image_text)
            self.tagged.append(_Tagged(self.image_tag, drawing.image))
        for element in drawing.elements:
            if element.index == drawing.return_mirror and element.lines:
                self.mirror_tag.box_colour.setNamedColor(mirror_colour)
                self.tagged.append(_Tagged(self.mirror_tag, element.lines[0]))
        self.place()

    def clear(self) -> None:
        """No drawing, no tags."""
        self.drawing = None
        self.tagged = []
        for tag in self.tags:
            tag.hide()

    # ------------------------------------------------------------------------- placing

    def place(self, *_args) -> None:
        """Put each tag beside its line, where it covers least, inside the plot's data area."""
        for tag in self.tags:
            tag.hide()
        if self.drawing is None:
            return
        area = self.plot_item.vb.geometry()
        elements, light = self._obstacles(self.drawing)
        taken = self.button_rects()
        for tagged in self.tagged:
            samples = self._samples(tagged.line)
            samples = samples[
                [area.contains(QPointF(x, y)) for x, y in samples] if len(samples) else []
            ]
            if not len(samples):  # zoomed in on something else
                continue
            box = tagged.tag.boundingRect().adjusted(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)
            best = min(
                (
                    self._inside(candidate, area)
                    for candidate in self._candidates(samples, box.width(), box.height())
                ),
                key=lambda rect: _cost(rect, taken, elements, light),
            )
            taken.append(best)
            tagged.tag.setPos(best.left(), best.top() - TAG_TRIM_PX)
            tagged.tag.show()

    def button_rects(self) -> list[QRectF]:
        """The buttons that lie over the view, in the plot item's pixels."""
        holder = self.view.parentWidget()
        if holder is None:
            return []
        rects = []
        for button in holder.findChildren(
            QPushButton, options=Qt.FindChildOption.FindDirectChildrenOnly
        ):
            if not button.isVisible():
                continue
            corner = self.view.mapFromGlobal(button.mapToGlobal(QPoint(0, 0)))
            scene = self.view.mapToScene(corner)
            rects.append(QRectF(self.plot_item.mapFromScene(scene), QSizeF(button.size())))
        return rects

    def _samples(self, line: Polyline) -> np.ndarray:
        """Points along a line of the drawing, a few pixels apart, in the plot item's pixels."""
        view_box = self.plot_item.vb
        # The view's axes are straight, so two mapped points give the whole mapping.
        zero, one = (
            self.plot_item.mapFromScene(view_box.mapViewToScene(QPointF(v, v))) for v in (0.0, 1.0)
        )
        origin = np.array([zero.x(), zero.y()])
        pixels = origin + np.column_stack(line) * (np.array([one.x(), one.y()]) - origin)
        starts, ends = pixels[:-1], pixels[1:]
        lengths = np.hypot(*(ends - starts).T)
        drawn = np.isfinite(lengths)
        starts, ends, lengths = starts[drawn], ends[drawn], lengths[drawn]
        counts = np.minimum(lengths // SAMPLE_PX, MAXIMUM_SAMPLES).astype(int) + 1
        step = np.arange((counts + 1).sum()) - np.repeat(
            np.cumsum(counts + 1) - counts - 1, counts + 1
        )
        fraction = step / np.repeat(counts, counts + 1)
        starts, ends = np.repeat(starts, counts + 1, axis=0), np.repeat(ends, counts + 1, axis=0)
        return starts + (ends - starts) * fraction[:, None]

    def _obstacles(self, drawing: FoldedDrawing) -> tuple[np.ndarray, np.ndarray]:
        """What a tag should not cover: boxes (left, top, right, bottom) of the elements and
        planes, and points of the light."""
        boxes = [np.empty((0, 4))]

        def along(points: np.ndarray) -> None:
            """A small box about each point of a thin line."""
            boxes.append(np.hstack([points - LINE_ROOM_PX, points + LINE_ROOM_PX]))

        for element in drawing.elements:
            for body in element.bodies:  # glass: all of its box
                samples = self._samples(body)
                if len(samples):
                    boxes.append(np.concatenate([samples.min(axis=0), samples.max(axis=0)])[None])
            lines = [] if element.bodies else element.lines
            for line in lines:  # thin: along the line only, which may be slanted
                points = self._samples(line)
                along(points)
                if element.back is not None:  # the hatching too
                    along(points + np.array([element.back[0], -element.back[1]]) * HATCH_DEPTH_PX)
        for plane in [drawing.image, drawing.detector, *drawing.source]:
            if plane is not None:
                along(self._samples(plane))
        light = [self._samples(ray) for field_rays in drawing.rays for ray in field_rays]
        return np.concatenate(boxes), np.concatenate(light) if light else np.empty((0, 2))

    @staticmethod
    def _candidates(samples: np.ndarray, width: float, height: float) -> list[QRectF]:
        """Where a tag of this size could stand: past either end of the line, then beside it."""
        centred = samples - samples.mean(axis=0)
        along = np.linalg.svd(centred, full_matrices=False)[2][0]
        if along[1] > 0:
            along = -along  # towards the top of the screen
        across = np.array([-along[1], along[0]])
        positions = centred @ along
        ordered = samples[np.argsort(positions)]

        def beside(anchor: np.ndarray, direction: np.ndarray, gap: float) -> QRectF:
            half = 0.5 * np.array([width, height])
            centre = anchor + direction * (np.abs(direction) @ half + gap)
            return QRectF(*(centre - half), width, height)

        clear = TAG_GAP_PX + HATCH_DEPTH_PX  # a mirror's hatching lies beside its line
        candidates = [
            beside(ordered[-1], along, TAG_GAP_PX),
            beside(ordered[0], -along, TAG_GAP_PX),
        ]
        for gap in (clear, clear + height):
            for fraction in ANCHOR_FRACTIONS:
                anchor = ordered[int(round(fraction * (len(ordered) - 1)))]
                candidates += [beside(anchor, side, gap) for side in (across, -across)]
        return candidates

    @staticmethod
    def _inside(rect: QRectF, area: QRectF) -> QRectF:
        """``rect`` moved, if need be, to lie within ``area``."""
        left = max(min(rect.left(), area.right() - rect.width()), area.left())
        top = max(min(rect.top(), area.bottom() - rect.height()), area.top())
        return QRectF(left, top, rect.width(), rect.height())


def _cost(rect: QRectF, taken: list[QRectF], boxes: np.ndarray, light: np.ndarray) -> float:
    """How bad it is to stand a tag at ``rect``: what it would cover, weighted."""
    left, top, right, bottom = rect.left(), rect.top(), rect.right(), rect.bottom()
    covered = (
        (boxes[:, 0] < right) & (boxes[:, 2] > left) & (boxes[:, 1] < bottom) & (boxes[:, 3] > top)
    )
    x, y = light.T
    lit = (x > left) & (x < right) & (y > top) & (y < bottom)
    return float(
        TAG_COST * sum(rect.intersects(other) for other in taken)
        + ELEMENT_COST * covered.sum()
        + LIGHT_COST * lit.sum()
    )
