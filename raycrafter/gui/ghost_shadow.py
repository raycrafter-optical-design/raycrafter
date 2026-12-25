"""A soft shadow under the ghost of elements being placed (``lens_shapes.Placement``).

It is the ghost's silhouette, blurred and set a few pixels down and to the right, so that the
ghost seems to hover above the bench until a click puts it down; the light comes from the upper
left, as for the tool palette's shadow (``palette_frame``).

The blur is done in screen pixels: Qt's blur effect works in the item's own units, here
millimetres, which are scaled differently across and along the axis.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QColor, QImage, QPainter, QPainterPath, QPen
from PyQt6.QtWidgets import QGraphicsPathItem

from raycrafter import palette

if TYPE_CHECKING:  # lens_shapes imports this module
    from raycrafter.gui.lens_shapes import ElementShape

SHADOW_OFFSET_PX = (5.0, 6.0)  # right and down, on the screen
SHADOW_OPACITY = 0.2
SHADOW_LINE_PX = 4.0  # an outline alone (an aperture's blades, a paraxial lens) casts this wide
GHOST_LINE_PX = 2.0  # the ghost's own outline, cut out of the shadow with its inside
BLUR_STEP_PX = 4  # the silhouette is shrunk this many times and enlarged again, to blur it
MARGIN_PX = 3 * BLUR_STEP_PX  # room round the silhouette for the blur


class _BlurredSilhouette(QGraphicsPathItem):
    """A soft, faint shadow, blurred on the screen: of the areas in its path (filled), and of
    the lines in ``lines`` (stroked only: filling an open outline would cancel parts of the
    areas, as their windings can differ)."""

    margin_mm = (0.0, 0.0)  # MARGIN_PX in the plot's units, set by GhostShadow.follow

    def __init__(self) -> None:
        super().__init__()
        self.lines = QPainterPath()

    def boundingRect(self) -> QRectF:  # noqa: N802  (Qt's name)
        """The areas' and lines' bounds and the room the blur spreads into."""
        margin_z, margin_y = self.margin_mm
        bounds = super().boundingRect().united(self.lines.boundingRect())
        return bounds.adjusted(-margin_z, -margin_y, margin_z, margin_y)

    def _draw_silhouette(self, painter: QPainter, areas, lines, line_px: float) -> None:
        """Fill the areas and stroke the lines, in the colour of ink."""
        ink = QColor(palette.TEXT)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(ink)
        painter.drawPath(areas)
        painter.setPen(QPen(ink, line_px))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawPath(lines)

    def paint(self, painter: QPainter, option, widget=None) -> None:
        """Draw the silhouette into a small picture in screen pixels, blur it by shrinking it
        and enlarging it again, cut the ghost's own area out of it, and lay it down faintly."""
        areas = painter.transform().map(self.path())
        lines = painter.transform().map(self.lines)
        on_screen = areas.boundingRect().united(lines.boundingRect())
        # Only as much as shows, with room for the blur: zoomed in, a lens can be 100 000 px high.
        room = (-MARGIN_PX, -MARGIN_PX, MARGIN_PX, MARGIN_PX)
        shown = QRectF(painter.viewport()).adjusted(*room)
        area = (on_screen.adjusted(*room) & shown).toAlignedRect()
        if area.width() < BLUR_STEP_PX or area.height() < BLUR_STEP_PX:
            return
        sharp = QImage(area.size(), QImage.Format.Format_ARGB32_Premultiplied)
        sharp.fill(Qt.GlobalColor.transparent)
        sketch = QPainter(sharp)
        sketch.setRenderHint(QPainter.RenderHint.Antialiasing)
        sketch.translate(-area.left(), -area.top())
        self._draw_silhouette(sketch, areas, lines, SHADOW_LINE_PX)
        sketch.end()
        smooth = Qt.TransformationMode.SmoothTransformation
        small = sharp.scaled(
            area.width() // BLUR_STEP_PX,
            area.height() // BLUR_STEP_PX,
            Qt.AspectRatioMode.IgnoreAspectRatio,
            smooth,
        )
        blurred = small.scaled(area.size(), Qt.AspectRatioMode.IgnoreAspectRatio, smooth)
        # Cut out the ghost itself (where it is, without the offset): its glass is see-through,
        # and a shadow showing through it made it look dark.
        cutter = QPainter(blurred)
        cutter.setRenderHint(QPainter.RenderHint.Antialiasing)
        cutter.setCompositionMode(QPainter.CompositionMode.CompositionMode_DestinationOut)
        cutter.translate(-area.left() - SHADOW_OFFSET_PX[0], -area.top() - SHADOW_OFFSET_PX[1])
        self._draw_silhouette(cutter, areas, lines, GHOST_LINE_PX)
        cutter.end()
        painter.save()
        painter.resetTransform()
        painter.setOpacity(SHADOW_OPACITY)
        painter.drawImage(area.topLeft(), blurred)
        painter.restore()


class GhostShadow:
    """The shadow of a ghost: one item on the plot, under the ghost.

    Parameters
    ----------
    plot_item : pg.PlotItem
        The side view's plot.
    z_value : float
        Its stacking order: just under the ghost's.
    """

    def __init__(self, plot_item: pg.PlotItem, z_value: float) -> None:
        self.plot_item = plot_item
        self.item = _BlurredSilhouette()
        self.item.setZValue(z_value)
        self.item.setVisible(False)
        plot_item.addItem(self.item)

    def follow(self, ghosts: list[ElementShape]) -> None:
        """Take the shape of the ghosts as they are now drawn, offset by ``SHADOW_OFFSET_PX``."""
        areas = QPainterPath()
        areas.setFillRule(Qt.FillRule.WindingFill)  # the glass bodies, whichever way round
        lines = QPainterPath()
        for ghost in ghosts:
            fill = getattr(ghost, "fill", None)  # a lens's glass or a cube's metal
            if fill is not None:
                areas.addPath(fill.path())
            lines.addPath(ghost.outline.getPath())
        mm_per_pixel_z, mm_per_pixel_y = self.plot_item.vb.viewPixelSize()
        self.item.prepareGeometryChange()  # its bounds include the margin set here
        self.item.margin_mm = (MARGIN_PX * mm_per_pixel_z, MARGIN_PX * mm_per_pixel_y)
        self.item.lines = lines
        self.item.setPath(areas)
        # The plot's y runs up the screen, so down is negative y.
        self.item.setPos(
            SHADOW_OFFSET_PX[0] * mm_per_pixel_z, -SHADOW_OFFSET_PX[1] * mm_per_pixel_y
        )

    def set_visible(self, visible: bool) -> None:
        """Show or hide the shadow, with its ghost."""
        self.item.setVisible(visible)

    def remove(self) -> None:
        """Take the shadow off the plot."""
        self.plot_item.removeItem(self.item)
