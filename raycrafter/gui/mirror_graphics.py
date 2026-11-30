"""The scan mirror on the side view: its cross-section at rest, and faintly as it is turned
for the outermost beams (``plot_geometry.scan_mirror_outlines``)."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QPolygonF
from PyQt6.QtWidgets import QGraphicsPolygonItem

from raycrafter import palette
from raycrafter.core.plot_geometry import scan_mirror_outlines
from raycrafter.core.state import OpticalState

MIRROR_Z_VALUE = -0.5  # under the rays, so that where each starts on a face is seen
LINE_WIDTH_PX = 1.6


class MirrorGraphics:
    """Draws the scan mirror, if there is one.

    Parameters
    ----------
    plot_item : pyqtgraph.PlotItem
        The side view's plot.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item
        self.shapes: list[QGraphicsPolygonItem] = []

    def update(self, state: OpticalState) -> None:
        """Draw the mirror as the bench has it. Cheap enough for every redraw."""
        outlines = scan_mirror_outlines(state)
        while len(self.shapes) < len(outlines):
            shape = QGraphicsPolygonItem()
            shape.setZValue(MIRROR_Z_VALUE)
            self.plot_item.addItem(shape, ignoreBounds=True)
            self.shapes.append(shape)
        for shape, outline in zip(self.shapes, outlines):
            z, y, faint = outline
            shape.setPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(z, y)]))
            colour = QColor(palette.MIRROR)
            if faint:
                colour.setAlphaF(palette.FAINT_MIRROR_ALPHA)
            shape.setPen(pg.mkPen(colour, width=LINE_WIDTH_PX))  # a cosmetic pen
            shape.setBrush(pg.mkBrush(None) if faint else pg.mkBrush(colour))
            shape.show()
        for shape in self.shapes[len(outlines) :]:
            shape.hide()
