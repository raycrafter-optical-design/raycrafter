"""The scanning mirrors on the side view: their faces turned to the ends of their scans, faintly
(``element_drawing.mirror_swing_outlines_mm``; their faces at rest are drawn as any fold
mirror's, by ``lens_shapes``)."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QPolygonF
from PyQt6.QtWidgets import QGraphicsPolygonItem

from raycrafter import palette
from raycrafter.core.element_drawing import mirror_swing_outlines_mm
from raycrafter.core.scanners import scanning_mirrors
from raycrafter.core.state import OpticalState

MIRROR_Z_VALUE = -0.5  # under the rays, so that where each starts on a face is seen
LINE_WIDTH_PX = 1.6


class MirrorGraphics:
    """Draws the swing of scanning mirrors, if there are any.

    Parameters
    ----------
    plot_item : pyqtgraph.PlotItem
        The side view's plot.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item
        self.shapes: list[QGraphicsPolygonItem] = []

    def update(self, state: OpticalState) -> None:
        """Draw the mirrors as the bench has them. Cheap enough for every redraw."""
        # Each outline: z, y and its colour; all are faint.
        outlines = []
        for mirror in scanning_mirrors(state):
            mirror_colour = palette.FOLD_MIRROR if mirror.assembly_id is None else palette.ASSEMBLY
            outlines += [(z, y, mirror_colour) for z, y in mirror_swing_outlines_mm(mirror)]
        while len(self.shapes) < len(outlines):
            shape = QGraphicsPolygonItem()
            shape.setZValue(MIRROR_Z_VALUE)
            self.plot_item.addItem(shape, ignoreBounds=True)
            self.shapes.append(shape)
        for shape, (z, y, colour_name) in zip(self.shapes, outlines):
            shape.setPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(z, y)]))
            colour = QColor(colour_name)
            colour.setAlphaF(palette.FAINT_MIRROR_ALPHA)
            shape.setPen(pg.mkPen(colour, width=LINE_WIDTH_PX))  # a cosmetic pen
            shape.setBrush(pg.mkBrush(None))
            shape.show()
        for shape in self.shapes[len(outlines) :]:
            shape.hide()
