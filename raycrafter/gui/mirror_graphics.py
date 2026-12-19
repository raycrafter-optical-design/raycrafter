"""The scanning mirrors on the side view: the scan mirror's cross-section at rest, and faintly
as it is turned for the outermost beams (``plot_geometry.scan_mirror_outlines``); and the
faces of the scanning mirrors part way along the path turned to the ends of their scans,
faintly (``plot_geometry.mirror_swing_outlines_mm``; their faces at rest are drawn as any fold
mirror's, by ``lens_shapes``)."""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor, QPolygonF
from PyQt6.QtWidgets import QGraphicsPolygonItem

from raycrafter import palette
from raycrafter.core.plot_geometry import mirror_swing_outlines_mm, scan_mirror_outlines
from raycrafter.core.scanners import scanning_mirrors
from raycrafter.core.state import OpticalState

MIRROR_Z_VALUE = -0.5  # under the rays, so that where each starts on a face is seen
LINE_WIDTH_PX = 1.6


class MirrorGraphics:
    """Draws the scan mirror and the swing of scanning mirrors, if there are any.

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
        # Each outline: z, y, its colour, and whether it is faint.
        outlines = [(z, y, palette.MIRROR, faint) for z, y, faint in scan_mirror_outlines(state)]
        for mirror in scanning_mirrors(state):
            mirror_colour = palette.FOLD_MIRROR if mirror.assembly_id is None else palette.ASSEMBLY
            outlines += [(z, y, mirror_colour, True) for z, y in mirror_swing_outlines_mm(mirror)]
        while len(self.shapes) < len(outlines):
            shape = QGraphicsPolygonItem()
            shape.setZValue(MIRROR_Z_VALUE)
            self.plot_item.addItem(shape, ignoreBounds=True)
            self.shapes.append(shape)
        for shape, (z, y, colour_name, faint) in zip(self.shapes, outlines):
            shape.setPolygon(QPolygonF([QPointF(float(a), float(b)) for a, b in zip(z, y)]))
            colour = QColor(colour_name)
            if faint:
                colour.setAlphaF(palette.FAINT_MIRROR_ALPHA)
            shape.setPen(pg.mkPen(colour, width=LINE_WIDTH_PX))  # a cosmetic pen
            shape.setBrush(pg.mkBrush(None) if faint else pg.mkBrush(colour))
            shape.show()
        for shape in self.shapes[len(outlines) :]:
            shape.hide()
