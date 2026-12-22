"""The immersion media on the side view (#186): a wash of colour in every filled gap.

Each filled gap is washed in its medium's colour (``element_drawing.medium_regions``), from the
face of the element in front to the face of the element behind, following their curves, and a
little past the source or image plane. The wash lies behind the lenses and rays.

The gaps can be picked here too:

- while the Immersion tool is active (``start_picking``), the gap under the pointer is shown
  in the colour of the medium about to fill it, and a click in it emits ``gap_clicked``;
- with Move, a click in a filled gap selects it (``medium_selected``), outlined, so that the
  context bar can show and change its medium.

Gaps joined across an open aperture hold one medium (``media.joined_gaps``), so they are
outlined together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QObject, QPointF, Qt, pyqtSignal
from PyQt6.QtWidgets import QGraphicsPathItem

from raycrafter import palette
from raycrafter.core.element_drawing import (
    gap_outline,
    medium_colour,
    medium_regions,
    principal_plane_half_height_mm,
)
from raycrafter.core.gaps import gap_index_at
from raycrafter.core.media import joined_gaps
from raycrafter.core.state import OpticalState
from raycrafter.gui.style import colour_with_alpha

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

MEDIUM_Z_VALUE = -8  # above the grid (-10), below the gap dimension lines (-5) and the lenses
OUTLINE_Z_VALUE = 2  # the outline of the picked gap: above the rays, below the tags
PREVIEW_ALPHA = 45  # the wash of a gap about to be filled
OUTLINE_WIDTH_PX = 2.0


def _path(outline_z: np.ndarray, outline_y: np.ndarray):
    return pg.arrayToQPath(outline_z, outline_y, connect="all")


class MediumGraphics(QObject):
    """The media's washes, and the picked gap's outline, on the side view.

    Signals
    -------
    gap_clicked(int)
        With the Immersion tool, a click in a gap (its index; ``SOURCE_GAP_INDEX`` for the
        gap from the source plane).
    medium_selected(object)
        With Move, a filled gap was clicked (its index), or the selection was cleared (None).
    """

    gap_clicked = pyqtSignal(int)
    medium_selected = pyqtSignal(object)

    def __init__(self, side_view: SideView) -> None:
        super().__init__()
        self.side_view = side_view
        self.plot_item = side_view.getPlotItem()
        self.washes: list[QGraphicsPathItem] = []  # one per filled gap, reused
        self.preview = self._new_path_item(MEDIUM_Z_VALUE + 1)
        self.outline = pg.PlotCurveItem(connect="finite")
        self.outline.setZValue(OUTLINE_Z_VALUE)
        self.plot_item.addItem(self.outline)
        self.picking_medium: str | None = None  # set while the Immersion tool is active
        self.hovered_gap: int | None = None  # with the Immersion tool, the gap under the pointer
        self.selected_gap: int | None = None  # with Move, the filled gap last clicked

    def _new_path_item(self, z_value: float) -> QGraphicsPathItem:
        item = QGraphicsPathItem()
        item.setPen(pg.mkPen(None))
        item.setZValue(z_value)
        self.plot_item.addItem(item)
        return item

    @property
    def state(self) -> OpticalState:
        """The design as the side view draws it (its x-z section seen from above, #449)."""
        return self.side_view.drawn_state

    # ------------------------------------------------------------------ drawing

    def update(self) -> None:
        """Redraw the washes and the outline from the model (after any change)."""
        regions = medium_regions(self.state)
        while len(self.washes) < len(regions):
            self.washes.append(self._new_path_item(MEDIUM_Z_VALUE))
        for wash, region in zip(self.washes, regions):
            wash.setPath(_path(region.z, region.y))
            wash.setBrush(pg.mkBrush(colour_with_alpha(region.colour, palette.MEDIUM_ALPHA)))
            wash.show()
        for wash in self.washes[len(regions) :]:
            wash.hide()
        if self.selected_gap is not None and not self._is_filled(self.selected_gap):
            self.set_selected_gap(None)  # emptied, or its element is gone
        self._draw_outline()

    def _is_filled(self, gap_index: int) -> bool:
        elements = self.state.elements
        return -1 <= gap_index < len(elements) and self.state.medium_behind(gap_index) != "air"

    def _draw_outline(self) -> None:
        """Outline the gap about to be filled, or the selected one, with those joined to it."""
        if self.picking_medium is not None and self.hovered_gap is not None:
            gap_index, colour = self.hovered_gap, medium_colour(self.picking_medium)
        elif self.selected_gap is not None:
            gap_index, colour = self.selected_gap, palette.ACCENT
        else:
            self.outline.setData([], [])
            self.preview.hide()
            return
        outlines = [gap_outline(self.state, index) for index in joined_gaps(self.state, gap_index)]
        joined_z = np.concatenate([np.append(z, np.nan) for z, _ in outlines])
        joined_y = np.concatenate([np.append(y, np.nan) for _, y in outlines])
        self.outline.setData(joined_z, joined_y)
        self.outline.setPen(pg.mkPen(colour, width=OUTLINE_WIDTH_PX, style=Qt.PenStyle.DashLine))
        if self.picking_medium is not None and self.picking_medium != "air":
            self.preview.setPath(pg.arrayToQPath(joined_z, joined_y, connect="finite"))
            self.preview.setBrush(pg.mkBrush(colour_with_alpha(colour, PREVIEW_ALPHA)))
            self.preview.show()
        else:
            self.preview.hide()

    # ------------------------------------------------------------------ picking

    def start_picking(self, medium: str) -> None:
        """The Immersion tool: show where ``medium`` would go; a click fills that gap."""
        self.set_selected_gap(None)
        self.picking_medium = medium
        self._draw_outline()

    def stop_picking(self) -> None:
        """The Immersion tool has ended."""
        self.picking_medium = self.hovered_gap = None
        self._draw_outline()

    def gap_at(self, view_point: QPointF) -> int | None:
        """The gap under a point of the plot (mm), or None (inside an element, or off the
        drawn height of the media)."""
        if not self.state.elements or self.side_view.element_index_at(view_point) is not None:
            return None
        if abs(view_point.y()) > principal_plane_half_height_mm(self.state):  # as drawn
            return None
        gap_index = gap_index_at(self.state, view_point.x())
        if gap_index is None:
            return None
        # Only where a medium would be drawn: not far beyond the source or image plane.
        outline_z = gap_outline(self.state, gap_index, point_count=3)[0]
        return gap_index if outline_z.min() <= view_point.x() <= outline_z.max() else None

    def on_hover(self, view_point: QPointF) -> bool:
        """With the Immersion tool, outline the gap under the pointer; True if there is one."""
        if self.picking_medium is None:
            return False
        gap_index = self.gap_at(view_point)
        if gap_index != self.hovered_gap:
            self.hovered_gap = gap_index
            self._draw_outline()
        return gap_index is not None

    def fill_at(self, view_point: QPointF) -> None:
        """The Immersion tool's click: emit ``gap_clicked`` for the gap there, if any."""
        gap_index = self.gap_at(view_point)
        if gap_index is not None:
            self.gap_clicked.emit(gap_index)

    def select_at(self, view_point: QPointF | None) -> None:
        """Move's click: select the filled gap there; anywhere else (None: on an element or
        the detector) clears the selection."""
        gap_index = None if view_point is None else self.gap_at(view_point)
        self.set_selected_gap(
            gap_index if gap_index is not None and self._is_filled(gap_index) else None
        )

    def set_selected_gap(self, gap_index: int | None) -> None:
        """Select a filled gap (None: none) and emit ``medium_selected`` if that changed."""
        if gap_index == self.selected_gap:
            return
        self.selected_gap = gap_index
        self._draw_outline()
        self.medium_selected.emit(gap_index)
