"""How the side view shows a return pass (#588): a wash with a caption behind the elements the light
meets again on its way back.

The path is drawn unfolded, so the way back is behind the mirror, though in space the light goes back
through the same parts. The return elements themselves are drawn dashed (``SideView``), and are
darkened, selected and dragged together with the part each of them is.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtWidgets import QGraphicsRectItem

from raycrafter import palette
from raycrafter.core.return_pass import layout
from raycrafter.gui.style import colour_with_alpha, scaled_font

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

WASH_ALPHA = 70
WASH_Z_VALUE = -20  # behind the gap dimensions, the rays and the elements
CAPTION = "way back, through the same parts"
SHORT_CAPTION = "way back"
CAPTION_FONT_SCALE = 0.9
CAPTION_DROP_PX = 20  # below the row of the planes' captions


class WayBackMark:
    """The wash and the caption of the way back; nothing for a design without a return pass.

    Parameters
    ----------
    view : SideView
        The side view: its model and plot are used.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        plot_item = view.getPlotItem()
        self.wash = QGraphicsRectItem()
        self.wash.setPen(pg.mkPen(None))
        self.wash.setBrush(pg.mkBrush(colour_with_alpha(palette.WAY_BACK, WASH_ALPHA)))
        self.wash.setZValue(WASH_Z_VALUE)
        self.caption = pg.TextItem(CAPTION, color=palette.TEXT_MUTED, anchor=(0.5, 0))
        font = scaled_font(self.caption.textItem.font(), CAPTION_FONT_SCALE)
        font.setItalic(True)
        self.caption.setFont(font)
        self.caption.setZValue(WASH_Z_VALUE + 1)
        for item in (self.wash, self.caption):
            plot_item.addItem(item, ignoreBounds=True)
            item.hide()

    def update(self) -> None:
        """Put the wash from the mirror to the end of the last return element, over the height of the
        view, and the caption at its top; the caption is cut short, or left out, to fit."""
        state = self.view.model.state
        places = layout(state)
        for item in (self.wash, self.caption):
            item.setVisible(places is not None)
        if places is None:
            return
        start_z = state.elements[places.mirror].z
        end_z = state.elements[places.last].back_z
        view_box = self.view.getPlotItem().vb
        (view_start, view_end), (bottom, top) = view_box.viewRange()
        self.wash.setRect(start_z, bottom, end_z - start_z, top - bottom)

        shown_start, shown_end = max(start_z, view_start), min(end_z, view_end)
        mm_per_px_z, mm_per_px_y = view_box.viewPixelSize()
        room_px = (shown_end - shown_start) / mm_per_px_z
        for text in (CAPTION, SHORT_CAPTION):
            if self.caption.toPlainText() != text:
                self.caption.setText(text)
            if self.caption.boundingRect().width() <= room_px:
                break
        else:
            self.caption.hide()
        self.caption.setPos(0.5 * (shown_start + shown_end), top - CAPTION_DROP_PX * mm_per_px_y)
