"""The side view's marks on the elements that have a role: a small "stop" tag over the
aperture stop, and a "back aperture" tag over the back aperture."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF

from raycrafter import palette
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.plot_geometry import back_aperture_tag_text
from raycrafter.core.stop import stop_index
from raycrafter.gui.tag_labels import TAG_TRIM_PX, TagLabel

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

TAG_GAP_PX = 2  # between the top of the element and the tag, and between two tags


class RoleMarkers:
    """The tags over the stop and the back aperture; one element may have both, stacked.

    A tag is hidden when no element has its role, or while the element's own name tag, which
    names its roles, is shown over it.

    Parameters
    ----------
    view : SideView
        The side view: its model, plot and element sizes are used.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.stop_tag = TagLabel("stop", palette.STOP, anchor=(0.5, 1))
        self.back_aperture_tag = TagLabel("back aperture", palette.BACK_APERTURE, anchor=(0.5, 1))
        for tag in (self.stop_tag, self.back_aperture_tag):
            tag.setZValue(90)  # below the name tag
            # A child of the plot item, as the name tag is, so a tall lens does not cut it off.
            tag.setParentItem(view.getPlotItem())
            tag.hide()

    def update(self) -> None:
        """Put each tag above its element, in screen pixels."""
        state = self.view.model.state
        stop = stop_index(state)
        self._place(self.stop_tag, stop, raise_px=0.0)
        back_aperture = back_aperture_index(state)
        above_stop = back_aperture is not None and back_aperture == stop
        raise_px = 0.0
        if above_stop:
            raise_px = self.stop_tag.boundingRect().height() - 2 * TAG_TRIM_PX + TAG_GAP_PX
        if back_aperture is not None:
            text = back_aperture_tag_text(state.elements[back_aperture])
            if text != self.back_aperture_tag.toPlainText():
                self.back_aperture_tag.setText(text)
        self._place(self.back_aperture_tag, back_aperture, raise_px)

    def _place(self, tag: TagLabel, index: int | None, raise_px: float) -> None:
        """Show ``tag`` over element ``index``, ``raise_px`` higher than usual; else hide it."""
        view = self.view
        name_is_over_it = view.name_tag.isVisible() and view.hovered_index == index
        if index is None or name_is_over_it or index >= len(view.element_graphics):
            tag.hide()
            return
        element = view.model.state.elements[index]
        plot_item = view.getPlotItem()
        top = plot_item.mapFromScene(
            plot_item.vb.mapViewToScene(
                QPointF(0.5 * (element.z + element.back_z), view.drawn_half_height_mm(index))
            )
        )
        height = tag.boundingRect().height()
        lowest = height - TAG_TRIM_PX + 2.0 + raise_px  # kept inside the top of the plot
        bottom = max(top.y() - TAG_GAP_PX + TAG_TRIM_PX - raise_px, lowest - raise_px)
        tag.setPos(top.x(), bottom)
        tag.show()
