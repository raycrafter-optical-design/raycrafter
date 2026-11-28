"""The side view's mark on the aperture stop: a small "stop" tag above the element."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF

from raycrafter import palette
from raycrafter.core.stop import stop_index
from raycrafter.gui.tag_labels import TAG_TRIM_PX, TagLabel

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

STOP_TAG_GAP_PX = 2  # between the top of the element and the tag


class StopMarker:
    """The tag over the stop; hidden when there is none, or while the element's own name tag,
    which says it is the stop, is shown over it.

    Parameters
    ----------
    view : SideView
        The side view: its model, plot and element sizes are used.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.tag = TagLabel("stop", palette.STOP, anchor=(0.5, 1))
        self.tag.setZValue(90)  # below the name tag
        # A child of the plot item, as the name tag is, so a tall lens does not cut it off.
        self.tag.setParentItem(view.getPlotItem())
        self.tag.hide()

    def update(self) -> None:
        """Put the tag above the stop, in screen pixels."""
        view = self.view
        elements = view.model.state.elements
        index = stop_index(view.model.state)
        name_is_over_it = view.name_tag.isVisible() and view.hovered_index == index
        if index is None or name_is_over_it or index >= len(view.element_graphics):
            self.tag.hide()
            return
        element = elements[index]
        plot_item = view.getPlotItem()
        top = plot_item.mapFromScene(
            plot_item.vb.mapViewToScene(
                QPointF(0.5 * (element.z + element.back_z), view.drawn_half_height_mm(index))
            )
        )
        height = self.tag.boundingRect().height()
        bottom = max(top.y() - STOP_TAG_GAP_PX + TAG_TRIM_PX, height - TAG_TRIM_PX + 2.0)
        self.tag.setPos(top.x(), bottom)
        self.tag.show()
