"""The side view's marks on the elements that have a role: a small "stop" tag over the
aperture stop, and a "back aperture" tag over the back aperture.

A tag over a tall element sits at the top of the plot, where the planes' captions ("source",
"image", "evaluation") are; where it would cover one, it goes just below it instead.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF

from raycrafter import palette
from raycrafter.core.back_aperture import back_aperture_index
from raycrafter.core.element_drawing import back_aperture_tag_text
from raycrafter.core.stop import stop_index
from raycrafter.gui.tag_labels import TAG_TRIM_PX, PlaneLabel, TagLabel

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
        # Clear of the planes' captions; two stacked tags move together.
        groups = (
            [[self.stop_tag, self.back_aperture_tag]]
            if above_stop
            else [
                [self.stop_tag],
                [self.back_aperture_tag],
            ]
        )
        for group in groups:
            shown = [tag for tag in group if tag.isVisible()]
            push_px = max((self._overlap_px(tag) for tag in shown), default=0.0)
            for tag in shown:
                tag.setPos(tag.pos().x(), tag.pos().y() + push_px)

    def _overlap_px(self, tag: TagLabel) -> float:
        """How far ``tag`` must go down to clear every plane's caption it covers (0 if none)."""
        plot_item = self.view.getPlotItem()
        box = tag.mapRectToParent(tag.boundingRect()).adjusted(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)
        push_px = 0.0
        for caption in plot_item.vb.childGroup.childItems():  # what the plot holds
            if not (isinstance(caption, PlaneLabel) and caption.isVisible()):
                continue
            caption_box = plot_item.mapRectFromScene(caption.sceneBoundingRect())
            caption_box.adjust(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)
            if box.intersects(caption_box):
                push_px = max(push_px, caption_box.bottom() - box.top() + TAG_GAP_PX)
        return push_px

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
