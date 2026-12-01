"""The side view's tag by each fold mirror, saying that the path is drawn straight past it."""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QColor

from raycrafter import palette
from raycrafter.core.plot_geometry import mirror_tag_text
from raycrafter.core.state import PlacedMirror
from raycrafter.gui.tag_labels import TAG_TRIM_PX, TagLabel

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

TAG_GAP_PX = 2  # between the top of the mirror and its tag


class FoldTags:
    """A small tag over each fold mirror, e.g. "fold, turns up".

    The side view is unfolded: the light path is drawn carrying straight on past a mirror,
    which the tag says. A tag is hidden while the mirror's own name tag is shown over it.

    Parameters
    ----------
    view : SideView
        The side view: its model, plot and element sizes are used.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.tags: list[TagLabel] = []

    def _tag_number(self, number: int) -> TagLabel:
        """The tag for the ``number``-th mirror, made when first needed."""
        while len(self.tags) <= number:
            tag = TagLabel("", palette.FOLD_MIRROR, anchor=(0.5, 1))
            tag.setZValue(85)  # below the role tags and the name tag
            # A child of the plot item, as the name tag is, so a tall mirror does not cut it off.
            tag.setParentItem(self.view.getPlotItem())
            tag.hide()
            self.tags.append(tag)
        return self.tags[number]

    def update(self) -> None:
        """Put a tag over each mirror, in screen pixels; hide those left over."""
        view = self.view
        elements = view.model.state.elements
        plot_item = view.getPlotItem()
        number = 0
        for index, element in enumerate(elements):
            if not isinstance(element, PlacedMirror) or index >= len(view.element_graphics):
                continue
            tag = self._tag_number(number)
            number += 1
            if view.name_tag.isVisible() and view.hovered_index == index:
                tag.hide()
                continue
            text = mirror_tag_text(element)
            if text != tag.toPlainText():
                tag.setText(text)
            tag.box_colour = _colour(view, index)
            top = plot_item.mapFromScene(
                plot_item.vb.mapViewToScene(QPointF(element.z, view.drawn_half_height_mm(index)))
            )
            height = tag.boundingRect().height()
            lowest = height - TAG_TRIM_PX + 2.0  # kept inside the top of the plot
            tag.setPos(top.x(), max(top.y() - TAG_GAP_PX + TAG_TRIM_PX, lowest))
            tag.show()
        for tag in self.tags[number:]:
            tag.hide()


def _colour(view: SideView, index: int) -> QColor:
    """The mirror's tag colour: its own ink, a shade darker than the face."""
    return QColor(view.element_colour(index)).darker(125)
