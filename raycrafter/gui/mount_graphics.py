"""Mounts on the side view: their walls, and hovering, selecting and dragging them.

``MountLayer`` draws every mount of the bench and says which the pointer is over. A mount is
held by its walls (and thin rings), not by the opening between them, so the lenses and rays
inside it stay within reach. It is kept apart from ``raycrafter.gui.side_view`` to keep that
file a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtGui import QPainter, QPainterPath

from raycrafter import palette
from raycrafter.core.mounts import front_z
from raycrafter.core.plot_geometry import mount_outline
from raycrafter.gui.lens_shapes import paraxial_grab_margin_mm
from raycrafter.gui.style import colour_with_alpha

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

MOUNT_Z_VALUE = 15  # above the elements' drag regions, so that a wall can be grabbed
FILL_ALPHA = 60  # opacity (0-255) of a wall
MARKED_FILL_ALPHA = 110  # under the pointer or selected


class MountItem(pg.GraphicsObject):
    """One mount's walls and rings, drawn in the plot's own coordinates (mm).

    Parameters
    ----------
    layer : MountLayer
        Told what the mouse does to this mount.
    index : int
        The mount's number in the design.
    """

    def __init__(self, layer: MountLayer, index: int) -> None:
        super().__init__()
        self.layer = layer
        self.index = index
        self.walls = QPainterPath()
        self.rings = QPainterPath()
        self.grab = QPainterPath()  # where the pointer holds it
        self.marked = False
        self.drag_offset_mm = 0.0  # from the pointer to the front face, while dragged
        self.drawn: object = None  # what was last drawn, to redraw only on a change
        self.setZValue(MOUNT_Z_VALUE)

    def draw(self, walls: list, rings: list, grab_margin_mm: float, marked: bool) -> None:
        """Take on the outline of ``plot_geometry.mount_outline``."""
        drawing = (walls, rings, grab_margin_mm, marked)
        if drawing == self.drawn:
            return
        self.drawn = drawing
        self.prepareGeometryChange()
        self.marked = marked
        self.walls, self.rings, self.grab = QPainterPath(), QPainterPath(), QPainterPath()
        for start, end, inner, outer in walls:
            for low in (inner, -outer):  # above the axis, and its mirror below
                wall = QRectF(start, low, end - start, outer - inner)
                self.walls.addRect(wall)
                self.grab.addRect(wall)
        for z_mm, inner, outer in rings:
            for low, high in ((inner, outer), (-outer, -inner)):
                self.rings.moveTo(z_mm, low)
                self.rings.lineTo(z_mm, high)
                self.grab.addRect(
                    QRectF(z_mm - grab_margin_mm, low, 2.0 * grab_margin_mm, high - low)
                )
        # Overlapping parts must not cancel each other out of the region.
        self.grab.setFillRule(Qt.FillRule.WindingFill)
        self.update()

    def boundingRect(self) -> QRectF:
        return self.grab.boundingRect()

    def shape(self) -> QPainterPath:
        return self.grab

    def paint(self, painter: QPainter | None, *_args) -> None:
        assert painter is not None
        colour = palette.MOUNT_SELECTED if self.marked else palette.MOUNT
        alpha = MARKED_FILL_ALPHA if self.marked else FILL_ALPHA
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, False)  # quick to paint
        painter.setPen(pg.mkPen(colour, width=1))
        painter.setBrush(pg.mkBrush(colour_with_alpha(colour, alpha)))
        painter.drawPath(self.walls)
        painter.setPen(pg.mkPen(colour, width=3))
        painter.drawPath(self.rings)

    # pyqtgraph calls these with its own event objects.

    def hoverEvent(self, event) -> None:
        if event.isExit() or self.layer.busy():
            self.layer.set_hovered(None)
        elif event.acceptDrags(Qt.MouseButton.LeftButton):
            event.acceptClicks(Qt.MouseButton.LeftButton)
            self.layer.set_hovered(self.index)

    def mouseClickEvent(self, event) -> None:
        if event.button() == Qt.MouseButton.LeftButton and not self.layer.busy():
            event.accept()
            self.layer.view.mount_clicked.emit(self.index)

    def mouseDragEvent(self, event) -> None:
        if event.button() != Qt.MouseButton.LeftButton or self.layer.busy():
            event.ignore()
            return
        event.accept()
        if event.isStart():
            start_z = front_z(self.layer.view.model.state, self.index)
            self.drag_offset_mm = start_z - event.buttonDownPos().x()
        self.layer.drag(self.index, event.pos().x() + self.drag_offset_mm, event.isFinish())


class MountLayer:
    """The mounts drawn on the side view.

    Parameters
    ----------
    view : SideView
        The side view: its model and plot are used, and its ``changed``, ``drag_finished``
        and ``mount_clicked`` signals emitted.

    Attributes
    ----------
    hovered_index, selected_index : int or None
        The mount under the pointer, and the one selected.
    dragging : bool
        True while the mouse holds a mount.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.plot_item = view.getPlotItem()
        self.items: list[MountItem] = []
        self.hovered_index: int | None = None
        self.selected_index: int | None = None
        self.dragging = False

    def busy(self) -> bool:
        """True while something is being placed: the mounts then leave the mouse alone."""
        return self.view.placement is not None or self.view.detector.placing

    def update(self) -> None:
        """Draw the bench's mounts where they are now."""
        state = self.view.model.state
        while len(self.items) < len(state.mounts):
            item = MountItem(self, len(self.items))
            self.plot_item.addItem(item, ignoreBounds=True)
            self.items.append(item)
        while len(self.items) > len(state.mounts):
            self.plot_item.removeItem(self.items.pop())
            self.hovered_index = None
        if not state.mounts:
            self.selected_index = None
            return
        grab_margin_mm = paraxial_grab_margin_mm(self.plot_item)
        for index, (mount, item) in enumerate(zip(state.mounts, self.items)):
            walls, rings = mount_outline(mount, front_z(state, index))
            marked = index in (self.hovered_index, self.selected_index)
            item.draw(walls, rings, grab_margin_mm, marked)

    def set_hovered(self, index: int | None) -> None:
        """Note which mount the pointer is over, and mark it."""
        if index != self.hovered_index:
            self.hovered_index = index
            self.update()

    def set_selected(self, index: int | None) -> None:
        """Mark a mount as selected (None: none)."""
        if index != self.selected_index:
            self.selected_index = index
            self.update()

    def drag(self, index: int, front_z_mm: float, finished: bool) -> None:
        """Move the held mount's front face; on release, say the drag has ended."""
        self.dragging = not finished
        self.selected_index = index
        self.view.model.move_mount(index, front_z_mm)
        self.update()
        self.view.changed.emit()
        if finished:
            self.view.drag_finished.emit()
