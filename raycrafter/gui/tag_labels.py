"""The side view's tags: white text on a rounded, coloured box.

``TagLabel`` is the look itself, used for the name of a hovered element. ``PlaneLabel`` is
the caption of a plane ("source", "object", "image"): it stays centred on its plane, but
stops at the edge of the plot, so it can always be read (unless the view is zoomed in on
something else: it then goes out of view with its plane). It rests faint and under the rays, so
that it hides none of them, and comes to the front while its plane is hovered (#537).
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QBrush, QColor, QPainter

from raycrafter import palette
from raycrafter.gui.style import scaled_font

TAG_TRIM_PX = 2  # a tag's box is this much tighter than its text item, top and bottom
TAG_CORNER_PX = 4  # corner radius of a tag's box
TAG_FONT_SCALE = 0.9  # tag text is this fraction of the default text size
PLANE_LABEL_TOP_GAP = 0.01  # gap above a plane's label, as a fraction of the y range
# The box of a plane's caption while its plane is not hovered; the text stays solid (#537).
PLANE_LABEL_RESTING_BOX_ALPHA = 0.6
PLANE_LABEL_HOVERED_Z = 40  # above the rays and lenses, below the role tags (90)


class TagLabel(pg.TextItem):
    """Pale text on a solid, rounded, coloured box.

    pyqtgraph's own TextItem fill is a sharp-cornered rectangle, so the box is drawn here.

    Parameters
    ----------
    text : str
        What the tag says.
    colour : str
        Colour of the box; change it later through ``box_colour``.
    anchor : tuple of float
        The point of the tag, as fractions of its size, that ``setPos`` places.
    """

    def __init__(self, text: str, colour: str, anchor: tuple[float, float]) -> None:
        super().__init__(text, color=palette.PAPER, anchor=anchor)
        self.box_colour = QColor(colour)
        self.setFont(scaled_font(self.textItem.font(), TAG_FONT_SCALE))

    def paint(self, painter, *args) -> None:
        """Let TextItem set the painter up (it draws no fill itself), then draw the box."""
        super().paint(painter, *args)
        box = self.textItem.mapToParent(self.textItem.boundingRect()).boundingRect()
        box.adjust(0, TAG_TRIM_PX, 0, -TAG_TRIM_PX)  # the text item has extra margin
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QBrush(self.box_colour))
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.drawRoundedRect(box, TAG_CORNER_PX, TAG_CORNER_PX)


class PlaneLabel(TagLabel):
    """The caption of a vertical plane, just inside the top of the plot.

    At rest its box is see-through (its text stays solid) and it is drawn just above its
    plane's line, which is under the rays, so the rays pass over it (#537). ``set_hovered``
    brings it to the front with a solid box. It is
    centred on its plane where there is room. Near the left or right edge it stays
    against the edge, and the plane slides beneath it. It follows changes of the axis ranges
    and of the plot's size by itself.

    Parameters
    ----------
    plot_item : pg.PlotItem
        The plot the label is added to.
    text : str
        What the label says.
    colour : str
        Colour of the box, that of the plane's line.
    line : pg.InfiniteLine
        The plane's line. The label rests just above it, so the line cannot cut across the text.
    """

    def __init__(
        self, plot_item: pg.PlotItem, text: str, colour: str, line: pg.InfiniteLine
    ) -> None:
        super().__init__(text, colour, anchor=(0, 0))  # placed by its top-left corner
        self.view_box = plot_item.vb
        self.line = line
        self.plane_z = 0.0
        self.resting_z = line.zValue() + 0.1
        self.hovered = False
        self.held_at_edge = True  # False: out of view with its plane (while zoomed in, #303)
        self.plane_colour = QColor(colour)
        self.setZValue(self.resting_z)
        self.box_colour = self._box_colour()
        plot_item.addItem(self, ignoreBounds=True)
        self.view_box.sigResized.connect(self.place)
        self.view_box.sigRangeChanged.connect(self.place)
        self.place()

    def set_plane_z(self, plane_z: float) -> None:
        """Move the label with its plane, at ``plane_z`` (mm)."""
        self.plane_z = plane_z
        self.place()

    def set_hovered(self, hovered: bool) -> None:
        """Bring the label to the front with a solid box while its plane is hovered, and let it
        rest under the rays with a see-through box otherwise."""
        if hovered == self.hovered:
            return
        self.hovered = hovered
        self.setZValue(PLANE_LABEL_HOVERED_Z if hovered else self.resting_z)
        self.box_colour = self._box_colour()
        self.update()

    def _box_colour(self) -> QColor:
        """The plane's colour, see-through unless the plane is hovered."""
        colour = QColor(self.plane_colour)
        colour.setAlphaF(1.0 if self.hovered else PLANE_LABEL_RESTING_BOX_ALPHA)
        return colour

    def set_caption(self, text: str) -> None:
        """Change what the label says (its width, and so its position, may change)."""
        if text != self.toPlainText():
            self.setText(text)
            self.place()

    def place(self, *_args) -> None:
        """Centre the label on its plane, or hold it at the edge of the plot."""
        (z_min, z_max), (y_min, y_max) = self.view_box.viewRange()
        view_width_px = self.view_box.width()
        mm_per_px = (z_max - z_min) / view_width_px if view_width_px > 0 else 0.0
        width_mm = self.boundingRect().width() * mm_per_px
        left_z = self.plane_z - 0.5 * width_mm
        if self.held_at_edge or z_min <= self.plane_z <= z_max:
            left_z = max(min(left_z, z_max - width_mm), z_min)
        self.setPos(left_z, y_max - PLANE_LABEL_TOP_GAP * (y_max - y_min))
