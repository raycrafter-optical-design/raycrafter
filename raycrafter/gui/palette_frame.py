"""The tool palette's place in the main window: a strip floating over the window's left edge,
with a soft shadow along its right-hand side.

The palette reaches a little up into the context bar and stops just short of the window's
bottom, so that a sliver of the footer shows beneath it; its right-hand corners are rounded
(``ToolPalette.paintEvent``). QMainWindow's toolbar areas cannot overlap the context bar or the
footer, so the palette is instead a plain child of the window, placed here whenever the window
or the context bar changes size. The window's central column leaves room for it
(``WindowLayout._build_widgets``), except in the footer, which runs under it to the edge.
"""

from __future__ import annotations

from functools import lru_cache

from PyQt6.QtCore import QEvent, QObject, QPointF, Qt
from PyQt6.QtGui import QColor, QPainter, QPaintEvent, QPen, QPixmap
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui.style import TOOL_PALETTE_RISE_PX
from raycrafter.gui.tool_palette import PALETTE_WIDTH_PX, ToolPalette, palette_outline

FOOTER_SLIVER_PX = 6  # the footer that shows below the palette
SHADOW_SPREAD_PX = 7  # how far the shadow fades out beyond the palette's edge
SHADOW_OFFSET_PX = (1.5, 1.0)  # the light comes from the upper left
SHADOW_LAYER_ALPHA = 7  # of 255, per layer; the layers add up to about a fifth near the edge


@lru_cache(maxsize=8)
def shadow_picture(
    width_px: int, height_px: int, offset_down_px: float = SHADOW_OFFSET_PX[1]
) -> QPixmap:
    """A soft shadow for a panel of this size with the palette's outline (rounded on the
    right), to be drawn ``SHADOW_SPREAD_PX`` up and left of the panel's corner. Also used by
    the lens and parts drawers (``lens_browser.CatalogueDrawer``), which continue the palette;
    they cast it with no downward offset (``offset_down_px`` 0), so that their top edge casts
    one too.
    """
    picture = QPixmap(width_px + 2 * SHADOW_SPREAD_PX, height_px + 2 * SHADOW_SPREAD_PX)
    picture.fill(Qt.GlobalColor.transparent)
    painter = QPainter(picture)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    outline = palette_outline(width_px, height_px).translated(
        QPointF(SHADOW_SPREAD_PX + SHADOW_OFFSET_PX[0], SHADOW_SPREAD_PX + offset_down_px)
    )
    # Strokes of decreasing width, each faint: they add up to a shadow that fades outwards.
    shade = QColor(palette.TEXT)
    shade.setAlpha(SHADOW_LAYER_ALPHA)
    for spread in range(SHADOW_SPREAD_PX, 0, -1):
        painter.setPen(QPen(shade, 2 * spread))
        painter.drawPath(outline)
    painter.end()
    return picture


class PaletteShadow(QWidget):
    """A soft shadow around the palette's right-hand side and corners, drawn beneath it.

    It lets every click through to what is under it. Its picture is made once per size, so
    repainting it (as the plots under it redraw) costs only copying that picture.
    """

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)
        self.picture = QPixmap()

    def fit(self, palette_width_px: int, palette_height_px: int) -> None:
        """Make the shadow's picture for a palette of this size (the widget is placed by
        ``PaletteFrame``)."""
        self.picture = shadow_picture(palette_width_px, palette_height_px)
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:  # noqa: N802  (Qt's name)
        """Copy the shadow's picture."""
        QPainter(self).drawPixmap(0, 0, self.picture)


class PaletteFrame(QObject):
    """Keeps the tool palette, and its shadow, in place over the window's left edge.

    Parameters
    ----------
    tool_palette : ToolPalette
        The palette, a child of ``window``.
    window : QWidget
        The main window.
    top_bar : QWidget
        The context bar across the top: the palette reaches ``TOOL_PALETTE_RISE_PX`` up into it.
    """

    def __init__(self, tool_palette: ToolPalette, window: QWidget, top_bar: QWidget) -> None:
        super().__init__(window)
        self.tool_palette = tool_palette
        self.window = window
        self.top_bar = top_bar
        self.shadow = PaletteShadow(window)
        window.installEventFilter(self)
        top_bar.installEventFilter(self)
        self.place()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:  # noqa: N802  (Qt's name)
        """Place the palette again when the window or the context bar moves or resizes."""
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Move, QEvent.Type.Show):
            self.place()
        return False

    def shortest_below_bar_px(self) -> int:
        """The least height below the context bar in which the palette shows all its buttons."""
        self.tool_palette.ensurePolished()  # the buttons' size comes from the style sheet
        return self.tool_palette.sizeHint().height() - TOOL_PALETTE_RISE_PX + FOOTER_SLIVER_PX

    def place(self) -> None:
        """Put the palette at the window's left edge, from just inside the context bar to just
        above the window's bottom, with its shadow beneath it and both above everything else."""
        top = self.top_bar.geometry().bottom() + 1 - TOOL_PALETTE_RISE_PX
        height = self.window.height() - FOOTER_SLIVER_PX - top
        self.tool_palette.setGeometry(0, top, PALETTE_WIDTH_PX, height)
        self.shadow.fit(PALETTE_WIDTH_PX, height)
        self.shadow.setGeometry(
            -SHADOW_SPREAD_PX,
            top - SHADOW_SPREAD_PX,
            PALETTE_WIDTH_PX + 2 * SHADOW_SPREAD_PX,
            height + 2 * SHADOW_SPREAD_PX,
        )
        self.shadow.raise_()
        self.tool_palette.raise_()
