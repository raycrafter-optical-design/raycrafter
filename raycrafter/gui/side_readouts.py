"""The side view's square grid and its trace and draw timings.

Both are placed according to the plot's size in screen pixels. They are kept apart from
``raycrafter.gui.side_view`` to keep that file a manageable size.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

from PyQt6.QtCore import QLine, QPoint, QPointF, QRect
from PyQt6.QtGui import QColor, QFont, QPainter, QTextOption
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui.analysis_modes import window_settings

COLUMN_GAP_PX = 10
SIDE_GRID_CELL_PX = 40  # grid cells are this many screen pixels on each side
SHOWN_KEY = "view/show_timings"  # QSettings key
TIMING_EDGE_GAP_PX = 7  # timings sit this far from the plot's right edge
TIMING_BOTTOM_GAP_PX = 24  # and this far above its bottom edge, clear of the gap dimensions


def draw_grid(painter: QPainter, area: QRect, origin: QPoint) -> None:
    """Extend the bench's square grid across a widget, anchored at optical (0, 0)."""
    painter.fillRect(area, QColor(palette.PAPER))
    for step, colour in (
        (SIDE_GRID_CELL_PX // 4, palette.GRID_MINOR),
        (SIDE_GRID_CELL_PX, palette.SIDE_GRID),
    ):
        painter.setPen(QColor(colour))
        lines = [
            QLine(x, area.top(), x, area.bottom())
            for x in range(origin.x() % step, area.right() + 1, step)
        ]
        lines.extend(
            QLine(area.left(), y, area.right(), y)
            for y in range(origin.y() % step, area.bottom() + 1, step)
        )
        if lines:
            painter.drawLines(lines)


def analysis_top(modes: QWidget) -> int:
    """First row below the rule, shared by the page and the catalogue."""
    return modes.y() - 5


class Workspace(QWidget):
    """Paint the bench margins and the two hairlines between analysis columns."""

    def __init__(self, side: SideView, middle: QWidget, modes: QWidget) -> None:
        super().__init__()
        self.side = side
        self.middle = middle
        self.modes = modes

    def paintEvent(self, event) -> None:
        """Keep the plot area inset while its paper reaches the edges."""
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(palette.PAPER))
        if self.side.isVisible():
            area = self.rect()
            area.setBottom(
                min(
                    analysis_top(self.modes) - 1,
                    self.side.mapTo(self, self.side.rect().bottomLeft()).y() + 6,
                )
            )
            draw_grid(painter, area, self.side.grid_origin(self))
            painter.fillRect(0, area.bottom(), area.width(), 1, QColor(palette.WARM_CHARCOAL))
        column = self.middle.geometry()
        painter.setPen(QColor(palette.BORDER_SOFT))
        for x in (column.left() - COLUMN_GAP_PX // 2, column.right() + COLUMN_GAP_PX // 2):
            painter.drawLine(x, column.top(), x, column.bottom())


class TimingReadout:
    """The trace and draw times: small grey text in the bottom-right corner of the plot,
    above the row of gap dimensions (the plane captions take the top corners). Hidden unless
    the user asks for it (View > Show timings), which is remembered between sessions.

    Parameters
    ----------
    plot_item : pg.PlotItem
        The plot it is added to.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.view_box = plot_item.vb
        self.item = pg.TextItem(color=palette.TIMING, anchor=(1, 1))
        self.item.setZValue(50)
        plot_item.addItem(self.item, ignoreBounds=True)
        self.item.setVisible(window_settings().value(SHOWN_KEY, False, type=bool))
        self.view_box.sigResized.connect(self.place)  # it is placed in screen pixels
        self.place()

    def menu_text(self) -> str:
        """What the View menu entry that shows or hides the timings says now."""
        return "Hide timings" if self.item.isVisible() else "Show timings"

    def toggle(self) -> None:
        """Show the timings if they are hidden, else hide them, and remember which."""
        shown = not self.item.isVisible()
        self.item.setVisible(shown)
        window_settings().setValue(SHOWN_KEY, shown)

    def set_font(self, font: QFont) -> None:
        """Set the text's font."""
        self.item.setFont(font)

    def show(self, trace_ms: float, draw_ms: float) -> None:
        """Show the trace and draw times, right-aligned."""
        # TextItem only aligns text through HTML, which then also needs the colour.
        self.item.setHtml(
            f'<div style="text-align: right; color: {palette.TIMING}">'
            f"trace {trace_ms:.0f} ms<br>draw {draw_ms:.0f} ms</div>"
        )
        # Alignment only works once the text box has a fixed width, so fix it to the text's
        # own. Wrapping is off and a few pixels of slack added, because idealWidth() can come
        # out slightly narrower than the text needs, which wrapped it onto many lines.
        document = self.item.textItem.document()
        text_option = document.defaultTextOption()
        text_option.setWrapMode(QTextOption.WrapMode.NoWrap)
        document.setDefaultTextOption(text_option)
        self.item.textItem.setTextWidth(document.idealWidth() + 12)
        self.item.updateTextPos()  # the anchored corner, for the new width

    def place(self, *_args) -> None:
        """Move the text to the corner, after the plot's size or axis ranges changed."""
        corner = self.view_box.sceneBoundingRect().bottomRight()
        wanted = QPointF(corner.x() - TIMING_EDGE_GAP_PX, corner.y() - TIMING_BOTTOM_GAP_PX)
        self.item.setPos(self.view_box.mapSceneToView(wanted))
