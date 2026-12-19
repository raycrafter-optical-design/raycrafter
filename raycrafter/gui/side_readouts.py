"""The side view's square grid and its trace and draw timings.

Both are placed according to the plot's size in screen pixels. They are kept apart from
``raycrafter.gui.side_view`` to keep that file a manageable size.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyqtgraph as pg

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

from PyQt6.QtCore import QLine, QPoint, QPointF, QRect
from PyQt6.QtGui import QColor, QFont, QPainter, QTextOption
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui import analysis_modes

COLUMN_GAP_PX = 10
LEAST_GRID_CELL_PX = 25  # a major grid cell is at least this many screen pixels
LEAST_MINOR_CELL_PX = 8  # a minor one (a fifth of a major cell, else a half) at least this
SHOWN_KEY = "view/show_timings"  # QSettings key
TIMING_EDGE_GAP_PX = 7  # timings sit this far from the plot's right edge
TIMING_BOTTOM_GAP_PX = 24  # and this far above its bottom edge, clear of the gap dimensions


def grid_step_mm(mm_per_px: float) -> float:
    """The spacing of the major grid lines: the least 1, 2 or 5 times a power of ten (as the
    axis ticks are) that is at least ``LEAST_GRID_CELL_PX`` on screen."""
    least = LEAST_GRID_CELL_PX * mm_per_px
    decade = 10.0 ** math.floor(math.log10(least))
    return next(decade * factor for factor in (1, 2, 5, 10) if decade * factor >= least)


def draw_grid(painter: QPainter, area: QRect, origin: QPoint, cell_px: tuple[float, float]) -> None:
    """Extend the bench's grid across a widget, anchored at optical (0, 0).

    ``cell_px`` is the width and height of a major cell in screen pixels (see
    ``SideView.grid_cell_px``).
    """
    painter.fillRect(area, QColor(palette.PAPER))
    minor_px = []
    for step in cell_px:
        parts = 5 if step / 5 >= LEAST_MINOR_CELL_PX else 2
        minor_px.append(step / parts)
    for (step_x, step_y), colour in ((minor_px, palette.GRID_MINOR), (cell_px, palette.SIDE_GRID)):
        painter.setPen(QColor(colour))
        lines = [
            QLine(x, area.top(), x, area.bottom())
            for x in _line_positions(origin.x(), step_x, area.left(), area.right())
        ]
        lines.extend(
            QLine(area.left(), y, area.right(), y)
            for y in _line_positions(origin.y(), step_y, area.top(), area.bottom())
        )
        if lines:
            painter.drawLines(lines)


def _line_positions(origin: int, step: float, first: int, last: int) -> list[int]:
    """The pixels from ``first`` to ``last`` that are a whole number of steps from ``origin``."""
    numbers = range(math.ceil((first - origin) / step), math.floor((last - origin) / step) + 1)
    return [round(origin + number * step) for number in numbers]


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
            draw_grid(painter, area, self.side.grid_origin(self), self.side.grid_cell_px())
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
        self.item.setVisible(analysis_modes.window_settings().value(SHOWN_KEY, False, type=bool))
        self.view_box.sigResized.connect(self.place)  # it is placed in screen pixels
        self.place()

    def menu_text(self) -> str:
        """What the View menu entry that shows or hides the timings says now."""
        return "Hide timings" if self.item.isVisible() else "Show timings"

    def toggle(self) -> None:
        """Show the timings if they are hidden, else hide them, and remember which."""
        shown = not self.item.isVisible()
        self.item.setVisible(shown)
        analysis_modes.window_settings().setValue(SHOWN_KEY, shown)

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
