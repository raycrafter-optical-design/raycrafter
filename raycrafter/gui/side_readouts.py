"""The side view's square grid, its trace and draw timings, and the instrument's caption.

Both are placed according to the plot's size in screen pixels. They are kept apart from
``raycrafter.gui.side_view`` to keep that file a manageable size.
"""

from __future__ import annotations

import html
import math
from collections.abc import Callable
from typing import TYPE_CHECKING

import pyqtgraph as pg

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

from PyQt6.QtCore import QLine, QPoint, QPointF, QRect, Qt
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QPainter, QTextOption
from PyQt6.QtWidgets import QWidget

from raycrafter import palette
from raycrafter.gui import analysis_modes
from raycrafter.gui.style import serif_family

COLUMN_GAP_PX = 10
LEAST_GRID_CELL_PX = 25  # a major grid cell is at least this many screen pixels
LEAST_MINOR_CELL_PX = 8  # a minor one (a fifth of a major cell, else a half) at least this
SHOWN_KEY = "view/show_timings"  # QSettings key
TIMING_EDGE_GAP_PX = 7  # timings sit this far from the plot's right edge
TIMING_BOTTOM_GAP_PX = 24  # and this far above its bottom edge, clear of the gap dimensions
DOCUMENT_NAME_EDGE_GAP_PX = 7  # the document's name sits this far from the plot's right edge
NAME_ABOVE_GAP_PX = 2  # and this far above its top edge
NAME_EXTRA_PT = 2.5  # the name is this much larger than the axis numbers (pt)
CAPTION_ROW_PX = 20  # the height of the row above the plot that holds an instrument's caption
CAPTION_MARGIN_PX = 16  # cut this much short of the plot's right-hand edge (the text box's margins)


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


class DocumentNameReadout:
    """The document's name, in italics, right-aligned just above the plot's top-right corner.

    It sits in the row above the axes, outside the data area, so it can never overlap an
    element, and it is placed in screen pixels, so the axis limits do not move it. Names too
    long for the plot are cut in the middle. The instrument caption shares the row (see
    ``InstrumentCaption``).

    Parameters
    ----------
    plot_item : pg.PlotItem
        The plot it is added to.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item
        self.view_box = plot_item.vb
        self.full_name = ""
        self.on_changed: Callable[[], None] | None = (
            None  # called after the name or its size changed
        )
        self.item = pg.TextItem(color=palette.TEXT_MUTED, anchor=(1, 1))
        self.item.setFont(self._italic_font(QFont(serif_family())))
        self.item.setZValue(50)
        # A child of the plot item, not of its view box, which would clip it to the data area.
        self.item.setParentItem(plot_item)
        self.view_box.sigResized.connect(self.place)  # it is placed in screen pixels

    @staticmethod
    def _italic_font(font: QFont) -> QFont:
        font.setItalic(True)
        return font

    def set_font(self, font: QFont) -> None:
        """Set the text's size from ``font``; the family stays the serif one, in italics."""
        wanted = QFont(serif_family())
        if font.pixelSize() > 0:
            wanted.setPixelSize(font.pixelSize() + round(NAME_EXTRA_PT / 0.75))  # 1 px = 0.75 pt
        else:
            wanted.setPointSizeF(font.pointSizeF() + NAME_EXTRA_PT)
        self.item.setFont(self._italic_font(wanted))
        self.place()

    def set_name(self, name: str) -> None:
        """Show the document's name (the caller leaves off the ``.raycrafter`` extension)."""
        self.full_name = name
        self.place()

    def width_px(self) -> int:
        """The width of the name as shown (px), for the caption beside it to keep clear."""
        return int(self.item.boundingRect().width()) if self.full_name else 0

    def place(self, *_args) -> None:
        """Show the name, cut to fit, at the plot's top-right corner."""
        room_px = int(self.view_box.width()) - 2 * DOCUMENT_NAME_EDGE_GAP_PX
        metrics = QFontMetrics(self.item.textItem.font())
        shown = metrics.elidedText(self.full_name, Qt.TextElideMode.ElideMiddle, max(room_px, 0))
        self.item.setText(shown)
        self.item.setToolTip(self.full_name)
        corner = self.plot_item.mapFromScene(self.view_box.sceneBoundingRect().topRight())
        self.item.setPos(corner.x() - DOCUMENT_NAME_EDGE_GAP_PX, corner.y() - NAME_ABOVE_GAP_PX)
        if self.on_changed is not None:
            self.on_changed()


class InstrumentCaption:
    """Warnings about the instruments on the bench, in one line above the side view's plot
    (#459): from just right of the y axis across the plot's whole width, in the warning colour.
    Only what the user must know (an element that clips the beam, an exit pupil too large for
    the eye); the rest of an instrument's results are in its dialog. Cut to the width, whole in
    its tooltip.

    The row it is in is kept while the design holds an instrument, empty when nothing warns, so
    a warning coming or going moves nothing; adding or removing an instrument moves the plot by
    the row.

    Parameters
    ----------
    plot_item : pg.PlotItem
        The plot whose title row it uses.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.plot_item = plot_item
        self.label = plot_item.titleLabel
        self.label.setAttr("justify", "left")
        self.text = ""  # the whole caption, as last shown
        self.has_row = False
        # The width (px) to leave free at the row's right end, for the document's name.
        self.keep_clear = lambda: 0
        plot_item.vb.sigResized.connect(self._fit)

    def set_font(self, font: QFont) -> None:
        """Set the caption's font (the axis numbers', once known)."""
        self.label.item.setFont(font)  # the font it is measured in, for cutting it
        self._fit()

    def show(self, warnings: list[str], has_instrument: bool) -> None:
        """Show the warnings (none: an empty line), in a row kept while ``has_instrument``."""
        self.has_row = has_instrument
        self.text = ", ".join(warnings) if has_instrument else ""
        self.label.setToolTip(self.text)
        if not has_instrument:
            self.plot_item.setTitle(None)
            return
        self._fit()

    def refit(self) -> None:
        """Cut the caption to the room there is, after the room changed."""
        self._fit()

    def _fit(self, *_args) -> None:
        """Show the caption cut to the plot's width (it would otherwise widen the plot)."""
        if not self.has_row:
            return
        font = self.label.item.font()
        width_px = int(self.plot_item.vb.width()) - CAPTION_MARGIN_PX - self.keep_clear()
        shown = QFontMetrics(font).elidedText(self.text, Qt.TextElideMode.ElideRight, width_px)
        # The label puts a size of its own (11 pt) in its HTML: give it the font's.
        if font.pixelSize() > 0:
            size = f"{font.pixelSize()}px"
        else:
            size = f"{font.pointSizeF():g}pt"
        self.plot_item.setTitle(html.escape(shown), color=palette.WARNING_TEXT, size=size)
        self.plot_item.layout.setRowFixedHeight(0, CAPTION_ROW_PX)
        self.label.setMaximumHeight(CAPTION_ROW_PX)
