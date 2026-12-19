"""The side view's square grid and its trace and draw timings.

Both are placed according to the plot's size in screen pixels. They are kept apart from
``raycrafter.gui.side_view`` to keep that file a manageable size.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF
from PyQt6.QtGui import QFont, QTextOption

from raycrafter import palette
from raycrafter.gui import analysis_modes

SIDE_GRID_CELL_PX = 40  # grid cells are this many screen pixels on each side
SHOWN_KEY = "view/show_timings"  # QSettings key
TIMING_EDGE_GAP_PX = 7  # timings sit this far from the plot's right edge
TIMING_BOTTOM_GAP_PX = 24  # and this far above its bottom edge, clear of the gap dimensions


class SquareGrid:
    """A grid whose cells are square on screen.

    It is drawn by hand (not with ``showGrid``) so that its cells stay square even though
    the z and y axes cover very different distances in mm.

    Parameters
    ----------
    plot_item : pg.PlotItem
        The plot it is added to.
    """

    def __init__(self, plot_item: pg.PlotItem) -> None:
        self.view_box = plot_item.vb
        self.curve = pg.PlotCurveItem(pen=pg.mkPen(palette.SIDE_GRID, width=1), connect="finite")
        self.curve.setZValue(-10)  # behind the lenses and rays
        plot_item.addItem(self.curve)

    def draw(self, z_range: tuple[float, float], y_range: tuple[float, float]) -> None:
        """Redraw the grid over the given axis ranges (mm).

        It is anchored at the origin (z = 0, y = 0). Its spacing is set in data units per
        axis so that each cell spans SIDE_GRID_CELL_PX pixels both across and up-down. Call
        this whenever the plot is resized or the ranges change.
        """
        width_px, height_px = self.view_box.width(), self.view_box.height()
        if width_px <= 0 or height_px <= 0:
            return

        (z_min, z_max), (y_min, y_max) = z_range, y_range
        cell_z_mm = SIDE_GRID_CELL_PX * (z_max - z_min) / width_px
        cell_y_mm = SIDE_GRID_CELL_PX * (y_max - y_min) / height_px

        # Lines of constant z (vertical) and constant y (horizontal), each as two end points.
        x_points, y_points = [], []
        z_steps = np.arange(np.ceil(z_min / cell_z_mm), np.floor(z_max / cell_z_mm) + 1)
        for z_position in z_steps * cell_z_mm:
            x_points += [z_position, z_position, np.nan]
            y_points += [y_min, y_max, np.nan]

        y_steps = np.arange(np.ceil(y_min / cell_y_mm), np.floor(y_max / cell_y_mm) + 1)
        for y_position in y_steps * cell_y_mm:
            x_points += [z_min, z_max, np.nan]
            y_points += [y_position, y_position, np.nan]

        self.curve.setData(np.array(x_points), np.array(y_points))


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
