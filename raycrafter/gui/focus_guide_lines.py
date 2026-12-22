"""The focus guides drawn on the side view and the folded view (View > Focus guides, #495).

``FocusGuideLines`` draws the polylines of ``raycrafter.core.focus_guides`` on one plot as a
single faint, thin, dotted curve. The main window works them out on the slow path, and clears
them while something is dragged (``MainWindow.update_focus_guides``), so the fast path never
computes them. Whether they are shown is remembered between sessions (``SHOWN_KEY``).
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt

from raycrafter import palette
from raycrafter.core.focus_guides import Polyline
from raycrafter.gui import analysis_modes
from raycrafter.gui.style import colour_with_alpha, join_with_gaps

SHOWN_KEY = "view/show_focus_guides"  # QSettings key; shown unless switched off
LINE_WIDTH_PX = 2.0  # dots of 1 px at 55 % were far too faint (Rob, 261222)
LINE_ALPHA = round(255 * palette.FOCUS_GUIDE_ALPHA)
Z_VALUE = -2  # under the rays and the elements: a guide, not part of the design


def guides_shown_setting() -> bool:
    """Whether the focus guides are shown, as last chosen (shown the first time)."""
    return analysis_modes.window_settings().value(SHOWN_KEY, True, type=bool)


def remember_guides_shown(shown: bool) -> None:
    """Remember whether the focus guides are shown, for the next session."""
    analysis_modes.window_settings().setValue(SHOWN_KEY, shown)


class FocusGuideLines:
    """The focus guides on one plot: ``show`` replaces them, ``clear`` removes them.

    Parameters
    ----------
    plot : pg.PlotItem
        The side view's or the folded view's plot.
    """

    def __init__(self, plot: pg.PlotItem) -> None:
        pen = pg.mkPen(
            colour_with_alpha(palette.KEY_PLANE, LINE_ALPHA),
            width=LINE_WIDTH_PX,
            style=Qt.PenStyle.DotLine,
        )
        self.curve = pg.PlotCurveItem(pen=pen, connect="finite")
        self.curve.setZValue(Z_VALUE)
        plot.addItem(self.curve, ignoreBounds=True)  # the axes are not refitted to them

    @property
    def is_drawn(self) -> bool:
        """True while any line is drawn."""
        return self.curve.xData is not None and len(self.curve.xData) > 0

    def show(self, polylines: list[Polyline]) -> None:
        """Draw these polylines (horizontal, vertical in mm), replacing those drawn before."""
        if not polylines:
            self.clear()
            return
        horizontal, vertical = join_with_gaps(
            [h for h, _v in polylines], [v for _h, v in polylines]
        )
        self.curve.setData(horizontal, vertical, connect="finite")

    def clear(self) -> None:
        """Remove every line."""
        self.curve.setData([], [])
