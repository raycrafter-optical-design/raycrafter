"""The angles of a tissue phantom's light, in the phantom's panel (``phantom_editor``): how the
photons leave the tissue's top (angle in the tissue) and how those the objective collects leave
it (Zinter & Levene 2011, Fig. 5b's angle), with the objective's acceptance angle marked.

Each histogram is drawn relative to its own peak, so the two shapes can be compared: the
objective turns the wide spread of angles it accepts into a narrow one. The numbers come from
``core.scattered_paths`` (``ScatteredPaths``), worked out in the background by
``raycrafter.gui.scattered_light``. Two lines under the plot give the acceptance angle and the
angle that holds 90 % of the collected light behind the objective.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.scattered_paths import ScatteredPaths
from raycrafter.gui.style import colour_with_alpha, style_plot

PLOT_HEIGHT_PX = 110
FILL_ALPHA = 90
WAITING_TEXT = "Scattered light: working it out…"
EMPTY_EDGES = np.array([0.0, 1.0])
EMPTY_VALUES = np.zeros(1)
HOLDING = 0.9  # the share of the collected light the line names an angle for


def _relative(share: np.ndarray) -> np.ndarray:
    peak = float(share.max()) if share.size else 0.0
    return share / peak if peak > 0 else share


class ScatterAnglePlot(QWidget):
    """A small histogram of the phantom's light against its angle to the axis, and one line
    of text under it."""

    def __init__(self) -> None:
        super().__init__()
        self.plot = pg.PlotWidget()
        style_plot(self.plot, x_label="angle to axis (°)")
        self.plot.setFixedHeight(PLOT_HEIGHT_PX)
        self.plot.getPlotItem().getAxis("left").setTicks([[]])  # relative: no scale to read
        self.plot.getPlotItem().showGrid(x=True, y=False, alpha=0.15)
        self.plot.setXRange(0.0, 90.0, padding=0.0)
        self.plot.setYRange(0.0, 1.08, padding=0.0)
        self.plot.setToolTip("Angles of the scattered light")
        # A step curve needs one more edge than values, even with no data: one empty bin
        self.tissue_curve = pg.PlotCurveItem(
            EMPTY_EDGES,
            EMPTY_VALUES,
            stepMode="center",
            fillLevel=0.0,
            brush=colour_with_alpha(palette.SCATTERED_LIGHT, FILL_ALPHA),
            pen=pg.mkPen(palette.SCATTERED_LIGHT, width=1),
        )
        self.objective_curve = pg.PlotCurveItem(
            EMPTY_EDGES,
            EMPTY_VALUES,
            stepMode="center",
            pen=pg.mkPen(palette.LEAVING_OBJECTIVE, width=2),
        )
        self.acceptance_line = pg.InfiniteLine(
            angle=90, pen=pg.mkPen(palette.GAP_LINE, width=1, style=Qt.PenStyle.DashLine)
        )
        for item in (self.tissue_curve, self.objective_curve, self.acceptance_line):
            self.plot.addItem(item)
        self.caption = QLabel()
        self.caption.setTextFormat(Qt.TextFormat.RichText)
        self.caption.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)
        # Room for two lines always, so a one-line message moves nothing
        self.caption.setFixedHeight(2 * self.caption.fontMetrics().lineSpacing() + 2)
        self.caption.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignTop)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.plot)
        layout.addWidget(self.caption)
        self.show_waiting()

    def show_waiting(self) -> None:
        """Say the angles are being worked out; the last ones stay drawn, faded."""
        self.plot.setEnabled(False)
        self.caption.setText(WAITING_TEXT)

    def clear(self) -> None:
        """Draw nothing (no phantom)."""
        for curve in (self.tissue_curve, self.objective_curve):
            curve.setData(EMPTY_EDGES, EMPTY_VALUES)
        self.acceptance_line.hide()
        self.show_waiting()

    def show_paths(self, paths: ScatteredPaths) -> None:
        """Draw the angles of ``paths``, or say why there are none."""
        self.plot.setEnabled(True)
        if paths.unavailable_reason or paths.leaving_tissue is None:
            self.clear()
            self.caption.setText(paths.unavailable_reason or "No scattered light")
            return
        tissue = paths.leaving_tissue
        self.tissue_curve.setData(tissue.edges_deg, _relative(tissue.share))
        leaving = paths.leaving_objective
        if leaving is not None and leaving.count:
            self.objective_curve.setData(leaving.edges_deg, _relative(leaving.share))
        else:
            self.objective_curve.setData(EMPTY_EDGES, EMPTY_VALUES)
        acceptance = paths.acceptance_deg
        self.acceptance_line.setVisible(math.isfinite(acceptance))
        if math.isfinite(acceptance):
            self.acceptance_line.setValue(acceptance)
        self.caption.setText(caption_html(paths))


def caption_html(paths: ScatteredPaths) -> str:
    """The two lines under the plot: the key to the colours, with their numbers."""
    tissue = f'<span style="color:{palette.SCATTERED_LIGHT}">■</span> out of the tissue'
    if math.isfinite(paths.acceptance_deg):
        tissue += f" (accepted ≤ {paths.acceptance_deg:.1f}°, ┆)"
    leaving = paths.leaving_objective
    out = f'<span style="color:{palette.LEAVING_OBJECTIVE}">■</span> out of the objective'
    if leaving is not None and leaving.count:
        out += f": {100 * HOLDING:.0f}% within {leaving.angle_holding(HOLDING):.1f}°"
    return f"{tissue}<br>{out}"
