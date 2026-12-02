"""The "Colour" tab: the spot, the MTF and the focus shift at all the design's wavelengths
together (#89).

``ColourPanel.refresh`` computes the chosen one of the three
(``raycrafter.core.polychromatic``) on the model and draws it, as the report does. The main
window calls it only while the tab shows, once changes have settled, never during a drag.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QRadioButton,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline, colour_spot_text, focal_shift_text
from raycrafter.core.polychromatic import (
    FocalShiftResult,
    PolychromaticMtfResult,
    PolychromaticSpotResult,
)
from raycrafter.gui.analysis_panels import airy_note_item, show_airy_note
from raycrafter.gui.style import style_plot

# The three views, named as the report's plots (``figures.PLOT_KINDS``), with their buttons.
COLOUR_VIEWS = {"colour_spot": "Spot", "colour_mtf": "MTF", "focal_shift": "Focus shift"}
TITLE_SIZE = "9pt"


class ColourPanel(QWidget):
    """Three radio buttons over the plot of the chosen view."""

    def __init__(self) -> None:
        super().__init__()
        self._model: OpticalModel | None = None  # the one last shown
        self.spot_plot = _plot("x (um)", "y (um)")
        self.spot_plot.getPlotItem().setAspectLocked(True)
        self.mtf_plot = _plot("spatial frequency (cycles/mm)", "modulation")
        self.shift_plot = _plot("wavelength (nm)", "focus from image plane (mm)")
        self.plots = (self.spot_plot, self.mtf_plot, self.shift_plot)
        self.spot_legend = self.spot_plot.getPlotItem().addLegend(offset=(-5, 5))
        self.mtf_legend = self.mtf_plot.getPlotItem().addLegend(offset=(-5, 5))

        self.stack = QStackedWidget()
        self.buttons: dict[str, QRadioButton] = {}
        group = QButtonGroup(self)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch()
        for (view, label), plot in zip(COLOUR_VIEWS.items(), self.plots):
            button = QRadioButton(label)
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
            button.toggled.connect(lambda chosen, view=view: self._on_toggled(view, chosen))
            group.addButton(button)
            row.addWidget(button)
            self.buttons[view] = button
            self.stack.addWidget(plot)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(row)
        layout.addWidget(self.stack, stretch=1)
        self.buttons["colour_spot"].setChecked(True)

    @property
    def view(self) -> str:
        """The chosen view, a key of COLOUR_VIEWS."""
        return next(view for view, button in self.buttons.items() if button.isChecked())

    def choose_view(self, view: str) -> None:
        """Show one of COLOUR_VIEWS, as its button does."""
        self.buttons[view].setChecked(True)

    def refresh(self, model: OpticalModel) -> None:
        """Compute and draw the chosen view for the selected field."""
        self._model = model
        if self.view == "colour_spot":
            self.show_spot(model.compute_polychromatic_spot())
        elif self.view == "colour_mtf":
            self.show_mtf(model.compute_polychromatic_mtf())
        else:
            self.show_focal_shift(model.compute_focal_shift())

    def show_spot(self, result: PolychromaticSpotResult) -> None:
        """Draw every wavelength's spot about the centroid of them all."""
        plot = self.spot_plot.getPlotItem()
        plot.clear()
        self.spot_legend.clear()
        _title(plot, colour_spot_text(result), result.notes)
        if result.unavailable_reason:
            return
        colours = palette.curve_colours([each.wavelength_nm for each in result.wavelengths])
        reach = 0.0
        for each, colour in zip(result.wavelengths, colours):
            scatter = pg.ScatterPlotItem(
                each.x_um,
                each.y_um,
                size=5,
                pen=None,
                brush=pg.mkBrush(colour),
                name=f"{each.wavelength_nm:g} nm",
            )
            plot.addItem(scatter)
            reach = max(reach, float(np.abs([each.x_um, each.y_um]).max(initial=0.0)))
        if np.isfinite(result.airy_radius_um):
            pen = pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine)
            plot.addItem(pg.PlotCurveItem(*circle_outline(result.airy_radius_um), pen=pen))
            reach = max(reach, result.airy_radius_um)
        half_width = 1.25 * reach or 1.0
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        note_item = airy_note_item()
        plot.addItem(note_item, ignoreBounds=True)
        show_airy_note(note_item, result.airy_note, half_width)

    def show_mtf(self, result: PolychromaticMtfResult) -> None:
        """Draw the polychromatic MTF and its diffraction limit."""
        plot = self.mtf_plot.getPlotItem()
        plot.clear()
        self.mtf_legend.clear()
        title = result.unavailable_reason or "MTF at all wavelengths"
        _title(plot, title, result.notes)
        if result.unavailable_reason:
            return
        limit_pen = pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine)
        plot.plot(
            result.frequency, result.limit_tangential, pen=limit_pen, name="diffraction limit"
        )
        plot.plot(result.frequency, result.limit_sagittal, pen=limit_pen)
        for values, colour, name in (
            (result.tangential, palette.TANGENTIAL, "tangential"),
            (result.sagittal, palette.SAGITTAL, "sagittal"),
        ):
            plot.plot(result.frequency, values, pen=pg.mkPen(colour, width=2), name=name)
        plot.setRange(xRange=(0, result.frequency[-1]), yRange=(0, 1.02), padding=0)

    def show_focal_shift(self, result: FocalShiftResult) -> None:
        """Draw best focus against wavelength, with the image plane in green."""
        plot = self.shift_plot.getPlotItem()
        plot.clear()
        _title(plot, focal_shift_text(result), result.notes)
        if result.unavailable_reason:
            return
        plot.addLine(y=0, pen=pg.mkPen(palette.IMAGE, width=2))
        plot.plot(
            result.wavelengths_nm,
            result.shift_mm,
            pen=pg.mkPen(palette.TEXT, width=2),
            connect="finite",
        )
        colours = palette.curve_colours(result.design_wavelengths_nm)
        for wavelength, shift, colour in zip(
            result.design_wavelengths_nm, result.design_shift_mm, colours
        ):
            if np.isfinite(shift):
                plot.plot([wavelength], [shift], pen=None, symbol="o", symbolBrush=colour)
        plot.enableAutoRange()

    def _on_toggled(self, view: str, chosen: bool) -> None:
        if not chosen:
            return
        self.stack.setCurrentIndex(list(COLOUR_VIEWS).index(view))
        if self._model is not None:  # shown before: bring the newly chosen view up to date
            self.refresh(self._model)


def _plot(x_label: str, y_label: str) -> pg.PlotWidget:
    """A plot with the shared look, its axes in the units of their labels."""
    widget = pg.PlotWidget()
    style_plot(widget, x_label, y_label)
    for axis_name in ("bottom", "left"):
        widget.getPlotItem().getAxis(axis_name).enableAutoSIPrefix(False)
    return widget


def _title(plot: pg.PlotItem, text: str, notes: list[str]) -> None:
    """The plot's title; the notes are its tooltip."""
    plot.setTitle(text, size=TITLE_SIZE)
    plot.setToolTip("\n".join(notes))
