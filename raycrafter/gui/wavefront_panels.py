"""The plots of the wavefront: the point spread function (#49), and the Strehl ratio or RMS
wavefront error against field angle (#47).

Each panel's ``refresh`` computes its analysis (``raycrafter.core.wavefront``) on the model
and draws it. The main window calls it only for a panel that is showing, once changes have
settled, never during a drag. The pictures are those of the report
(``raycrafter.report.wavefront_figures``).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtWidgets import QButtonGroup, QHBoxLayout, QRadioButton, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline, field_name, psf_levels, psf_text
from raycrafter.core.wavefront import (
    DIFFRACTION_LIMIT_STREHL,
    PsfResult,
    WavefrontVsFieldResult,
)
from raycrafter.gui.style import style_plot
from raycrafter.report.wavefront_figures import DIFFRACTION_LIMIT_RMS_WAVES

CURVE_SYMBOLS = ("o", "s", "t1", "d", "t")  # one for each wavelength, in turn


class _SwitchedPanel(QWidget):
    """A plot with two radio buttons above it that choose how it is drawn."""

    def __init__(self, x_label: str, y_label: str, choices: tuple[str, str]) -> None:
        super().__init__()
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, x_label, y_label)
        self.first_button, self.second_button = (QRadioButton(choice) for choice in choices)
        self.first_button.setChecked(True)
        buttons = QButtonGroup(self)
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch()
        for button in (self.first_button, self.second_button):
            button.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
            buttons.addButton(button)
            row.addWidget(button)
        row.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addLayout(row)
        layout.addWidget(self.plot_widget, stretch=1)
        self.first_button.toggled.connect(lambda _checked: self.redraw())

    @property
    def second_chosen(self) -> bool:
        """True if the second of the two views is chosen."""
        return self.second_button.isChecked()

    def redraw(self) -> None:
        """Draw the last result again, as the buttons now say."""
        raise NotImplementedError


class PsfPanel(_SwitchedPanel):
    """The PSF face-on, linear or logarithmic, with the Airy radius dashed. The title gives the
    Strehl ratio; hover for the other numbers."""

    def __init__(self) -> None:
        super().__init__("x (um)", "y (um)", ("Linear", "Log"))
        self.plot_widget.getPlotItem().setAspectLocked(True)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("inferno", source="matplotlib"))
        self.result: PsfResult | None = None

    def refresh(self, model: OpticalModel) -> None:
        """Compute the selected field's PSF and draw it."""
        self.show_result(model.compute_psf())

    def show_result(self, result: PsfResult) -> None:
        """Draw a PSF; with none, the title says why."""
        self.result = result
        self.redraw()

    def redraw(self) -> None:
        """Draw the last result, linear or logarithmic."""
        result = self.result
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        if result is None:
            return
        if result.unavailable_reason:
            plot.setTitle("No diffraction image (hover for why)", size="10pt")
            self.setToolTip(result.unavailable_reason)
            return
        values, low, high = psf_levels(result.intensity, self.second_chosen)
        self.image.setImage(values, levels=(low, high))
        step_x, step_y = result.x_um[1] - result.x_um[0], result.y_um[1] - result.y_um[0]
        # The rectangle runs from the outer edges of the first and last pixels.
        self.image.setRect(
            QRectF(
                result.x_um[0] - step_x / 2,
                result.y_um[0] - step_y / 2,
                step_x * result.x_um.size,
                step_y * result.y_um.size,
            )
        )
        plot.addItem(self.image)
        if np.isfinite(result.peak_um[0]):
            circle_x, circle_y = circle_outline(result.airy_radius_um)
            plot.plot(
                circle_x + result.peak_um[0],
                circle_y + result.peak_um[1],
                pen=pg.mkPen(palette.PAPER, style=Qt.PenStyle.DashLine),
            )
            if result.airy_note:
                note = pg.TextItem(
                    f"Airy circle: {result.airy_note}", color=palette.PAPER, anchor=(0, 1)
                )
                note.setPos(result.x_um[0], result.y_um[0])
                plot.addItem(note, ignoreBounds=True)
        plot.setRange(
            xRange=(result.x_um[0], result.x_um[-1]),
            yRange=(result.y_um[0], result.y_um[-1]),
            padding=0,
        )
        strehl = f"Strehl {result.strehl:.3f}" if np.isfinite(result.strehl) else "Strehl -"
        plot.setTitle(f"{field_name(result.field_index)}: {strehl}", size="10pt")
        self.setToolTip("\n".join([psf_text(result), *result.notes]))


class WavefrontVsFieldPanel(_SwitchedPanel):
    """Strehl ratio or RMS wavefront error against field angle for each wavelength, with the
    diffraction limit dashed. A hollow marker means part of the light is cut off there."""

    def __init__(self) -> None:
        super().__init__("field angle (deg)", "Strehl ratio", ("Strehl", "RMS wavefront"))
        self.legend = self.plot_widget.getPlotItem().addLegend(offset=(-5, 5))
        self.result: WavefrontVsFieldResult | None = None

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_wavefront_vs_field())

    def show_result(self, result: WavefrontVsFieldResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        self.result = result
        self.redraw()

    def redraw(self) -> None:
        """Draw the last result's Strehl ratio or wavefront error."""
        result = self.result
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.legend.clear()
        if result is None:
            return
        wavefront_error = self.second_chosen
        plot.setLabel("left", "RMS wavefront (waves)" if wavefront_error else "Strehl ratio")
        if result.unavailable_reason:
            plot.setTitle("No diffraction image (hover for why)", size="10pt")
            self.setToolTip(result.unavailable_reason)
            return
        values = result.rms_waves if wavefront_error else result.strehl
        limit = DIFFRACTION_LIMIT_RMS_WAVES if wavefront_error else DIFFRACTION_LIMIT_STREHL
        plot.addLine(y=limit, pen=pg.mkPen(palette.AIRY, style=Qt.PenStyle.DashLine))
        colours = palette.curve_colours(result.wavelengths_nm)
        for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
            if not np.isfinite(values[row]).any():
                continue  # nothing to draw (pyqtgraph cannot find the bounds of NaN alone)
            brushes = [
                pg.mkBrush(palette.PAPER if cut else colour) for cut in result.vignetted[row]
            ]
            plot.plot(
                result.angles_deg,
                values[row],
                pen=pg.mkPen(colour, width=1.5),
                symbol=CURVE_SYMBOLS[row % len(CURVE_SYMBOLS)],
                symbolSize=6,
                symbolBrush=brushes,
                symbolPen=pg.mkPen(colour),
                name=f"{wavelength:g} nm",
                connect="finite",
            )
        plot.setXRange(0, result.angles_deg[-1], padding=0.02)
        if wavefront_error:
            finite = values[np.isfinite(values)]
            top = max(float(finite.max(initial=0.0)), limit)
            plot.setYRange(0, 1.25 * top, padding=0)
        else:
            plot.setYRange(0, 1.35, padding=0)  # head room for the legend
        against = " (against a plane wave)" if result.collimated else ""
        plot.setTitle(f"{field_name(result.field_index)} swung{against}", size="10pt")
        self.setToolTip("\n".join(result.notes))
