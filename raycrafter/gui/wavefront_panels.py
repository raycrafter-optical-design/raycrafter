"""The plots of the wavefront: the point spread function (#49), the Strehl ratio or RMS
wavefront error against field angle (#47), the OPD fan and the wavefront map (#346).

Each panel's ``refresh`` computes its analysis (``raycrafter.core.wavefront``) on the model
and draws it. The main window calls it only for a panel that is showing, once changes have
settled, never during a drag. The pictures are those of the report
(``raycrafter.report.wavefront_figures``).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QRadioButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline, field_name, psf_levels, psf_text
from raycrafter.core.wavefront import (
    DIFFRACTION_LIMIT_STREHL,
    PsfResult,
    WavefrontVsFieldResult,
)
from raycrafter.core.wavefront_map import OpdFanResult, WavefrontMapResult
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


def _peak_to_valley(values: np.ndarray) -> float:
    """The spread (largest less smallest) of the finite values; NaN if there are none."""
    finite = values[np.isfinite(values)]
    return float(np.ptp(finite)) if finite.size else float("nan")


def opd_fan_title(result: OpdFanResult) -> str:
    """The OPD fan's title: the field, and the largest peak-to-valley of any one fan (either
    direction, any wavelength), in waves of that wavelength."""
    spreads = [_peak_to_valley(row) for row in (*result.tangential_waves, *result.sagittal_waves)]
    finite = [spread for spread in spreads if np.isfinite(spread)]
    name = field_name(result.field_index)
    if not finite:
        return f"{name}: no light"
    return f"{name}: P-V {max(finite):.3g} λ"


class OpdFanPanel(QWidget):
    """The optical path difference (waves) along y (tangential, left) and x (sagittal, right)
    of the selected field's pupil, a curve for each wavelength of the design, as Zemax's "OPD
    Fan" (#346). The title gives the largest peak-to-valley of a fan; the web report has the
    larger picture (``report.aberration_figures.draw_opd_fan``)."""

    def __init__(self) -> None:
        super().__init__()
        self.title = QLabel()
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setStyleSheet(f"color: {palette.TEXT}; font-size: 10pt;")
        self.title.setMinimumWidth(1)  # a long reason is cut, never widens the panel
        self.tangential_plot = pg.PlotWidget()
        self.sagittal_plot = pg.PlotWidget()
        style_plot(self.tangential_plot, "pupil y", "OPD (waves)")
        style_plot(self.sagittal_plot, "pupil x", "")
        self.sagittal_plot.getPlotItem().setYLink(self.tangential_plot.getPlotItem())
        for plot_widget, name in (
            (self.tangential_plot, "tangential"),
            (self.sagittal_plot, "sagittal"),
        ):
            plot = plot_widget.getPlotItem()
            plot.setTitle(name, size="9pt", color=palette.TEXT_MUTED)
            plot.setXRange(-1, 1, padding=0.02)
            plot.addLine(y=0, pen=pg.mkPen(palette.FAINT))
        self.legend = self.tangential_plot.getPlotItem().addLegend(offset=(5, 5))
        self.curves: list[pg.PlotDataItem] = []  # all of them, in both plots
        plots = QHBoxLayout()
        plots.setContentsMargins(0, 0, 0, 0)
        plots.setSpacing(2)
        plots.addWidget(self.tangential_plot, stretch=1)
        plots.addWidget(self.sagittal_plot, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.title)
        layout.addLayout(plots, stretch=1)

    def refresh(self, model: OpticalModel) -> None:
        """Compute the selected field's OPD fans and draw them."""
        self.show_result(model.compute_opd_fan())

    def show_result(self, result: OpdFanResult) -> None:
        """Draw the fans; with none, the title says so and the tooltip why."""
        for curve in self.curves:
            curve.getViewBox().removeItem(curve)
        self.curves = []
        self.legend.clear()
        if result.unavailable_reason:
            self.title.setText("No wavefront (hover for why)")
            self.setToolTip(result.unavailable_reason)
            return
        colours = palette.curve_colours(result.wavelengths_nm)
        for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
            for plot_widget, values in (
                (self.tangential_plot, result.tangential_waves[row]),
                (self.sagittal_plot, result.sagittal_waves[row]),
            ):
                if not np.isfinite(values).any():
                    continue  # pyqtgraph cannot find the bounds of NaN alone
                curve = plot_widget.getPlotItem().plot(
                    result.pupil, values, pen=pg.mkPen(colour, width=2), connect="finite"
                )
                self.curves.append(curve)
                if plot_widget is self.tangential_plot and len(result.wavelengths_nm) > 1:
                    self.legend.addItem(curve, f"{wavelength:g} nm")
        every = np.concatenate([result.tangential_waves.ravel(), result.sagittal_waves.ravel()])
        largest = float(np.abs(every[np.isfinite(every)]).max(initial=0.0))
        limit = 1.15 * largest if largest > 0.0 else 0.1
        self.tangential_plot.getPlotItem().setYRange(-limit, limit, padding=0)
        self.title.setText(opd_fan_title(result))
        self.setToolTip("Against a plane wave" if result.collimated else "")


def wavefront_map_title(result: WavefrontMapResult) -> str:
    """The wavefront map's title: the field, its RMS and peak-to-valley in waves."""
    return (
        f"{field_name(result.field_index)}: RMS {result.rms_waves:.2g} λ, "
        f"P-V {result.peak_to_valley_waves:.2g} λ"
    )


class WavefrontMapPanel(pg.PlotWidget):
    """The selected field's optical path difference across its pupil, face-on, blue below the
    chief ray's path and red above, with the pupil's rim, as Zemax's "Wavefront Map" (#346).
    The title gives the RMS and peak-to-valley (nothing removed); hover for the RMS without
    tilt."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "pupil x", "pupil y")
        plot = self.getPlotItem()
        plot.setAspectLocked(True)
        self.colour_map = pg.colormap.get("RdBu_r", source="matplotlib")
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(self.colour_map)
        plot.addItem(self.image)
        plot.plot(*circle_outline(1.0), pen=pg.mkPen(palette.TEXT_MUTED))
        plot.setRange(xRange=(-1.05, 1.05), yRange=(-1.05, 1.05), padding=0)
        self.colour_bar = pg.ColorBarItem(
            colorMap=self.colour_map, interactive=False, width=12, label="OPD (waves)"
        )
        self.colour_bar.setImageItem(self.image, insert_in=plot)

    def refresh(self, model: OpticalModel) -> None:
        """Compute the selected field's wavefront map and draw it."""
        self.show_result(model.compute_wavefront_map())

    def show_result(self, result: WavefrontMapResult) -> None:
        """Draw the map; with none, the title says so and the tooltip why."""
        plot = self.getPlotItem()
        if result.unavailable_reason or result.opd_waves.size == 0:
            self.image.clear()
            plot.setTitle("No wavefront (hover for why)", size="10pt")
            self.setToolTip(result.unavailable_reason)
            return
        largest = float(np.nanmax(np.abs(result.opd_waves))) or 1e-3
        x, y = result.pupil_x, result.pupil_y
        step_x = x[1] - x[0] if x.size > 1 else 0.01
        step_y = y[1] - y[0] if y.size > 1 else 0.01
        # NaN (no light) is drawn transparent.
        self.image.setImage(result.opd_waves, levels=(-largest, largest))
        self.image.setRect(
            QRectF(x[0] - step_x / 2, y[0] - step_y / 2, step_x * x.size, step_y * y.size)
        )
        self.colour_bar.setLevels((-largest, largest))
        plot.setTitle(wavefront_map_title(result), size="10pt")
        notes = [
            f"RMS without tilt {result.rms_without_tilt_waves:.2g} λ, {result.wavelength_nm:g} nm"
        ]
        if result.collimated:
            notes.append("Against a plane wave")
        self.setToolTip("\n".join(notes))
