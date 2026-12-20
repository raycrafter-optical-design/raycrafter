"""The plots of the wavefront: the point spread function (#49), the image quality against
field angle (the RMS spot radius, RMS wavefront error or Strehl ratio, #47, #345), the OPD fan
and the wavefront map (#346).

Each panel's ``refresh`` computes its analysis (``raycrafter.core.wavefront``) on the model
and draws it. The main window calls it only for a panel that is showing, once changes have
settled, never during a drag. The pictures are those of the report
(``raycrafter.report.wavefront_figures``).
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QThread, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QHBoxLayout,
    QLabel,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.light_sheet import (
    LightSheetPlan,
    LightSheetResult,
    LightSheetStopped,
    finish_light_sheet,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import circle_outline, field_name, psf_levels, psf_text
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_STREHL
from raycrafter.core.wavefront_map import OpdFanResult, WavefrontMapResult
from raycrafter.core.wavefront_results import PsfResult, WavefrontVsFieldResult
from raycrafter.gui.light_sheet_plot import LightSheetPlot
from raycrafter.gui.style import SquareView, add_legend, label_axes_inside, plot_choices, style_plot
from raycrafter.gui.sweep_panels import RmsVsFieldPanel
from raycrafter.report.wavefront_figures import DIFFRACTION_LIMIT_RMS_WAVES

CURVE_SYMBOLS = ("o", "s", "t1", "d", "t")  # one for each wavelength, in turn


class _SwitchedPanel(QWidget):
    """A plot with two heading buttons that choose how it is drawn."""

    def __init__(self, x_label: str, y_label: str, choices: tuple[str, str]) -> None:
        super().__init__()
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, x_label, y_label)
        buttons = QButtonGroup(self)
        self.heading_controls = plot_choices(buttons, choices)
        self.first_button, self.second_button = buttons.buttons()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.plot_widget, stretch=1)
        self.first_button.toggled.connect(lambda _checked: self.redraw())

    @property
    def second_chosen(self) -> bool:
        """True if the second of the two views is chosen."""
        return self.second_button.isChecked()

    def redraw(self) -> None:
        """Draw the last result again, as the buttons now say."""
        raise NotImplementedError


class _LightSheetWorker(QThread):
    """Works out a prepared light sheet beside the window's own work: a fast, aberrated focus
    takes seconds (``light_sheet.finish_light_sheet``, plain numpy, no Optiland)."""

    def __init__(self, plan: LightSheetPlan, parent: QWidget) -> None:
        super().__init__(parent)
        self.plan = plan
        self.result: LightSheetResult | None = None  # None if stopped

    def run(self) -> None:
        """Work it out, unless asked to stop (``requestInterruption``)."""
        try:
            self.result = finish_light_sheet(self.plan, self.isInterruptionRequested)
        except LightSheetStopped:
            self.result = None


class PsfPanel(_SwitchedPanel):
    """The PSF face-on, linear or logarithmic, with the Airy radius dashed. The title gives the
    Strehl ratio; hover for the other numbers.

    At the line focus of a cylindrical lens it shows instead the light sheet's thickness along
    the light (``LightSheetPlot``, #439), the Linear and Log buttons greyed. That is worked out
    on a thread of its own (``_LightSheetWorker``), so the window stays responsive meanwhile."""

    def __init__(self) -> None:
        super().__init__("x (µm)", "y (µm)", ("Linear", "Log"))
        # The PSF's plot and the light sheet's take turns in the same place.
        self.light_sheet_plot = LightSheetPlot()
        self.pictures = QStackedWidget()
        layout = self.layout()
        layout.removeWidget(self.plot_widget)
        self.pictures.addWidget(self.plot_widget)
        self.pictures.addWidget(self.light_sheet_plot)
        layout.addWidget(self.pictures, stretch=1)
        self.plot_widget.getPlotItem().setAspectLocked(True)
        SquareView(self.plot_widget)  # the axes against the black square
        label_axes_inside(self.plot_widget, "x (µm)", "y (µm)", palette.ON_DARK, fill=None)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.image.setColorMap(pg.colormap.get("inferno", source="matplotlib"))
        self.result: PsfResult | None = None
        self._worker: _LightSheetWorker | None = None

    def refresh(self, model: OpticalModel) -> None:
        """Compute the selected field's PSF and draw it; at a line focus, start working out its
        light sheet, which is drawn when done."""
        self.stop_light_sheet()
        plan = model.prepare_light_sheet()
        if plan.result.unavailable_reason:
            self.show_result(model.compute_psf())
            return
        self.result = None
        self.pictures.setCurrentWidget(self.light_sheet_plot)
        self.heading_controls.setEnabled(False)
        self.setToolTip("")
        self.light_sheet_plot.show_working()
        worker = _LightSheetWorker(plan, self)
        worker.finished.connect(lambda: self._on_light_sheet_finished(worker))
        self._worker = worker
        worker.start()

    def _on_light_sheet_finished(self, worker: _LightSheetWorker) -> None:
        # Its "finished" signal can arrive after another has replaced it: only the latest is
        # drawn.
        if worker is not self._worker:
            return
        self._worker = None
        worker.deleteLater()
        if worker.result is not None:
            self.show_light_sheet(worker.result)

    def stop_light_sheet(self) -> None:
        """Stop working out a light sheet (a change, or the window closing), waiting for it."""
        worker, self._worker = self._worker, None
        if worker is not None:
            worker.requestInterruption()
            worker.wait()
            worker.deleteLater()

    def wait_for_light_sheet(self) -> None:
        """Wait until the light sheet being worked out is drawn (for tests and scripts)."""
        worker = self._worker
        if worker is not None:
            worker.wait()
            self._on_light_sheet_finished(worker)

    def show_light_sheet(self, sheet: LightSheetResult) -> None:
        """Draw a light sheet's thickness in place of the PSF (#439)."""
        self.result = None
        self.pictures.setCurrentWidget(self.light_sheet_plot)
        self.heading_controls.setEnabled(False)
        self.setToolTip("")
        self.light_sheet_plot.show_result(sheet)

    def show_result(self, result: PsfResult) -> None:
        """Draw a PSF; with none, the title says why."""
        self.result = result
        self.pictures.setCurrentWidget(self.plot_widget)
        self.heading_controls.setEnabled(True)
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


class WavefrontVsFieldPanel(pg.PlotWidget):
    """Strehl ratio or RMS wavefront error (``wavefront_error``) against field angle for each
    wavelength, with the diffraction limit dashed. A hollow marker means part of the light is
    cut off there. Shown in the "Quality" tab (``QualityVsFieldPanel``)."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "Strehl ratio")
        self.legend = add_legend(self.getPlotItem(), offset=(-5, 5))
        self.result: WavefrontVsFieldResult | None = None
        self.wavefront_error = False  # draw the RMS wavefront error, not the Strehl ratio

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_wavefront_vs_field())

    def show_result(self, result: WavefrontVsFieldResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        self.result = result
        self.redraw()

    def show_wavefront_error(self, wavefront_error: bool) -> None:
        """Draw the last result's RMS wavefront error (True) or Strehl ratio (False)."""
        self.wavefront_error = wavefront_error
        self.redraw()

    def redraw(self) -> None:
        """Draw the last result's Strehl ratio or wavefront error."""
        result = self.result
        plot = self.getPlotItem()
        plot.clear()
        self.legend.clear()
        if result is None:
            return
        wavefront_error = self.wavefront_error
        plot.setLabel("left", "RMS wavefront (waves)" if wavefront_error else "Strehl ratio")
        plot.setLabel("bottom", result.angle_label)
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
        plot.setTitle(
            f"{field_name(result.field_index)} swung{against}" if against else None, size="10pt"
        )
        if not against:
            plot.setLabel("bottom", f"{result.angle_label} · {field_name(result.field_index)}")
        self.setToolTip("\n".join(result.notes))


# The views of the "Quality" tab, in the order of its buttons.
QUALITY_VIEWS = ("RMS spot", "RMS wavefront", "Strehl")


class QualityVsFieldPanel(QWidget):
    """The "Quality" tab (#345): how good the image is across the field, as the RMS spot
    radius, the RMS wavefront error or the Strehl ratio against field angle, chosen by three
    buttons above the plot.

    The RMS spot radius (``sweep_panels.RmsVsFieldPanel``) and the wavefront sweep (both of the
    others, ``WavefrontVsFieldPanel``) are separate analyses: ``refresh`` computes only the one
    shown, and switching to the other emits ``settings_changed`` if it is out of date, so that
    the window computes it.
    """

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.rms_panel = RmsVsFieldPanel()
        self.wavefront_panel = WavefrontVsFieldPanel()
        self.plots = (self.rms_panel, self.wavefront_panel)
        self.stack = QStackedWidget()
        for plot_widget in self.plots:
            self.stack.addWidget(plot_widget)
        # Whether each analysis is out of date (the design changed since it was drawn).
        self.stale = {self.rms_panel: True, self.wavefront_panel: True}

        self.buttons = QButtonGroup(self)
        self.heading_controls = plot_choices(self.buttons, QUALITY_VIEWS)
        self.buttons.idToggled.connect(self._on_toggled)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.stack, stretch=1)

    @property
    def view(self) -> str:
        """The view chosen, one of ``QUALITY_VIEWS``."""
        return QUALITY_VIEWS[self.buttons.checkedId()]

    def choose(self, view: str) -> None:
        """Show one of ``QUALITY_VIEWS``, as if its button were clicked."""
        self.buttons.button(QUALITY_VIEWS.index(view)).setChecked(True)

    def shown_plot(self) -> pg.PlotWidget:
        """The plot of the chosen view."""
        return self.rms_panel if self.view == "RMS spot" else self.wavefront_panel

    def refresh(self, model: OpticalModel) -> None:
        """Compute the chosen view's analysis and draw it; the other is now out of date."""
        shown = self.shown_plot()
        shown.refresh(model)
        for plot_widget in self.plots:
            self.stale[plot_widget] = plot_widget is not shown

    def _on_toggled(self, _number: int, chosen: bool) -> None:
        """A button was ticked or unticked: show the view of the one ticked."""
        if chosen:
            self._show_view()

    def _show_view(self) -> None:
        """Bring the chosen view's plot to the front; ask for it if it is out of date."""
        shown = self.shown_plot()
        self.wavefront_panel.show_wavefront_error(self.view == "RMS wavefront")
        self.stack.setCurrentWidget(shown)
        if self.stale[shown]:
            self.settings_changed.emit()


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
        self.legend = add_legend(self.tangential_plot.getPlotItem(), offset=(5, 5))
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
            self.setProperty("headingValue", "")
            self.title.show()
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
        self.setProperty("headingValue", self.title.text().split(": ")[-1])
        self.title.hide()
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
    The map is drawn as traced (nothing removed); the title gives its peak-to-valley and its
    RMS about the mean (piston removed, tilt kept); hover for the RMS without tilt too."""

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
