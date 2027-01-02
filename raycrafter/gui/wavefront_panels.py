"""The plots of the wavefront: the point spread function (#49), the image quality against
field angle (the RMS spot radius, RMS wavefront error or Strehl ratio, #47, #345), the OPD fan
and the wavefront map (#346), and the wavefront's Zernike terms (#504).

Each panel's ``refresh`` computes its analysis (``raycrafter.core.wavefront``) on the model
and draws it. The main window calls it only for a panel that is showing, once changes have
settled, never during a drag. The pictures are those of the report
(``raycrafter.report.wavefront_figures``).
"""

from __future__ import annotations

import html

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
from raycrafter.core.far_field import picture_scale, refocused_text
from raycrafter.core.field_names import field_name, titled, with_scan_line
from raycrafter.core.light_sheet import (
    LightSheetPlan,
    LightSheetResult,
    LightSheetStopped,
    finish_light_sheet,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    circle_outline,
    opd_fan_limit_waves,
    psf_levels,
    psf_text,
    strehl_text,
    without_rounding_waves,
)
from raycrafter.core.strehl_bound import is_known
from raycrafter.core.wavefront import DIFFRACTION_LIMIT_RMS_WAVES, DIFFRACTION_LIMIT_STREHL
from raycrafter.core.wavefront_map import OpdFanResult, WavefrontMapResult
from raycrafter.core.wavefront_results import PsfResult, WavefrontVsFieldResult
from raycrafter.core.zernike import ZernikeResult, zernike_terms, zernike_text
from raycrafter.gui.light_sheet_plot import LightSheetPlot
from raycrafter.gui.own_focus_row import OwnFocusRow
from raycrafter.gui.style import (
    SquareView,
    add_legend,
    label_axes_inside,
    notes_tooltip,
    plot_choices,
    style_plot,
)
from raycrafter.gui.sweep_panels import RmsVsFieldPanel

# In the PSF's picture (#596): short, to stay clear of the x axis's name in a small window.
FAR_FIELD_LINE = "Far field, as an angle"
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
    Strehl ratio; hover for the other numbers. For light that leaves the design parallel it is
    the far field: the axes are angles, and a line in the picture says so (``far_field``, #596).

    At the line focus of a cylindrical lens it shows instead the light sheet's thickness along
    the light (``LightSheetPlot``, #439), the Linear and Log buttons greyed. That is worked out
    on a thread of its own (``_LightSheetWorker``), so the window stays responsive meanwhile."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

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
        self.axis_names = label_axes_inside(
            self.plot_widget, "x (µm)", "y (µm)", palette.ON_DARK, fill=None
        )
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
            # Too aberrated for a picture, the Strehl ratio may still be known to be about 0.
            title = "No diffraction image (hover for why)"
            if is_known(result.strehl_bound):
                strehl = strehl_text(result.strehl, result.strehl_bound)
                # The title is HTML: "<" must be escaped.
                title = html.escape(f"Strehl {strehl}: no diffraction image (hover)")
            plot.setTitle(title, size="10pt")
            self.setToolTip(result.unavailable_reason)
            return
        values, low, high = psf_levels(result.intensity, self.second_chosen)
        self.image.setImage(values, levels=(low, high))
        scale = picture_scale(result)  # µm on the image, or an angle
        for name, label in zip(self.axis_names, (scale.x_label, scale.y_label)):
            name.setText(label)
        step_x, step_y = scale.x[1] - scale.x[0], scale.y[1] - scale.y[0]
        # The rectangle runs from the outer edges of the first and last pixels.
        self.image.setRect(
            QRectF(
                scale.x[0] - step_x / 2,
                scale.y[0] - step_y / 2,
                step_x * scale.x.size,
                step_y * scale.y.size,
            )
        )
        plot.addItem(self.image)
        lines = [] if result.far_field is None else [FAR_FIELD_LINE]
        if np.isfinite(scale.peak[0]):
            circle_x, circle_y = circle_outline(1.0)  # an ellipse of an elliptical beam
            plot.plot(
                scale.peak[0] + scale.airy_half_widths[0] * circle_x,
                scale.peak[1] + scale.airy_half_widths[1] * circle_y,
                pen=pg.mkPen(palette.PAPER, style=Qt.PenStyle.DashLine),
            )
            if result.airy_note:
                lines.append("Equivalent Airy circle")
        if lines:
            note = pg.TextItem("\n".join(lines), color=palette.PAPER, anchor=(0, 1))
            note.setPos(scale.x[0], scale.y[0])
            plot.addItem(note, ignoreBounds=True)
        plot.setRange(
            xRange=(scale.x[0], scale.x[-1]),
            yRange=(scale.y[0], scale.y[-1]),
            padding=0,
        )
        strehl = f"Strehl {result.strehl:.3f}" if np.isfinite(result.strehl) else "Strehl -"
        strehl += refocused_text(result)
        plot.setTitle(titled(self.field_title(result.field_index), strehl), size="10pt")
        self.setToolTip("\n".join([psf_text(result), notes_tooltip(result.notes)]).strip())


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
        plot.setTitle("Against a plane wave" if result.collimated else None, size="10pt")
        line = result.scan_line or field_name(result.field_index)
        plot.setLabel("bottom", with_scan_line(result.angle_label, line))
        self.setToolTip(notes_tooltip(result.notes))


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
        self.own_focus = OwnFocusRow()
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
        layout.addWidget(self.own_focus)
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
        self.own_focus.show_design(model.state)
        shown.refresh(model)
        self._show_sheet()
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
        else:
            self._show_sheet()

    def _show_sheet(self) -> None:
        """Beside the tick box, the spread of the foci of the plot shown."""
        result = self.shown_plot().result
        note = ""  # the RMS spot is the rays', which a thin lens does nothing odd to
        if isinstance(result, WavefrontVsFieldResult):
            note = result.thin_lens_note
        self.own_focus.show_sheet(None if result is None else result.sheet, note)


def _peak_to_valley(values: np.ndarray) -> float:
    """The spread (largest less smallest) of the finite values; NaN if there are none."""
    finite = values[np.isfinite(values)]
    return float(np.ptp(finite)) if finite.size else float("nan")


def opd_fan_value_text(result: OpdFanResult) -> str:
    """The largest peak-to-valley of any one OPD fan (either direction, any wavelength), in waves of
    that wavelength: "P-V 0.25 λ"; or "no light"."""
    spreads = [_peak_to_valley(row) for row in (*result.tangential_waves, *result.sagittal_waves)]
    finite = [spread for spread in spreads if np.isfinite(spread)]
    if not finite:
        return "no light"
    largest = without_rounding_waves(max(finite))
    # 5460, not 5.46e+03, whose width would widen the window
    text = f"{largest:.3g}" if largest < 1000.0 else f"{largest:.0f}"
    return f"P-V {text} λ"


def opd_fan_title(result: OpdFanResult, name: str = "") -> str:
    """The OPD fan's title: the field (``name``, or its number) and ``opd_fan_value_text``."""
    return titled(name or field_name(result.field_index), opd_fan_value_text(result))


class OpdFanPanel(QWidget):
    """The optical path difference (waves) along y (tangential, left) and x (sagittal, right)
    of the selected field's pupil, a curve for each wavelength of the design, as Zemax's "OPD
    Fan" (#346). The title gives the largest peak-to-valley of a fan; the web report has the
    larger picture (``report.aberration_figures.draw_opd_fan``)."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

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
            for plot_widget, pupil, values in (
                (self.tangential_plot, result.pupil, result.tangential_waves[row]),
                (self.sagittal_plot, result.sagittal_pupil, result.sagittal_waves[row]),
            ):
                if not np.isfinite(values).any():
                    continue  # pyqtgraph cannot find the bounds of NaN alone
                curve = plot_widget.getPlotItem().plot(
                    pupil, values, pen=pg.mkPen(colour, width=2), connect="finite"
                )
                self.curves.append(curve)
                if plot_widget is self.tangential_plot and len(result.wavelengths_nm) > 1:
                    self.legend.addItem(curve, f"{wavelength:g} nm")
        every = np.concatenate([result.tangential_waves.ravel(), result.sagittal_waves.ravel()])
        largest = float(np.abs(every[np.isfinite(every)]).max(initial=0.0))
        limit = opd_fan_limit_waves(largest)
        self.tangential_plot.getPlotItem().setYRange(-limit, limit, padding=0)
        self.title.setText(opd_fan_title(result, self.field_title(result.field_index)))
        self.setProperty("headingValue", opd_fan_value_text(result))
        self.title.hide()
        self.setToolTip("Against a plane wave" if result.collimated else "")


def wavefront_map_title(result: WavefrontMapResult, name: str = "") -> str:
    """The wavefront map's title: the field (``name``, or its number), its RMS and peak-to-valley in waves."""
    return titled(
        name or field_name(result.field_index),
        f"RMS {without_rounding_waves(result.rms_waves):.2g} λ, "
        f"P-V {without_rounding_waves(result.peak_to_valley_waves):.2g} λ",
    )


class WavefrontMapPanel(pg.PlotWidget):
    """The selected field's optical path difference across its pupil, face-on, red where it is
    positive and blue where negative (Zemax's sign, #505), with the pupil's rim, as Zemax's
    "Wavefront Map" (#346).
    The map is drawn as traced (nothing removed); the title gives its peak-to-valley and its
    RMS about the mean (piston removed, tilt kept); hover for the RMS without tilt too."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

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
        title = wavefront_map_title(result, self.field_title(result.field_index))
        plot.setTitle(title, size="10pt")
        notes = [
            f"RMS without tilt {result.rms_without_tilt_waves:.2g} λ, {result.wavelength_nm:g} nm"
        ]
        if result.collimated:
            notes.append("Against a plane wave")
        self.setToolTip("\n".join(notes))


# Terms 1 to 4 (piston, tilt, defocus) depend on the reference and on where the evaluation
# plane is, so their bars are muted; the rest are the aberrations proper.
PLACEMENT_TERMS = 4
BAR_WIDTH = 0.7  # of the spacing between bars


class ZernikePanel(QWidget):
    """The selected field's first 21 Zernike coefficients (waves, Noll's order, RMS-normalised,
    as Zemax's "Zernike Standard Coefficients"), one bar for each (#504). The heading gives the
    RMS about the mean; the line below, what the 21 terms leave out and the wavelength. Hover over a bar for its
    name and value. The web report has the triangle of the shapes too
    (``report.aberration_figures``)."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

    def __init__(self) -> None:
        super().__init__()
        self.result: ZernikeResult | None = None
        self.title = QLabel()
        self.title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.title.setStyleSheet(f"color: {palette.TEXT}; font-size: 10pt;")
        self.title.setMinimumWidth(1)  # a long reason is cut, never widens the panel
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, "Noll index j", "coefficient (waves)")
        plot = self.plot_widget.getPlotItem()
        plot.showGrid(x=False, y=True, alpha=0.15)
        plot.addLine(y=0, pen=pg.mkPen(palette.TEXT_MUTED))
        indices = [term.noll_index for term in zernike_terms()]
        plot.getAxis("bottom").setTicks(
            [[(j, str(j)) for j in indices if j % 2 or j <= PLACEMENT_TERMS], []]
        )
        plot.setXRange(0.4, indices[-1] + 0.6, padding=0)
        self.bars: list[pg.BarGraphItem] = []
        # The note's row is kept while it is empty, so the plot never moves.
        self.note = QLabel(" ")
        self.note.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.note.setStyleSheet(f"color: {palette.TEXT_MUTED}; font-size: 9pt;")
        self.note.setMinimumWidth(1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.title)
        layout.addWidget(self.plot_widget, stretch=1)
        layout.addWidget(self.note)
        self.plot_widget.scene().sigMouseMoved.connect(self._show_bar_under_pointer)

    @property
    def plots(self) -> list[pg.PlotWidget]:
        """The plot, for the window's fading of stale plots."""
        return [self.plot_widget]

    def refresh(self, model: OpticalModel) -> None:
        """Compute the selected field's Zernike terms and draw them."""
        self.show_result(model.compute_zernike())

    def show_result(self, result: ZernikeResult) -> None:
        """Draw the bars; with none, the title says so and the tooltip why."""
        self.result = result
        self.plot_widget.setToolTip("")  # a bar's, which would hide the reason
        plot = self.plot_widget.getPlotItem()
        for bars in self.bars:
            plot.removeItem(bars)
        self.bars = []
        if result.unavailable_reason:
            self.setProperty("headingValue", "")
            self.title.show()
            self.title.setText("No Zernike terms (hover for why)")
            self.note.setText(" ")
            self.setToolTip(result.unavailable_reason)
            return
        values = result.coefficients_waves
        indices = np.arange(1, values.size + 1)
        for chosen, colour in (
            (indices <= PLACEMENT_TERMS, palette.TEXT_MUTED),
            (indices > PLACEMENT_TERMS, palette.ACCENT),
        ):
            bars = pg.BarGraphItem(
                x=indices[chosen],
                height=values[chosen],
                width=BAR_WIDTH,
                brush=pg.mkBrush(colour),
                pen=pg.mkPen(None),
            )
            plot.addItem(bars)
            self.bars.append(bars)
        largest = max(float(np.abs(values).max(initial=0.0)), 1e-3)
        plot.setYRange(-1.1 * largest, 1.1 * largest, padding=0)
        self.title.setText(titled(self.field_title(result.field_index), zernike_text(result)))
        self.setProperty("headingValue", f"RMS {without_rounding_waves(result.rms_waves):.2g} λ")
        self.title.hide()
        notes = [f"residual {result.residual_rms_waves:.1g} λ", f"{result.wavelength_nm:g} nm"]
        if result.collimated:
            notes.append("against a plane wave")
        self.note.setText(", ".join(notes))
        self.setToolTip("")

    def _show_bar_under_pointer(self, scene_point) -> None:
        """Name the bar under the pointer in the plot's tooltip: "Z11 Spherical: -0.012 λ"."""
        result = self.result
        if result is None or result.unavailable_reason:
            self.plot_widget.setToolTip("")
            return
        view = self.plot_widget.getPlotItem().getViewBox()
        x = view.mapSceneToView(scene_point).x()
        index = int(round(x))
        if not 1 <= index <= result.coefficients_waves.size or abs(x - index) > BAR_WIDTH / 2:
            self.plot_widget.setToolTip("")
            return
        term = zernike_terms()[index - 1]
        value = result.coefficients_waves[index - 1]
        self.plot_widget.setToolTip(f"Z{term.noll_index} {term.name}: {value:.3g} λ")
