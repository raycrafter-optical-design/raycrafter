"""The analysis plots below the side view: spot, through-focus, MTF, ray fan, field curvature
and distortion.

Each panel has a ``show_result`` method that draws one result object from
``raycrafter.core.analysis`` (or ``raycrafter.core.distortion``). Most panels are a single
pyqtgraph plot widget. The panels do no optics themselves.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QHBoxLayout,
    QRadioButton,
    QStackedWidget,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.analysis import (
    FastTrace,
    RayFanResult,
    airy_radius,
)
from raycrafter.core.beam_profile import airy_name
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.focus_curves import (
    FIELD_CURVATURE_MAX_ANGLE,
    FieldCurvatureResult,
    ThroughFocusResult,
)
from raycrafter.core.light_guide_image import CoreImage
from raycrafter.core.mtf import MtfResult
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    distortion_limit_percent,
    distortion_title,
    field_curvature_axis,
    field_name,
    grid_polylines,
    largest_magnitude,
    ray_fan_limit_um,
    rms_radius_text,
    spot_view_half_width_um,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import PLOT_MIN_SIZE_PX, style_plot

TITLE_SIZE = "11pt"


def make_tabs(tabs: list[tuple[str, QWidget]]) -> QTabWidget:
    """A tab widget from (label, plot widget) pairs, with the minimum plot size set."""
    tab_widget = QTabWidget()
    tab_bar = tab_widget.tabBar()
    tab_bar.setExpanding(False)
    tab_bar.setDrawBase(False)

    # Tab labels must never be shortened with "...", so eliding is off. In a window too narrow
    # for every label the bar gets scroll arrows: without them its full width would set the
    # narrowest the window can be, which was wider than some laptop screens. (The font size is
    # set on QTabBar itself in the style sheet, not on QTabBar::tab, so the width Qt reserves
    # for a tab is computed from the same font that is painted.)
    tab_bar.setElideMode(Qt.TextElideMode.ElideNone)
    tab_bar.setUsesScrollButtons(True)
    for label, plot_widget in tabs:
        plot_widget.setMinimumSize(*PLOT_MIN_SIZE_PX)
        tab_widget.addTab(plot_widget, label)
    return tab_widget


def note_on_tabs(tab_widget: QTabWidget, panels: list[QWidget], note: str) -> None:
    """Give the tabs of these panels ``note`` as their tooltip, where they are not greyed out
    (a greyed-out tab keeps its reason); an empty note clears it."""
    for panel in panels:
        index = tab_widget.indexOf(panel)
        if index >= 0 and tab_widget.isTabEnabled(index):
            tab_widget.setTabToolTip(index, note)


def grey_out_tabs(tab_widget: QTabWidget, reasons: dict[QWidget, str]) -> None:
    """Grey out the tabs of these plots that have a reason (shown as the tab's tooltip), and
    enable those with none. If the tab in front is greyed out, the first enabled one comes
    to the front."""
    shown = tab_widget.currentWidget()
    # Qt moves off a tab as it is disabled, so the choice is made afterwards, and quietly.
    tab_widget.blockSignals(True)
    for plot_widget, reason in reasons.items():
        index = tab_widget.indexOf(plot_widget)
        if index >= 0:
            tab_widget.setTabEnabled(index, not reason)
            tab_widget.setTabToolTip(index, reason)
    enabled = [index for index in range(tab_widget.count()) if tab_widget.isTabEnabled(index)]
    front = tab_widget.indexOf(shown)
    if front not in enabled and enabled:
        front = enabled[0]
    tab_widget.setCurrentIndex(front)
    tab_widget.blockSignals(False)
    if tab_widget.currentWidget() is not shown:
        tab_widget.currentChanged.emit(front)  # so the newly shown plot is computed


def airy_note_item() -> pg.TextItem:
    """An empty label for the bottom left corner of a face-on plot with an Airy circle."""
    return pg.TextItem(color=palette.AIRY, anchor=(0, 1))


def show_airy_note(item: pg.TextItem, note: str, half_width: float) -> None:
    """Put what must be said of the Airy circle (``beam_profile.airy_note``; "" for nothing)
    in the bottom left corner of a plot that reaches ``half_width`` from its centre."""
    item.setText(f"Airy circle: {note}" if note else "")
    item.setPos(-half_width, -half_width)


class SpotPanel(pg.PlotWidget):
    """Spot diagram of every field, each centred on its own centroid and drawn in the field's
    colour, with the selected field's Airy disk dashed.

    The selected field's spot is drawn on top, so it is never hidden by the others.
    """

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "x (um)", "y (um)")
        plot = self.getPlotItem()
        plot.setAspectLocked(True)
        plot.addLine(x=0, pen=pg.mkPen(palette.ZERO_LINE))
        plot.addLine(y=0, pen=pg.mkPen(palette.ZERO_LINE))
        self.airy_curve = pg.PlotCurveItem(
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine)
        )
        plot.addItem(self.airy_curve)
        self.airy_note = airy_note_item()
        plot.addItem(self.airy_note, ignoreBounds=True)
        self.field_scatters: list[pg.ScatterPlotItem] = []  # one per field

    def show_result(self, fast_trace: FastTrace, colours: list[str], airy_note: str = "") -> None:
        """Draw every field's spot (micrometres about its centroid), the Airy disk and RMS.

        Parameters
        ----------
        fast_trace : FastTrace
            The spots, one per field.
        colours : list of str
            Each field's hex colour (``core.field_colours.field_colours``).
        airy_note : str, optional
            What to say of the Airy circle (``core.beam_profile.airy_note``).
        """
        self._match_scatter_count(len(fast_trace.spots))
        selected_index = fast_trace.selected_field_index
        for index, (spot, colour, scatter) in enumerate(
            zip(fast_trace.spots, colours, self.field_scatters)
        ):
            scatter.setData(spot.x * 1000.0, spot.y * 1000.0, brush=pg.mkBrush(colour))
            scatter.setZValue(10 if index == selected_index else 5)

        spot = fast_trace.spot
        airy = airy_radius(spot)
        if airy is None:
            self.airy_curve.setData([], [])
        else:
            airy_um = airy * 1000.0
            angles = np.linspace(0.0, 2.0 * np.pi, 120)
            self.airy_curve.setData(airy_um * np.cos(angles), airy_um * np.sin(angles))

        half_width = spot_view_half_width_um(fast_trace.spots, spot)
        plot = self.getPlotItem()
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        show_airy_note(self.airy_note, airy_note if airy is not None else "", half_width)

        # With several fields, the title names the selected one, in its colour.
        if not spot.has_light:
            title = "No light reaches the image plane"
        else:
            title = f"RMS radius {rms_radius_text(spot)}"
        if len(colours) > 1:
            colour = colours[selected_index]
            title = f'<span style="color:{colour}">{field_name(selected_index)}: {title}</span>'
        plot.setTitle(title, size="10pt")

    def show_core_image(self, image: CoreImage, colour_of: dict[float, str], note: str) -> None:
        """Draw a light guide's core as imaged (#330): every ray in its place about the image's
        centroid, in its wavelength's colour (``colour_of``, by nm), with its RMS radius. There
        is no Airy disk: the core is not a point. ``note`` follows the title (e.g. that the
        image is a quick one of a few of its points)."""
        wavelengths = sorted(colour_of)
        self._match_scatter_count(len(wavelengths))
        for wavelength, scatter in zip(wavelengths, self.field_scatters, strict=True):
            mine = image.wavelength_nm == wavelength
            scatter.setData(
                image.x_um[mine], image.y_um[mine], brush=pg.mkBrush(colour_of[wavelength])
            )
            scatter.setZValue(5)
        self.airy_curve.setData([], [])
        show_airy_note(self.airy_note, "", 1.0)
        if image.has_light:
            reach = float(np.max(np.hypot(image.x_um, image.y_um))) if image.x_um.size else 1.0
            half_width = max(reach * 1.1, 1.0)
            title = f"Image of the core: RMS radius {image.rms_radius_um:.4g} µm"
        else:
            half_width = 1.0
            title = "No light reaches the image plane"
        plot = self.getPlotItem()
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        plot.setTitle(f"{title}{note}", size="10pt")

    def _match_scatter_count(self, field_count: int) -> None:
        """Add or remove scatter items so there is one per field."""
        plot = self.getPlotItem()
        while len(self.field_scatters) < field_count:
            scatter = pg.ScatterPlotItem(size=5, pen=None)
            plot.addItem(scatter)
            self.field_scatters.append(scatter)
        while len(self.field_scatters) > field_count:
            plot.removeItem(self.field_scatters.pop())


class ThroughFocusPanel(pg.PlotWidget):
    """RMS spot radius of the selected field against image plane position.

    Green is the current image plane, the dotted blue line the best focus and the dashed
    grey line the Airy radius. With no focus to show, the title says why (hover for it).
    """

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "image plane offset (mm)", "RMS radius (um)")
        plot = self.getPlotItem()
        plot.setTitle("Through-focus RMS radius", size=TITLE_SIZE)
        self.image_line = plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        self.best_focus_line = plot.addLine(
            x=0, pen=pg.mkPen(palette.TANGENTIAL, width=1, style=Qt.PenStyle.DotLine)
        )
        self.airy_line = plot.addLine(
            y=0,
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine),
            label="Airy radius",
            labelOpts={"position": 0.12, "color": palette.AIRY},
        )
        self.current_curve = plot.plot(pen=pg.mkPen(palette.TANGENTIAL, width=2))

    def show_result(self, result: ThroughFocusResult) -> None:
        """Draw RMS radius against offset, with the best focus and the Airy radius marked."""
        plot = self.getPlotItem()
        reason = result.unavailable_reason
        _show_availability(self, "Through-focus RMS radius", reason, "No focus (hover for why)")
        for line in (self.image_line, self.best_focus_line):
            line.setVisible(not reason)
        if reason:
            self.current_curve.setData([], [])
            self.airy_line.setVisible(False)
            return
        rms_current_um = result.rms_current * 1000.0
        self.current_curve.setData(result.offsets, rms_current_um, connect="finite")
        curve_maximum_um = largest_magnitude(rms_current_um) or 1.0  # no light: any range

        self.best_focus_line.setValue(result.best_offset)

        # Show the Airy radius line unless it is far above the curve.
        y_maximum_um = curve_maximum_um
        self.airy_line.setVisible(result.airy_radius is not None)
        if result.airy_radius is not None:
            airy_um = result.airy_radius * 1000.0
            self.airy_line.setValue(airy_um)
            self.airy_line.label.setFormat(airy_name(result.airy_note))
            y_maximum_um = max(curve_maximum_um, min(airy_um, 3.0 * curve_maximum_um))

        plot.setXRange(result.offsets[0], result.offsets[-1], padding=0)
        plot.setYRange(0, y_maximum_um * 1.08, padding=0)


class MtfPanel(pg.PlotWidget):
    """Tangential and sagittal MTF, with the diffraction limit of the light that gets through
    (one dashed curve where the two axes agree, else one for each)."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "spatial frequency (cycles/mm)", "modulation")
        plot = self.getPlotItem()
        plot.setTitle("MTF", size=TITLE_SIZE)
        plot.setYRange(0, 1.02, padding=0)
        plot.addLegend(offset=(-5, 5))
        self.limit_curve = plot.plot(
            pen=pg.mkPen(palette.AIRY, width=1.2, style=Qt.PenStyle.DashLine),
            name="diffraction limit",
        )
        self.sagittal_limit_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=1.2, style=Qt.PenStyle.DashLine),
            name="sagittal limit",
        )
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2), name="tangential"
        )
        self.sagittal_curve = plot.plot(pen=pg.mkPen(palette.SAGITTAL, width=2), name="sagittal")

    def show_result(self, mtf: MtfResult, field_position: str) -> None:
        """Draw the MTF curves (or say why there are none).

        ``field_position`` says where the field is, e.g. "+2.5 deg" or "y = +0.50 mm" (see
        ``plot_geometry.field_position_text``).
        """
        # Where the axes agree, one limit in the neutral colour says it all.
        agree = mtf.limits_agree
        limit_colour = palette.AIRY if agree else palette.TANGENTIAL
        self.limit_curve.setPen(pg.mkPen(limit_colour, width=1.2, style=Qt.PenStyle.DashLine))
        self.getPlotItem().legend.getLabel(self.limit_curve).setText(
            "diffraction limit" if agree else "tangential limit"
        )
        self.limit_curve.setData(mtf.frequency, mtf.limit_tangential)
        self.sagittal_limit_curve.setData(
            np.empty(0) if agree else mtf.frequency, np.empty(0) if agree else mtf.limit_sagittal
        )
        legend = self.getPlotItem().legend
        legend.removeItem(self.sagittal_limit_curve)  # does nothing if it is not there
        if not agree:
            legend.addItem(self.sagittal_limit_curve, "sagittal limit")
        self.tangential_curve.setData(mtf.frequency, mtf.tangential)
        self.sagittal_curve.setData(mtf.frequency, mtf.sagittal)
        plot = self.getPlotItem()
        # The long reason as a title would make the plot wider than its panel, pushing the
        # legend's text out of view (#297); it is the tooltip.
        _show_availability(
            self, f"MTF at {field_position}", mtf.unavailable_reason, "No MTF (hover for why)"
        )
        if mtf.unavailable_reason:
            return
        plot.setXRange(0, mtf.frequency[-1], padding=0)


class RayFanPanel(pg.PlotWidget):
    """Image-plane error against pupil coordinate for the tangential and sagittal fans."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "pupil coordinate", "image plane error (um)")
        plot = self.getPlotItem()
        plot.setTitle("Ray fan", size=TITLE_SIZE)
        plot.setXRange(-1, 1, padding=0.02)
        plot.addLegend(offset=(-5, 5))
        plot.addLine(y=0, pen=pg.mkPen(palette.FAINT))
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2), name="tangential"
        )
        self.sagittal_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine), name="sagittal"
        )

    def show_result(self, fan: RayFanResult, field_position: str) -> None:
        """Draw the ray fan (micrometres) of the field at ``field_position`` (as for the MTF)."""
        # Blocked rays are NaN; connect="finite" leaves gaps there instead of failing.
        self.tangential_curve.setData(fan.pupil, fan.tangential_error * 1000.0, connect="finite")
        self.sagittal_curve.setData(
            fan.pupil if fan.sagittal_pupil is None else fan.sagittal_pupil,
            fan.sagittal_error * 1000.0,
            connect="finite",
        )
        plot = self.getPlotItem()
        plot.setTitle(f"Ray fan at {field_position}", size=TITLE_SIZE)

        largest_error_mm = largest_magnitude(fan.tangential_error, fan.sagittal_error)
        limit_um = ray_fan_limit_um(largest_error_mm)
        plot.setYRange(-limit_um, limit_um, padding=0)


class FieldCurvaturePanel(pg.PlotWidget):
    """Best-focus shift against field angle, relative to the image plane."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "focus shift from image plane (um)", "field angle (deg)")
        plot = self.getPlotItem()
        plot.setTitle("Best focus against field angle", size=TITLE_SIZE)
        plot.setYRange(0, FIELD_CURVATURE_MAX_ANGLE, padding=0.02)
        plot.addLegend(offset=(-5, 5))
        plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        self.current_angle_line = plot.addLine(
            y=0, pen=pg.mkPen(palette.FAINT, style=Qt.PenStyle.DashLine)
        )
        self.tangential_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2),
            symbol="o",
            symbolSize=5,
            symbolBrush=palette.TANGENTIAL,
            symbolPen=None,
            name="tangential",
        )
        self.sagittal_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine),
            symbol="s",
            symbolSize=5,
            symbolBrush=palette.SAGITTAL,
            symbolPen=None,
            name="sagittal",
        )

    def show_result(self, curvature: FieldCurvatureResult, field_angle: float) -> None:
        """Draw the curves; a dashed line marks the selected field's angle.

        ``field_angle`` is the angle of the field's chief ray in degrees (for an object point,
        see ``fields.chief_ray_angle_deg``).
        """
        _show_availability(
            self,
            "Best focus against field angle",
            curvature.unavailable_reason,
            "No field curvature (hover for why)",
        )
        self.current_angle_line.setVisible(not curvature.unavailable_reason)
        self.current_angle_line.setValue(abs(field_angle))

        largest_shift = largest_magnitude(curvature.tangential_shift, curvature.sagittal_shift)
        scale, unit, half_range = field_curvature_axis(largest_shift)
        # Angles with too little light are NaN; connect="finite" leaves gaps there.
        self.tangential_curve.setData(
            curvature.tangential_shift * scale, curvature.angles, connect="finite"
        )
        self.sagittal_curve.setData(
            curvature.sagittal_shift * scale, curvature.angles, connect="finite"
        )
        plot = self.getPlotItem()
        plot.setLabel("bottom", f"focus shift from image plane ({unit})")
        plot.setXRange(-half_range, half_range, padding=0)


def _show_availability(panel: pg.PlotWidget, title: str, reason: str, short: str) -> None:
    """Title a plot, or where there is a ``reason`` it shows nothing, say so briefly in the
    title and give the reason on hovering."""
    panel.getPlotItem().setTitle(short if reason else title, size=TITLE_SIZE)
    panel.setToolTip(reason)


class DistortionPanel(QWidget):
    """Grid distortion, or the distortion against object height or field angle.

    The grid shows the undistorted image of a square grid of object points or beam angles
    (grey, dashed) and where its points really land (blue). Two buttons above the plot choose
    which of the two plots shows, and a checkbox locates the image points by spot centroid
    rather than chief ray. For beams a drop-down chooses the rule of the undistorted grid,
    and the curve plot has a curve for each rule. ``settings_changed`` is emitted when the
    box or the drop-down is used: the result must then be computed again.
    """

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.grid_plot = self._build_grid_plot()
        self.height_plot = self._build_height_plot()
        self.plots = (self.grid_plot, self.height_plot)
        self.stack = QStackedWidget()
        for plot_widget in self.plots:
            self.stack.addWidget(plot_widget)

        self.grid_button = QRadioButton("Grid")
        self.height_button = QRadioButton("Against height")
        self.grid_button.setChecked(True)
        view_buttons = QButtonGroup(self)
        view_buttons.addButton(self.grid_button)
        view_buttons.addButton(self.height_button)
        self.grid_button.toggled.connect(
            lambda grid_chosen: self.stack.setCurrentIndex(0 if grid_chosen else 1)
        )
        self.centroid_checkbox = QCheckBox("Spot centroid")
        self.centroid_checkbox.setToolTip(
            "Locate each image point by the centroid of its spot instead of its chief ray"
        )
        self.centroid_checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
        self.mapping_box = CurrentFirstComboBox()
        for mapping, name in MAPPING_NAMES.items():
            self.mapping_box.addItem(name, mapping)
        self.mapping_box.setToolTip(
            "The undistorted grid: f-tan θ (a camera lens) or f-θ (a scan lens)"
        )
        self.mapping_box.currentIndexChanged.connect(lambda _index: self.settings_changed.emit())
        self.mapping_box.hide()  # until a result for beams is shown

        controls = QHBoxLayout()
        controls.addWidget(self.grid_button)
        controls.addWidget(self.height_button)
        controls.addStretch()
        controls.addWidget(self.mapping_box)
        controls.addWidget(self.centroid_checkbox)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        layout.addWidget(self.stack, stretch=1)

    @property
    def reference(self) -> str:
        """How the image points are to be located: ``"chief_ray"`` or ``"centroid"``."""
        return "centroid" if self.centroid_checkbox.isChecked() else "chief_ray"

    @property
    def mapping(self) -> str:
        """The rule of the undistorted grid for beams: ``"f-tan"`` or ``"f-theta"``."""
        return self.mapping_box.currentData()

    def _build_grid_plot(self) -> pg.PlotWidget:
        """The plot of the ideal and real grids, with its two curves."""
        plot_widget = pg.PlotWidget()
        style_plot(plot_widget, "image x (mm)", "image y (mm)")
        plot = plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        self.ideal_curve = plot.plot(
            pen=pg.mkPen(palette.AIRY, width=1, style=Qt.PenStyle.DashLine)
        )
        self.image_curve = plot.plot(pen=pg.mkPen(palette.TANGENTIAL, width=1.5))
        self.image_points = pg.ScatterPlotItem(size=4, pen=None, brush=palette.TANGENTIAL)
        plot.addItem(self.image_points)
        return plot_widget

    def _build_height_plot(self) -> pg.PlotWidget:
        """The plot of distortion (x) against object height or field angle (y)."""
        plot_widget = pg.PlotWidget()
        style_plot(plot_widget, "distortion (%)", "object height (mm)")
        plot = plot_widget.getPlotItem()
        plot.addLine(x=0, pen=pg.mkPen(palette.FAINT))
        self.selected_height_line = plot.addLine(
            y=0, pen=pg.mkPen(palette.FAINT, style=Qt.PenStyle.DashLine)
        )
        self.height_legend = plot.addLegend(offset=(5, 5))
        self.height_curve = plot.plot(
            pen=pg.mkPen(palette.TANGENTIAL, width=2),
            symbol="o",
            symbolSize=4,
            symbolBrush=palette.TANGENTIAL,
            symbolPen=None,
        )
        # The second curve of beams, against f-θ.
        self.theta_curve = plot.plot(
            pen=pg.mkPen(palette.SAGITTAL, width=2, style=Qt.PenStyle.DashLine)
        )
        return plot_widget

    def show_result(self, result: DistortionResult, selected_value: float) -> None:
        """Draw both plots; a dashed line marks the selected field's height (mm) or angle
        (degrees).

        With nothing to show, both are empty and the grid plot's title says why.
        """
        self.mapping_box.setVisible(result.is_angle_field)
        self.height_button.setText("Against angle" if result.is_angle_field else "Against height")
        ideal_x, ideal_y = grid_polylines(result.ideal_x, result.ideal_y)
        self.ideal_curve.setData(ideal_x, ideal_y, connect="finite")
        # Blocked points are NaN; connect="finite" leaves gaps there.
        image_x, image_y = grid_polylines(result.image_x, result.image_y)
        self.image_curve.setData(image_x, image_y, connect="finite")
        reached = np.isfinite(result.image_x) & np.isfinite(result.image_y)
        self.image_points.setData(result.image_x[reached], result.image_y[reached])

        grid_plot = self.grid_plot.getPlotItem()
        grid_plot.setTitle(distortion_title(result), size=TITLE_SIZE)
        grid_plot.setLabel("bottom", result.image_axis_labels[0])
        grid_plot.setLabel("left", result.image_axis_labels[1])
        half_width = largest_magnitude(ideal_x, ideal_y, image_x, image_y) or 1.0
        half_width *= 1.08
        grid_plot.setRange(
            xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0
        )

        angle_field = result.is_angle_field
        self.height_legend.clear()
        first = result.f_tan_percent if angle_field else result.height_distortion_percent
        self.height_curve.setData(first, result.curve_values, connect="finite")
        theta_values = result.curve_values if angle_field else np.empty(0)
        self.theta_curve.setData(result.f_theta_percent, theta_values, connect="finite")
        if angle_field:
            self.height_legend.addItem(self.height_curve, MAPPING_NAMES["f-tan"])
            self.height_legend.addItem(self.theta_curve, MAPPING_NAMES["f-theta"])
        self.selected_height_line.setVisible(result.has_grid)
        self.selected_height_line.setValue(selected_value)
        height_plot = self.height_plot.getPlotItem()
        height_plot.setTitle(
            f"Distortion against {'field angle' if angle_field else 'object height'}",
            size=TITLE_SIZE,
        )
        height_plot.setLabel("left", "field angle (deg)" if angle_field else "object height (mm)")
        limit = distortion_limit_percent(result)
        height_plot.setXRange(-limit, limit, padding=0)
        top = result.curve_values[-1] if result.has_grid else 1.0
        height_plot.setYRange(0, top, padding=0.02)
