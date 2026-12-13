"""The plots of the whole field of view: footprint (with the distortion), RMS spot and
vignetting against field angle, and the back aperture.

Each panel's ``refresh`` computes its analysis (``raycrafter.core.field_sweep``) on the
model and draws it. These analyses trace many fields, so the main window calls ``refresh``
only for a panel that is showing, once changes have settled, never during a drag. The
pictures are those of the report (``raycrafter.report.figures``).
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
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.distortion import DistortionResult, ideal_at_angles
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult, RmsVsFieldResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    MAPPING_NAMES,
    back_aperture_text,
    back_aperture_view_half_width_mm,
    circle_outline,
    detector_fraction_text,
    detector_outline,
    distortion_title,
    field_name,
    field_of_view_text,
    footprint_view_half_width_mm,
    grid_polylines,
    largest_magnitude,
    power_angles_deg,
    power_axis_label,
    power_curves,
    power_text,
    unaimable_sweep_text,
    vignetting_curves,
    vignetting_notes,
    vignetting_text,
)
from raycrafter.core.state import Detector
from raycrafter.core.vignetting import VignettingResult
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import style_plot

NO_BACK_APERTURE_TITLE = "Right-click a lens or aperture: Back aperture"
CURVE_SYMBOLS = ("o", "s", "t1", "d", "t")  # one for each wavelength, in turn


def _plain_plot(x_label: str, y_label: str) -> pg.PlotWidget:
    """A plot in the shared style, whose axes are never rescaled with "(x0.001)"."""
    widget = pg.PlotWidget()
    style_plot(widget, x_label, y_label)
    return widget


def _square_range(plot: pg.PlotItem, half_width: float) -> None:
    plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)


class FootprintPanel(QWidget):
    """The "Field of view" tab: the image plane face-on, at true positions, with the
    distortion of the image (#345).

    Drawn: the fields in their colours; the chief ray of the selected field scanned up and
    down (a line, its ends labelled with their angles) and over x and y (the blue grid, a point
    at each chief ray); the selected field's spot redrawn at each angle of the up-and-down scan
    (grey spots); under the grid, the ideal (undistorted) image of its crossings as small muted
    points (``distortion.ideal_at_angles``; a second set of lines confused the plot, Rob 261213);
    and the detector's outline. The title gives the field of view and the largest distortion.

    Above the plot, for beams, a drop-down chooses the rule of the undistorted image (f-tan θ
    or f-θ), and a box locates the image points by spot centroid instead of chief ray; they
    apply to the distortion here and in the "Curv./dist." tab.
    ``settings_changed`` is emitted when either is used: the distortion must be computed again.
    """

    settings_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, "x (mm)", "y (mm)")
        self.plot_widget.getPlotItem().setAspectLocked(True)

        self.centroid_checkbox = QCheckBox("Spot centroid")
        self.centroid_checkbox.setToolTip("Distortion of the spots' centroids, not chief rays")
        self.centroid_checkbox.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # keys stay with the bench
        self.centroid_checkbox.toggled.connect(lambda _checked: self.settings_changed.emit())
        self.mapping_box = CurrentFirstComboBox()
        for mapping, name in MAPPING_NAMES.items():
            self.mapping_box.addItem(name, mapping)
        self.mapping_box.setToolTip("Undistorted image: f-tan θ (camera) or f-θ (scan lens)")
        self.mapping_box.currentIndexChanged.connect(lambda _index: self.settings_changed.emit())
        # Only beams have a choice of rule; its room is kept so that nothing moves (CLAUDE.md).
        policy = self.mapping_box.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.mapping_box.setSizePolicy(policy)
        self.mapping_box.hide()

        controls = QHBoxLayout()
        controls.setContentsMargins(0, 0, 0, 0)
        controls.addStretch()
        controls.addWidget(self.mapping_box)
        controls.addWidget(self.centroid_checkbox)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        layout.addWidget(self.plot_widget, stretch=1)

    @property
    def reference(self) -> str:
        """How the image points are located for the distortion: ``"chief_ray"`` or
        ``"centroid"``."""
        return "centroid" if self.centroid_checkbox.isChecked() else "chief_ray"

    @property
    def mapping(self) -> str:
        """The rule of the undistorted image for beams: ``"f-tan"`` or ``"f-theta"``."""
        return self.mapping_box.currentData()

    def refresh(self, model: OpticalModel, with_distortion: bool = True) -> None:
        """Compute the footprint of the model's design, and its distortion unless
        ``with_distortion`` is False (it does not apply to the design), and draw them."""
        # The detector is on the image plane: not drawn at a separate evaluation plane (#245).
        detector = model.state.detector if model.evaluation_z() is None else None
        footprint = model.compute_footprint()
        distortion = (
            model.compute_distortion(self.reference, self.mapping) if with_distortion else None
        )
        ideal = None
        if distortion is not None and footprint.grid_angles_deg.size:
            # The angles each grid point was traced at, not the nominal grid: a beam leaning
            # in x is swung along its lean, so its rows sit lower than the grid's y angles.
            angles = footprint.grid_field_angles_deg
            ideal = ideal_at_angles(
                model.evaluated_state(), distortion, angles[..., 0], angles[..., 1]
            )
        self.show_result(footprint, field_colours(model.state), detector, distortion, ideal)

    def show_result(
        self,
        result: FootprintResult,
        colours: list[str],
        detector: Detector | None,
        distortion: DistortionResult | None = None,
        ideal: tuple[np.ndarray, np.ndarray] | None = None,
    ) -> None:
        """Draw a footprint; with no scan, the fields alone, and the title says why.

        ``distortion`` gives the title's largest distortion; ``ideal`` the undistorted image of
        the grid (x and y in mm from the on-axis field's point, ``ideal_at_angles``).
        """
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.ideal_points: pg.ScatterPlotItem | None = None
        self.mapping_box.setVisible(distortion is not None and distortion.is_angle_field)
        if not result.unavailable_reason:
            grid = result.grid_chief_ray_points
            # Under the grid: where its crossings would be with no distortion. Over them: the
            # grid through the chief rays, a point at each (Rob 261213).
            self.ideal_points = self._draw_ideal_grid(plot, grid, ideal)
            grid_x, grid_y = grid_polylines(grid[..., 0], grid[..., 1])
            plot.plot(grid_x, grid_y, pen=pg.mkPen(palette.TANGENTIAL), connect="finite")
            plot.addItem(
                pg.ScatterPlotItem(
                    x=grid[..., 0].ravel(),
                    y=grid[..., 1].ravel(),
                    size=4,
                    pen=None,
                    brush=palette.TANGENTIAL,
                )
            )
            scan_x = np.concatenate([spot.drawn_position_x for spot in result.scan_spots])
            scan_y = np.concatenate([spot.drawn_position_y for spot in result.scan_spots])
            plot.addItem(
                pg.ScatterPlotItem(x=scan_x, y=scan_y, size=2, pen=None, brush=palette.AIRY)
            )
            chief_x, chief_y = result.scan_chief_ray_points.T
            plot.plot(chief_x, chief_y, pen=pg.mkPen(palette.AIRY), connect="finite")
            for end in (0, -1):  # label the two ends of the scan with their angles
                if np.isfinite(chief_y[end]):
                    label = pg.TextItem(
                        f"{result.angles_deg[end]:+.4g}°", color=palette.TEXT, anchor=(-0.2, 0.5)
                    )
                    label.setPos(chief_x[end], chief_y[end])
                    plot.addItem(label, ignoreBounds=True)

        for spot, point, colour in zip(result.field_spots, result.field_chief_ray_points, colours):
            plot.addItem(
                pg.ScatterPlotItem(
                    x=spot.drawn_position_x, y=spot.drawn_position_y, size=4, pen=None, brush=colour
                )
            )
            if np.isfinite(point).all():
                plot.addItem(
                    pg.ScatterPlotItem(
                        x=[point[0]], y=[point[1]], size=11, pen=pg.mkPen(colour), brush=None
                    )
                )
        if detector is not None:
            plot.plot(*detector_outline(detector), pen=pg.mkPen(palette.DETECTOR, width=2))

        _square_range(plot, footprint_view_half_width_mm(result, detector))
        title = field_of_view_text(result)
        if not result.unavailable_reason:
            title = f"Field of view {title}"
        if distortion is not None:
            title += f"<br>{distortion_title(distortion)}"
        plot.setTitle(title, size="10pt")
        self.plot_widget.setToolTip(unaimable_sweep_text(result.unaimable_angles_deg))

    @staticmethod
    def _draw_ideal_grid(
        plot: pg.PlotItem, grid: np.ndarray, ideal: tuple[np.ndarray, np.ndarray] | None
    ) -> pg.ScatterPlotItem | None:
        """Mark the undistorted image of the grid's crossings with small points, placed on
        where the field on the axis lands (the grid's middle point); the item, or None if
        there is none to draw."""
        if ideal is None or grid.shape[0] % 2 == 0:
            return None
        middle = grid.shape[0] // 2
        origin = grid[middle, middle]
        if not np.isfinite(origin).all() or not np.isfinite(ideal[0]).any():
            return None
        points = pg.ScatterPlotItem(
            x=(ideal[0] + origin[0]).ravel(),
            y=(ideal[1] + origin[1]).ravel(),
            size=2,
            pen=None,
            brush=palette.AIRY,
        )
        plot.addItem(points)
        return points


class RmsVsFieldPanel(pg.PlotWidget):
    """RMS spot radius against field angle for each wavelength, with its Airy radius dashed.
    A hollow marker means part of the light is cut off at that angle."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "RMS spot radius (um)")
        plot = self.getPlotItem()
        self.legend = plot.addLegend(offset=(5, 5))

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_rms_vs_field())

    def show_result(self, result: RmsVsFieldResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        plot = self.getPlotItem()
        plot.clear()
        self.legend.clear()
        if result.unavailable_reason:
            plot.setTitle(result.unavailable_reason, size="10pt")
            self.setToolTip("")  # not that of the design before
            return
        colours = palette.curve_colours(result.wavelengths_nm)
        rms_um, airy_um = result.rms_radius * 1000.0, result.airy_radius * 1000.0
        for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
            name = f"{wavelength:g} nm"
            if np.isfinite(airy_um[row]):
                kind = f"{result.airy_note} " if result.airy_note else ""
                name += f" ({kind}Airy {airy_um[row]:.2f})"
                plot.addLine(y=airy_um[row], pen=pg.mkPen(colour, style=Qt.PenStyle.DashLine))
            # Paper-coloured inside where some of the light is cut off.
            brushes = [
                pg.mkBrush(palette.PAPER if cut else colour) for cut in result.vignetted[row]
            ]
            plot.plot(
                result.angles_deg,
                rms_um[row],
                pen=pg.mkPen(colour, width=1.5),
                symbol=CURVE_SYMBOLS[row % len(CURVE_SYMBOLS)],
                symbolSize=6,
                symbolBrush=brushes,
                symbolPen=pg.mkPen(colour),
                name=name,
                connect="finite",
            )
        plot.setXRange(0, result.angles_deg[-1], padding=0.02)
        # Head room for the legend above the curves.
        plot.setYRange(0, (largest_magnitude(rms_um, airy_um) or 1.0) * 1.35, padding=0)
        plot.setTitle(f"RMS spot radius, {field_name(result.field_index)} swung", size="10pt")
        self.setToolTip(unaimable_sweep_text(result.unaimable_angles_deg))


class VignettingPanel(pg.PlotWidget):
    """The share of the light transmitted and the relative illumination against field angle,
    with what is lost at each rim or aperture. Hover for the numbers' assumptions."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "percent")
        plot = self.getPlotItem()
        self.legend = plot.addLegend(offset=(10, -10))  # bottom left, under the curves' start

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_vignetting())

    def show_result(self, result: VignettingResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        plot = self.getPlotItem()
        plot.clear()
        self.legend.clear()
        if result.unavailable_reason:
            plot.setTitle(result.unavailable_reason, size="10pt")
            self.setToolTip("")
            return
        curves = vignetting_curves(result)
        for name, values, colour, dashed in curves:
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            width = 1.0 if name.startswith("lost") else 2.0
            plot.plot(
                result.angles_deg,
                values,
                pen=pg.mkPen(colour, width=width, style=style),
                name=name,
                connect="finite",
            )
        plot.setXRange(0, result.angles_deg[-1], padding=0.02)
        top = largest_magnitude(*[values for _n, values, _c, _d in curves], floor=100.0)
        plot.setYRange(0, 1.05 * top, padding=0.02)
        plot.setTitle(
            f"Light across the field, {field_name(result.field_index)} swung", size="10pt"
        )
        self.setToolTip("\n".join([vignetting_text(result), *vignetting_notes(result)]))


class BackAperturePanel(QWidget):
    """The beams on the back aperture, where the beam's centre is against scan angle, or the
    power there against scan angle; buttons above the plot choose which. The power off a scan
    mirror is shown whether or not a back aperture is marked."""

    def __init__(self) -> None:
        super().__init__()
        self.footprint_plot = _plain_plot("x (mm)", "y (mm)")
        self.footprint_plot.getPlotItem().setAspectLocked(True)
        self.walk_plot = _plain_plot("optical scan angle (deg)", "beam centre (mm)")
        # At the top middle, clear of a walk curve, which runs through the middle of the plot.
        self.walk_legend = self.walk_plot.getPlotItem().addLegend(colCount=2)
        self.walk_legend.anchor((0.5, 0), (0.5, 0), offset=(0, 2))
        self.power_plot = _plain_plot("optical scan angle (deg)", "%")
        self.power_legend = self.power_plot.getPlotItem().addLegend(colCount=2)
        self.power_legend.anchor((0.5, 1), (0.5, 1), offset=(0, -2))
        self.plots = (self.footprint_plot, self.walk_plot, self.power_plot)
        self.stack = QStackedWidget()
        for plot_widget in self.plots:
            self.stack.addWidget(plot_widget)

        self.footprint_button = QRadioButton("Footprint")
        self.walk_button = QRadioButton("Beam centre")
        self.power_button = QRadioButton("Power")
        self.footprint_button.setChecked(True)
        view_buttons = QButtonGroup(self)
        controls = QHBoxLayout()
        buttons = (self.footprint_button, self.walk_button, self.power_button)
        for number, button in enumerate(buttons):
            view_buttons.addButton(button, number)
            controls.addWidget(button)
        view_buttons.idClicked.connect(self.stack.setCurrentIndex)
        for number, button in enumerate(buttons):  # as a script may choose one
            button.toggled.connect(
                lambda chosen, number=number: chosen and self.stack.setCurrentIndex(number)
            )
        controls.addStretch()
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        layout.addWidget(self.stack, stretch=1)

    def refresh(self, model: OpticalModel) -> None:
        """Look at the marked element of the model's design and draw both plots."""
        state = model.state
        self.show_result(
            model.compute_back_aperture(), field_colours(state), state.selected_field_index
        )

    def show_result(
        self, result: BackApertureResult, colours: list[str], selected_index: int
    ) -> None:
        """Draw the plots; with nothing marked, the titles say how to mark an element."""
        footprint_plot = self.footprint_plot.getPlotItem()
        walk_plot = self.walk_plot.getPlotItem()
        footprint_plot.clear()
        walk_plot.clear()
        self.walk_legend.clear()
        self._show_power(result)
        if not result.field_footprints:
            footprint_plot.setTitle(NO_BACK_APERTURE_TITLE, size="10pt")
            walk_plot.setTitle(NO_BACK_APERTURE_TITLE, size="10pt")
            return

        if result.radius_mm is not None:
            footprint_plot.plot(
                *circle_outline(result.radius_mm), pen=pg.mkPen(palette.APERTURE, width=2)
            )
        for footprint, colour in zip(result.field_footprints, colours):
            footprint_plot.plot(
                footprint.rim_x, footprint.rim_y, pen=pg.mkPen(colour), connect="finite"
            )
            centre_x, centre_y = footprint.centre
            if np.isfinite(centre_x):
                footprint_plot.addItem(
                    pg.ScatterPlotItem(
                        x=[centre_x], y=[centre_y], symbol="+", size=11, pen=pg.mkPen(colour)
                    )
                )
        _square_range(footprint_plot, back_aperture_view_half_width_mm(result))
        inside = detector_fraction_text(result.field_footprints[selected_index].fraction_inside)
        colour = colours[selected_index]
        footprint_plot.setTitle(
            f'<span style="color:{colour}">{field_name(selected_index)}: {inside} inside</span>',
            size="10pt",
        )

        walk_plot.setTitle(back_aperture_text(result, with_name=False), size="9pt")
        if result.angles_deg.size == 0:
            return
        centres = result.scan_centres
        walk_plot.addLine(y=0, pen=pg.mkPen(palette.FAINT))
        for column, name, colour, style in (
            (1, "y", palette.TANGENTIAL, Qt.PenStyle.SolidLine),
            (0, "x", palette.SAGITTAL, Qt.PenStyle.DashLine),
        ):
            walk_plot.plot(
                result.angles_deg,
                centres[:, column],
                pen=pg.mkPen(colour, width=2, style=style),
                name=name,
                connect="finite",
            )
        # Never zoomed in on rounding noise: a conjugate plane shows a flat line on zero.
        limit = largest_magnitude(centres, floor=0.1) * 1.1
        walk_plot.setYRange(-limit, limit, padding=0)
        walk_plot.setXRange(result.angles_deg[0], result.angles_deg[-1], padding=0.02)

    def _show_power(self, result: BackApertureResult) -> None:
        """Draw the power against scan angle."""
        plot = self.power_plot.getPlotItem()
        plot.clear()
        self.power_legend.clear()
        curves = power_curves(result)
        if not curves:
            plot.setTitle(NO_BACK_APERTURE_TITLE, size="10pt")
            self.power_plot.setToolTip("")
            return
        angles = power_angles_deg(result)
        # The mirror's dashed curve is drawn last, so that it shows where the two lie together.
        for name, values, colour, dashed in reversed(curves):
            style = Qt.PenStyle.DashLine if dashed else Qt.PenStyle.SolidLine
            pen = pg.mkPen(colour, width=2, style=style)
            plot.plot(angles, values, pen=pen, name=name, connect="finite")
        plot.setTitle(power_axis_label(result), size="9pt")
        self.power_plot.setToolTip(power_text(result))
        # From a little below the lowest curve, so that a change of a few percent is seen.
        low = min(float(np.nanmin(values, initial=100.0)) for _n, values, _c, _d in curves)
        plot.setYRange(max(0.0, low - 10.0), 101.0, padding=0.02)
        plot.setXRange(angles[0], angles[-1], padding=0.02)
