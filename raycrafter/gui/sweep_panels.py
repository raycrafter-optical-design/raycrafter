"""The plots of the whole field of view: footprint, RMS spot and vignetting against field
angle, and the back aperture.

Each panel's ``refresh`` computes its analysis (``raycrafter.core.field_sweep``) on the
model and draws it. These analyses trace many fields, so the main window calls ``refresh``
only for a panel that is showing, once changes have settled, never during a drag. The
pictures are those of the report (``raycrafter.report.figures``).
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
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult, RmsVsFieldResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    back_aperture_text,
    back_aperture_view_half_width_mm,
    circle_outline,
    detector_fraction_text,
    detector_outline,
    field_name,
    field_of_view_text,
    footprint_view_half_width_mm,
    grid_polylines,
    largest_magnitude,
    unaimable_sweep_text,
    vignetting_curves,
    vignetting_notes,
    vignetting_text,
)
from raycrafter.core.state import Detector
from raycrafter.core.vignetting import VignettingResult
from raycrafter.gui.style import style_plot

NO_BACK_APERTURE_TITLE = "Right-click a lens or aperture: Back aperture"
CURVE_SYMBOLS = ("o", "s", "t1", "d", "t")  # one for each wavelength, in turn


def _plain_plot(x_label: str, y_label: str) -> pg.PlotWidget:
    """A plot in the shared style, whose axes are never rescaled with "(x0.001)"."""
    widget = pg.PlotWidget()
    style_plot(widget, x_label, y_label)
    for axis_name in ("bottom", "left"):
        widget.getPlotItem().getAxis(axis_name).enableAutoSIPrefix(False)
    return widget


def _square_range(plot: pg.PlotItem, half_width: float) -> None:
    plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)


class FootprintPanel(pg.PlotWidget):
    """The image plane face-on, at true positions: the fields in their colours, the chief ray
    of the selected field scanned up and down (grey line) and over x and y (faint grid), and
    the detector's outline. The title gives the field of view."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "x (mm)", "y (mm)")
        plot = self.getPlotItem()
        for axis_name in ("bottom", "left"):
            plot.getAxis(axis_name).enableAutoSIPrefix(False)
        plot.setAspectLocked(True)

    def refresh(self, model: OpticalModel) -> None:
        """Compute the footprint of the model's design and draw it."""
        self.show_result(
            model.compute_footprint(), field_colours(model.state), model.state.detector
        )

    def show_result(
        self, result: FootprintResult, colours: list[str], detector: Detector | None
    ) -> None:
        """Draw a footprint; with no scan, the fields alone, and the title says why."""
        plot = self.getPlotItem()
        plot.clear()
        if not result.unavailable_reason:
            grid = result.grid_chief_ray_points
            grid_x, grid_y = grid_polylines(grid[..., 0], grid[..., 1])
            plot.plot(grid_x, grid_y, pen=pg.mkPen(palette.FAINT), connect="finite")
            scan_x = np.concatenate([spot.position_x for spot in result.scan_spots])
            scan_y = np.concatenate([spot.position_y for spot in result.scan_spots])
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
                    x=spot.position_x, y=spot.position_y, size=4, pen=None, brush=colour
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
        plot.setTitle(title, size="10pt")
        self.setToolTip(unaimable_sweep_text(result.unaimable_angles_deg))


class RmsVsFieldPanel(pg.PlotWidget):
    """RMS spot radius against field angle for each wavelength, with its Airy radius dashed.
    A hollow marker means part of the light is cut off at that angle."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "RMS spot radius (um)")
        plot = self.getPlotItem()
        for axis_name in ("bottom", "left"):
            plot.getAxis(axis_name).enableAutoSIPrefix(False)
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
                name += f" (Airy {airy_um[row]:.2f})"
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
        for axis_name in ("bottom", "left"):
            plot.getAxis(axis_name).enableAutoSIPrefix(False)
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
    """The beams on the back aperture, or where the beam's centre is against scan angle;
    two buttons above the plot choose which."""

    def __init__(self) -> None:
        super().__init__()
        self.footprint_plot = _plain_plot("x (mm)", "y (mm)")
        self.footprint_plot.getPlotItem().setAspectLocked(True)
        self.walk_plot = _plain_plot("scan angle (deg)", "beam centre (mm)")
        # At the top middle, clear of a walk curve, which runs through the middle of the plot.
        self.walk_legend = self.walk_plot.getPlotItem().addLegend(colCount=2)
        self.walk_legend.anchor((0.5, 0), (0.5, 0), offset=(0, 2))
        self.plots = (self.footprint_plot, self.walk_plot)
        self.stack = QStackedWidget()
        for plot_widget in self.plots:
            self.stack.addWidget(plot_widget)

        self.footprint_button = QRadioButton("Footprint")
        self.walk_button = QRadioButton("Beam centre")
        self.footprint_button.setChecked(True)
        view_buttons = QButtonGroup(self)
        view_buttons.addButton(self.footprint_button)
        view_buttons.addButton(self.walk_button)
        self.footprint_button.toggled.connect(
            lambda footprint_chosen: self.stack.setCurrentIndex(0 if footprint_chosen else 1)
        )
        controls = QHBoxLayout()
        controls.addWidget(self.footprint_button)
        controls.addWidget(self.walk_button)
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
        """Draw both plots; with nothing marked, the titles say how to mark an element."""
        footprint_plot = self.footprint_plot.getPlotItem()
        walk_plot = self.walk_plot.getPlotItem()
        footprint_plot.clear()
        walk_plot.clear()
        self.walk_legend.clear()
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
