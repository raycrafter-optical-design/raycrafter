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
from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QButtonGroup,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.distortion import DistortionResult
from raycrafter.core.field_colours import field_colours
from raycrafter.core.field_names import field_name, titled, with_scan_line
from raycrafter.core.field_sweep import BackApertureResult, FootprintResult, RmsVsFieldResult
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import (
    back_aperture_text,
    back_aperture_view_half_width_mm,
    detector_fraction_text,
    detector_outline,
    field_of_view_heading,
    field_of_view_title,
    footprint_view_ranges_mm,
    grid_polylines,
    largest_magnitude,
    opening_outline,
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
from raycrafter.gui.style import (
    add_legend,
    label_axes_inside,
    notes_tooltip,
    plot_choices,
    style_plot,
)

NO_BACK_APERTURE_TITLE = "Right-click a lens or aperture: Back aperture"
CURVE_SYMBOLS = ("o", "s", "t1", "d", "t")  # one for each wavelength, in turn


def _plain_plot(x_label: str, y_label: str) -> pg.PlotWidget:
    """A plot in the shared style, whose axes are never rescaled with "(x0.001)"."""
    widget = pg.PlotWidget()
    style_plot(widget, x_label, y_label)
    return widget


class FootprintPanel(QWidget):
    """The "Field of view" tab: the image plane face-on, at true positions, with the
    distortion of the image (#345).

    Drawn: the fields in their colours; the chief ray of the selected field scanned up and
    down (a line, its ends labelled with their angles) and over x and y (the faint grid, whose
    bending shows the distortion: no undistorted grid is drawn over it, which Rob found less
    clear, 261213); the selected field's spot redrawn at each angle of the up-and-down scan
    (grey spots); and the detector's outline. The size of the field of view stands beside the
    plot's name (in degrees for light that leaves parallel); the title, one line, gives the
    largest distortion, for beams by both rules (f-tan θ and f-θ).

    It has no controls of its own, so that the plot gets all the room (Rob 261213): the
    distortion's "Spot centroid" choice is in the "Distortion" tab.
    """

    def __init__(self) -> None:
        super().__init__()
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget)
        label_axes_inside(self.plot_widget, "x (mm)", "y (mm)")  # more room for the field
        self.plot_widget.getPlotItem().setAspectLocked(True)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot_widget, stretch=1)

    def refresh(
        self, model: OpticalModel, with_distortion: bool = True, reference: str = "chief_ray"
    ) -> None:
        """Compute the footprint of the model's design, and its distortion (located by
        ``reference``, "chief_ray" or "centroid") unless ``with_distortion`` is False (it does
        not apply to the design), and draw them."""
        # The detector is on the image plane: not drawn at a separate evaluation plane (#245).
        detector = model.state.detector if model.evaluation_z() is None else None
        footprint = model.compute_footprint()
        distortions = []
        if with_distortion:
            distortions.append(model.compute_distortion(reference, "f-tan"))
            if distortions[0].is_angle_field and not distortions[0].output_angles:
                distortions.append(model.compute_distortion(reference, "f-theta"))
        self.show_result(footprint, field_colours(model.state), detector, distortions)

    def show_result(
        self,
        result: FootprintResult,
        colours: list[str],
        detector: Detector | None,
        distortions: list[DistortionResult] | None = None,
    ) -> None:
        """Draw a footprint; with no scan, the fields alone, and the title says why.
        ``distortions`` (one per rule) give the title's largest distortion."""
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        if not result.unavailable_reason:
            grid = result.grid_chief_ray_points
            grid_x, grid_y = grid_polylines(grid[..., 0], grid[..., 1])
            plot.plot(grid_x, grid_y, pen=pg.mkPen(palette.FOOTPRINT_GRID), connect="finite")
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

        # The fields' spots as small as the scan's, only coloured (Rob 261213: larger looked worse).
        for spot, point, colour in zip(result.field_spots, result.field_chief_ray_points, colours):
            plot.addItem(
                pg.ScatterPlotItem(
                    x=spot.drawn_position_x, y=spot.drawn_position_y, size=2, pen=None, brush=colour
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

        x_range, y_range = footprint_view_ranges_mm(result, detector)
        plot.setRange(xRange=x_range, yRange=y_range, padding=0)
        self.setProperty("headingValue", field_of_view_heading(result, distortions or []))
        plot.setTitle(field_of_view_title(result, distortions or []) or None, size="10pt")
        self.plot_widget.setToolTip(unaimable_sweep_text(result.unaimable_angles_deg))


class RmsVsFieldPanel(pg.PlotWidget):
    """RMS spot radius against field angle for each wavelength, with its Airy radius dashed.
    A hollow marker means part of the light is cut off at that angle."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "RMS spot radius (µm)")
        plot = self.getPlotItem()
        self.legend = add_legend(plot, offset=(5, 5))
        self.result: RmsVsFieldResult | None = None

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_rms_vs_field())

    def show_result(self, result: RmsVsFieldResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        self.result = result
        plot = self.getPlotItem()
        plot.clear()
        self.legend.clear()
        plot.setLabel("bottom", result.angle_label)
        if result.unavailable_reason:
            plot.setTitle(result.unavailable_reason, size="10pt")
            self.setToolTip("")  # not that of the design before
            return
        colours = palette.curve_colours(result.wavelengths_nm)
        rms_um, airy_um = result.rms_radius * 1000.0, result.airy_radius * 1000.0
        for row, (wavelength, colour) in enumerate(zip(result.wavelengths_nm, colours)):
            name = f"{wavelength:g} nm"
            if np.isfinite(airy_um[row]):
                kind = "Equivalent Airy" if result.airy_note else "Airy"
                name += f" ({kind} {airy_um[row]:.2f})"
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
        plot.setTitle(None)
        line = result.scan_line or field_name(result.field_index)
        plot.setLabel("bottom", with_scan_line(result.angle_label, line))
        notes = [result.sheet.note] if result.sheet and result.sheet.note else []
        unaimable = unaimable_sweep_text(result.unaimable_angles_deg)
        self.setToolTip(notes_tooltip([*notes, *([unaimable] if unaimable else [])]))


class VignettingPanel(pg.PlotWidget):
    """The share of the light transmitted and the relative illumination against field angle,
    with what is lost at each rim or aperture. Hover for the numbers' assumptions."""

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "field angle (deg)", "percent")
        plot = self.getPlotItem()
        self.legend = add_legend(plot, offset=(10, -10))  # bottom left, under the curves' start

    def refresh(self, model: OpticalModel) -> None:
        """Sweep the selected field of the model's design and draw the curves."""
        self.show_result(model.compute_vignetting())

    def show_result(self, result: VignettingResult) -> None:
        """Draw the curves; with nothing to sweep, the title says why."""
        plot = self.getPlotItem()
        plot.clear()
        self.legend.clear()
        plot.setLabel("bottom", result.angle_label)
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
        line = result.scan_line or f"{field_name(result.field_index)} swung"
        plot.setTitle(f"Light across the field, {line}", size="10pt")
        self.setToolTip("\n".join([vignetting_text(result), *vignetting_notes(result)]))


class BackAperturePanel(QWidget):
    """The beams on the back aperture, where the beam's centre is against scan angle, or the
    power there against scan angle; buttons above the plot choose which. The power off a scan
    mirror is shown whether or not a back aperture is marked."""

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

    def __init__(self) -> None:
        super().__init__()
        self.footprint_plot = _plain_plot("x (mm)", "y (mm)")
        self.footprint_plot.getPlotItem().setAspectLocked(True)
        self.walk_plot = _plain_plot("optical scan angle (deg)", "beam centre (mm)")
        # At the top middle, clear of a walk curve, which runs through the middle of the plot.
        self.walk_legend = add_legend(self.walk_plot.getPlotItem(), colCount=2)
        self.walk_legend.anchor((0.5, 0), (0.5, 0), offset=(0, 2))
        self.power_plot = _plain_plot("optical scan angle (deg)", "%")
        self.power_legend = add_legend(self.power_plot.getPlotItem(), colCount=2)
        self.power_legend.anchor((0.5, 1), (0.5, 1), offset=(0, -2))
        self.plots = (self.footprint_plot, self.walk_plot, self.power_plot)
        self.stack = QStackedWidget()
        for plot_widget in self.plots:
            self.stack.addWidget(plot_widget)

        view_buttons = QButtonGroup(self)
        self.heading_controls = plot_choices(view_buttons, ("Footprint", "Beam centre", "Power"))
        self.footprint_button, self.walk_button, self.power_button = view_buttons.buttons()
        # Follow a script setting a button as well as a click.
        view_buttons.idToggled.connect(
            lambda number, chosen: chosen and self.stack.setCurrentIndex(number)
        )
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.heading_controls)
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
                *opening_outline(result.radius_mm, result.rectangle_half_sides_mm),
                pen=pg.mkPen(palette.APERTURE, width=2),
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
        half_width_mm = back_aperture_view_half_width_mm(result)
        footprint_plot.setRange(
            xRange=(-half_width_mm, half_width_mm),
            yRange=(-half_width_mm, half_width_mm),
            padding=0,
        )
        inside = detector_fraction_text(result.field_footprints[selected_index].fraction_inside)
        colour = colours[selected_index]
        title = titled(self.field_title(selected_index), f"{inside} inside")
        footprint_plot.setTitle(
            f'<span style="color:{colour}">{title}</span>',
            size="10pt",
        )

        walk_text = back_aperture_text(result, with_name=False)
        walk_plot.setTitle(with_scan_line(walk_text, result.scan_line), size="9pt")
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
        plot.setTitle(with_scan_line(power_axis_label(result), result.scan_line), size="9pt")
        self.power_plot.setToolTip(power_text(result))
        # From a little below the lowest curve, so that a change of a few percent is seen.
        low = min(float(np.nanmin(values, initial=100.0)) for _n, values, _c, _d in curves)
        plot.setYRange(max(0.0, low - 10.0), 101.0, padding=0.02)
        plot.setXRange(angles[0], angles[-1], padding=0.02)
