"""The Detector tab: where each field's light meets the image plane, over the active area.

With a tissue phantom in the design it shows the phantom's photons on the image plane instead,
as a density image (``gui.phantom_density``), worked out on a thread, with the detector's
outline (or the image's clear opening) and the share of the photons emitted delivered.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtGui import QPainterPath
from PyQt6.QtWidgets import QGraphicsPathItem

from raycrafter import palette
from raycrafter.core.analysis import DetectorLight
from raycrafter.core.field_names import field_name, titled
from raycrafter.core.footprint_diagram import IMAGE_PLANE_LABEL, FootprintSurface
from raycrafter.core.phantom_footprint import (
    PhantomOnSurface,
    density_image,
    design_phantom_on_surface,
    view_half_width_mm,
)
from raycrafter.core.plot_geometry import (
    circle_outline,
    detector_fraction_text,
    detector_outline,
    detector_view_half_width_mm,
)
from raycrafter.core.state import Detector, OpticalState
from raycrafter.gui.analysis_panels import TITLE_SIZE
from raycrafter.gui.phantom_density import (
    COMPUTING_TEXT,
    OUTLINE_UNDERLAY_PX,
    SCALE_TEXT,
    DensityLayer,
    PhantomJob,
    design_key,
    run_on_copy,
    share_text,
)
from raycrafter.gui.style import style_plot

NO_DETECTOR_TITLE = "No detector: add one with the Detector tool (D)"
POINT_SIZE_PX = 2
OUTSIDE_COLOUR = "#bfbfbf"  # the plot area outside the detector: 25 % grey (25 % black)
BORDER_COLOUR = "#808080"  # the line between the active area and the outside: 50 % grey
BORDER_WIDTH_PX = 2
LEGEND_GAP_PX = 4  # from the top-left corner of the plot area to the list of fractions
IMAGE_PLANE = FootprintSurface(IMAGE_PLANE_LABEL, None, 0)


class DetectorPanel(pg.PlotWidget):
    """The detector's outline, and every field's light on and around it, at true positions.

    The title gives the share of the selected field's launched light that lands on the active
    area; with several fields, a list in the corner gives every field's.
    """

    # What a field is called in the titles; the main window puts in the name with scan angles
    # (``field_names.field_title``, #645).
    field_title = staticmethod(field_name)

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "x (mm)", "y (mm)")
        self.setBackground(palette.PAPER)
        plot = self.getPlotItem()
        plot.setAspectLocked(True)
        self.outline = pg.PlotCurveItem(pen=pg.mkPen(palette.DETECTOR, width=2))
        self.outline.setZValue(20)  # on top of the light
        plot.addItem(self.outline)
        # The active area in paper colour, behind the light, over a dark plot background
        self.active_area = QGraphicsPathItem()
        self.active_area.setPen(pg.mkPen(None))
        self.active_area.setBrush(pg.mkBrush(palette.PAPER))
        self.active_area.setZValue(-10)
        plot.addItem(self.active_area)
        self._show_outside_dark(False)
        # A pale band under the outline, so it shows over a phantom's dark density image
        self.outline_underlay = pg.PlotCurveItem(
            pen=pg.mkPen(palette.PAPER, width=OUTLINE_UNDERLAY_PX)
        )
        self.outline_underlay.setZValue(19)
        plot.addItem(self.outline_underlay)
        self.field_scatters: list[pg.ScatterPlotItem] = []  # one per field
        self.legend = pg.TextItem(anchor=(0, 0))
        self.legend.setParentItem(plot.vb)  # placed in screen pixels, not in mm
        self.legend.setPos(LEGEND_GAP_PX, LEGEND_GAP_PX)
        self.phantom_job = PhantomJob(self)
        self.phantom_job.finished.connect(self.show_phantom)
        self.density = DensityLayer()
        self.density.item.setVisible(False)
        plot.addItem(self.density.item)

    def show_result(
        self,
        detector: Detector | None,
        light: list[DetectorLight] | None,
        colours: list[str],
        selected_index: int,
        names: list[str] | None = None,
    ) -> None:
        """Draw the detector and the light on it.

        Parameters
        ----------
        detector : Detector or None
            None: say how to add one.
        light : list of DetectorLight or None
            Each field's, in the order of the fields.
        colours : list of str
            Each field's hex colour.
        selected_index : int
            The selected field, drawn on top and named in the title.
        names : list of str, optional
            What to call each part of the light instead of its field, e.g. a light guide's
            wavelengths (#330); the title then gives the share of all of it.
        """
        plot = self.getPlotItem()
        self.phantom_job.forget()
        self.density.item.setVisible(False)
        self.outline_underlay.setData([], [])
        self._show_outside_dark(detector is not None and light is not None)
        if detector is None or light is None:
            self._match_scatter_count(0)
            self.outline.setData([], [])
            self.legend.setHtml("")
            plot.setTitle(NO_DETECTOR_TITLE, size=TITLE_SIZE)
            return

        outline_x, outline_y = detector_outline(detector)
        self.outline.setData(outline_x, outline_y)
        path = QPainterPath()
        path.moveTo(float(outline_x[0]), float(outline_y[0]))
        for x_mm, y_mm in zip(outline_x[1:], outline_y[1:]):
            path.lineTo(float(x_mm), float(y_mm))
        self.active_area.setPath(path)
        self._match_scatter_count(len(light))
        for index, (field_light, colour, scatter) in enumerate(
            zip(light, colours, self.field_scatters)
        ):
            scatter.setData(field_light.x, field_light.y, brush=pg.mkBrush(colour))
            scatter.setZValue(10 if index == selected_index else 5)

        half_width = detector_view_half_width_mm(detector, light)
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)

        # Rays alone: with the glass and polarisation it is the footer's number (#592)
        title = f"{detector_fraction_text(light[selected_index].fraction)} of rays on the detector"
        lines = []
        if names is not None:
            overall = sum(each.fraction for each in light) / len(light)
            title = f"The core's light: {detector_fraction_text(overall)} on the detector"
            if len(light) > 1:
                lines = [
                    f'<span style="color:{colour}">{name}: '
                    f"{detector_fraction_text(each.fraction)}</span>"
                    for name, each, colour in zip(names, light, colours, strict=True)
                ]
        elif len(light) > 1:
            colour = colours[selected_index]
            title = f'<span style="color:{colour}">{titled(self.field_title(selected_index), title)}</span>'
            lines = [
                f'<span style="color:{colour}">{field_name(index)}: '
                f"{detector_fraction_text(each.fraction)}</span>"
                for index, (each, colour) in enumerate(zip(light, colours))
            ]
        self.legend.setHtml("<br>".join(lines))
        plot.setTitle(title, size=TITLE_SIZE)

    def request_phantom(self, state: OpticalState) -> None:
        """Start tracing the phantom's photons to the image plane, unless they are shown
        already; the picture shown stays until they come."""
        work = run_on_copy(
            state, lambda copied: (copied, design_phantom_on_surface(copied, IMAGE_PLANE))
        )
        if self.phantom_job.request(design_key(state), work):
            self.getPlotItem().setTitle(COMPUTING_TEXT, size=TITLE_SIZE)

    def show_phantom(self, answer: tuple[OpticalState, PhantomOnSurface] | Exception) -> None:
        """Draw the phantom's photons on the image plane, the detector (or the image's clear
        opening) over them, and the share delivered in the title."""
        plot = self.getPlotItem()
        self._match_scatter_count(0)
        self.legend.setHtml("")
        self.outline.setData([], [])
        self.outline_underlay.setData([], [])
        self._show_outside_dark(False)
        if isinstance(answer, Exception):
            self.density.item.setVisible(False)
            plot.setTitle(f"Tissue phantom: {answer}", size=TITLE_SIZE)
            return
        state, result = answer
        if result.unavailable_reason:
            self.density.item.setVisible(False)
            plot.setTitle(f"Tissue phantom: {result.unavailable_reason}", size=TITLE_SIZE)
            return
        detector = state.detector
        reach: float | None
        if detector is not None:
            self.outline.setData(*detector_outline(detector))
            reach = max(detector.half_width_mm, detector.half_height_mm)
            where = "on the detector"
        else:
            reach = result.radius_mm
            if reach is not None:
                self.outline.setData(*circle_outline(reach))
            where = "reach the image plane"
        self.outline_underlay.setData(*self.outline.getData())
        half_width = view_half_width_mm(reach, result.x_mm, result.y_mm)
        self.density.show(density_image(result.x_mm, result.y_mm, result.photons, half_width))
        self.density.item.setVisible(True)
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        plot.setTitle(
            f"Phantom: {share_text(result.fraction_delivered)} of emitted photons {where} "
            f"({SCALE_TEXT})",
            size=TITLE_SIZE,
        )

    def _show_outside_dark(self, dark: bool) -> None:
        """Shade the plot area (not the axes) outside the active area, with a darker border.

        Off, for the phantom's density image: a paper background and the teal outline.
        """
        # The view box is the plot area alone; the widget's background would also colour the axes
        self.getPlotItem().vb.setBackgroundColor(OUTSIDE_COLOUR if dark else None)
        self.active_area.setVisible(dark)
        if dark:
            self.outline.setPen(pg.mkPen(BORDER_COLOUR, width=BORDER_WIDTH_PX))
        else:
            self.outline.setPen(pg.mkPen(palette.DETECTOR, width=2))

    def _match_scatter_count(self, field_count: int) -> None:
        """Add or remove scatter items so there is one per field."""
        plot = self.getPlotItem()
        while len(self.field_scatters) < field_count:
            scatter = pg.ScatterPlotItem(size=POINT_SIZE_PX, pen=None)
            plot.addItem(scatter)
            self.field_scatters.append(scatter)
        while len(self.field_scatters) > field_count:
            plot.removeItem(self.field_scatters.pop())
