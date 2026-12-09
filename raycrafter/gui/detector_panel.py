"""The Detector tab: where each field's light meets the image plane, over the active area."""

from __future__ import annotations

import pyqtgraph as pg

from raycrafter import palette
from raycrafter.core.analysis import DetectorLight
from raycrafter.core.plot_geometry import (
    detector_fraction_text,
    detector_outline,
    detector_view_half_width_mm,
    field_name,
)
from raycrafter.core.state import Detector
from raycrafter.gui.analysis_panels import TITLE_SIZE
from raycrafter.gui.style import style_plot

NO_DETECTOR_TITLE = "No detector: add one with the Detector tool (D)"
POINT_SIZE_PX = 2
LEGEND_GAP_PX = 4  # from the top-left corner of the plot area to the list of fractions


class DetectorPanel(pg.PlotWidget):
    """The detector's outline, and every field's light on and around it, at true positions.

    The title gives the share of the selected field's launched light that lands on the active
    area; with several fields, a list in the corner gives every field's.
    """

    def __init__(self) -> None:
        super().__init__()
        style_plot(self, "x (mm)", "y (mm)")
        plot = self.getPlotItem()
        plot.setAspectLocked(True)
        self.outline = pg.PlotCurveItem(pen=pg.mkPen(palette.DETECTOR, width=2))
        self.outline.setZValue(20)  # on top of the light
        plot.addItem(self.outline)
        self.field_scatters: list[pg.ScatterPlotItem] = []  # one per field
        self.legend = pg.TextItem(anchor=(0, 0))
        self.legend.setParentItem(plot.vb)  # placed in screen pixels, not in mm
        self.legend.setPos(LEGEND_GAP_PX, LEGEND_GAP_PX)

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
        if detector is None or light is None:
            self._match_scatter_count(0)
            self.outline.setData([], [])
            self.legend.setHtml("")
            plot.setTitle(NO_DETECTOR_TITLE, size=TITLE_SIZE)
            return

        self.outline.setData(*detector_outline(detector))
        self._match_scatter_count(len(light))
        for index, (field_light, colour, scatter) in enumerate(
            zip(light, colours, self.field_scatters)
        ):
            scatter.setData(field_light.x, field_light.y, brush=pg.mkBrush(colour))
            scatter.setZValue(10 if index == selected_index else 5)

        half_width = detector_view_half_width_mm(detector, light)
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)

        title = f"{detector_fraction_text(light[selected_index].fraction)} on the detector"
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
            title = f'<span style="color:{colour}">{field_name(selected_index)}: {title}</span>'
            lines = [
                f'<span style="color:{colour}">{field_name(index)}: '
                f"{detector_fraction_text(each.fraction)}</span>"
                for index, (each, colour) in enumerate(zip(light, colours))
            ]
        self.legend.setHtml("<br>".join(lines))
        plot.setTitle(title, size=TITLE_SIZE)

    def _match_scatter_count(self, field_count: int) -> None:
        """Add or remove scatter items so there is one per field."""
        plot = self.getPlotItem()
        while len(self.field_scatters) < field_count:
            scatter = pg.ScatterPlotItem(size=POINT_SIZE_PX, pen=None)
            plot.addItem(scatter)
            self.field_scatters.append(scatter)
        while len(self.field_scatters) > field_count:
            plot.removeItem(self.field_scatters.pop())
