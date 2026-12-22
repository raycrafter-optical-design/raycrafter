"""The teaching overlays on the side view: chief and marginal rays, stop and pupils,
cardinal points and focal lengths (#85).

``TeachingOverlays`` draws ``raycrafter.core.overlays`` on the side view, as the report
does (``raycrafter.report.ray_diagram_figures.draw_annotations``), with one-line tooltips from
``raycrafter.report.explanations``. Its four groups are switched on and off from the View
menu (``TeachingOverlays.groups_shown``). With all of them off nothing is computed or drawn,
so they cost nothing; while any is on, the fields' own rays are faded and the overlays are
recomputed on every change, so they follow a drag.
"""

from __future__ import annotations

import pyqtgraph as pg
from PyQt6.QtCore import Qt

from raycrafter import palette
from raycrafter.core.element_drawing import principal_plane_half_height_mm
from raycrafter.core.overlays import CARDINAL, LENGTHS, PUPILS, RAYS, Annotations
from raycrafter.core.plot_geometry import axis_ranges, length_line_heights_mm, overlay_plane_labels
from raycrafter.core.state import OpticalState
from raycrafter.report.explanations import teaching_explanation

# The View menu's entries, in order: group and its name there.
GROUP_NAMES = {
    RAYS: "Chief and marginal rays",
    PUPILS: "Stop and pupils",
    CARDINAL: "Focal points and principal planes",
    LENGTHS: "Focal lengths and distances",
}
OVERLAY_Z_VALUE = 50  # above the rays and lenses, below the name tags


class TeachingOverlays:
    """The overlays drawn on one plot; ``show`` replaces them, ``clear`` removes them.

    Parameters
    ----------
    plot : pg.PlotItem
        The side view's plot.
    """

    def __init__(self, plot: pg.PlotItem) -> None:
        self.plot = plot
        self.groups_shown: set[str] = set()
        self.items: list[pg.GraphicsObject] = []

    @property
    def active(self) -> bool:
        """True while any group is switched on."""
        return bool(self.groups_shown)

    def clear(self) -> None:
        """Remove every overlay from the plot."""
        for item in self.items:
            self.plot.removeItem(item)
        self.items = []

    def show(self, state: OpticalState, annotations: Annotations) -> None:
        """Draw the overlays of the groups switched on, replacing those drawn before."""
        self.clear()
        groups = self.groups_shown
        y_range = axis_ranges(state)[1]
        top = y_range[1]
        if RAYS in groups:
            colours = {"chief": palette.CHIEF_RAY, "marginal": palette.MARGINAL_RAY}
            for ray in annotations.rays:
                tip = teaching_explanation(ray.kind)[1]
                self._curve(ray.z, ray.y, colours[ray.kind], 2.0, tip)
                for virtual_z, virtual_y in zip(ray.virtual_z, ray.virtual_y):
                    self._curve(virtual_z, virtual_y, colours[ray.kind], 1.3, tip, dashed=True)

        labels = overlay_plane_labels(annotations)
        for plane in annotations.planes:
            if plane.group not in groups:
                continue
            tip = teaching_explanation(plane.kind)[1]
            if plane.radius_mm is None:  # a principal plane: dotted across the lenses
                half = principal_plane_half_height_mm(state)
                self._curve(
                    [plane.z_mm] * 2, [-half, half], palette.CARDINAL, 1.4, tip, dotted=True
                )
                self._label(plane.label, plane.z_mm, half, palette.CARDINAL, (0.5, 1.0), tip)
                continue
            colour = palette.STOP if plane.kind == "stop" else palette.PUPIL
            for side in (1.0, -1.0):  # a short bar beyond each edge of the opening
                edge = side * plane.radius_mm
                self._curve(
                    [plane.z_mm] * 2,
                    [edge, edge + side * 0.06 * top],
                    colour,
                    3.0,
                    tip,
                    dashed=plane.virtual,
                )
            if labels[plane.kind]:
                side = -1.0 if plane.kind == "exit_pupil" else 1.0
                height = side * min(plane.radius_mm + 0.08 * top, 0.9 * top)
                anchor = (0.5, 0.0) if side < 0 else (0.5, 1.0)
                self._label(labels[plane.kind], plane.z_mm, height, colour, anchor, tip)

        if CARDINAL in groups:
            for point in annotations.points:
                tip = teaching_explanation(point.kind)[1]
                dot = pg.ScatterPlotItem(
                    x=[point.z_mm], y=[0.0], size=8, pen=None, brush=palette.CARDINAL
                )
                dot.setToolTip(tip)
                self._add(dot)
                below = -0.06 * top if point.kind.startswith("focal") else -0.12 * top
                self._label(point.label, point.z_mm, below, palette.CARDINAL, (0.5, 0.0), tip)

        if LENGTHS in groups:
            heights = length_line_heights_mm(y_range, len(annotations.lengths))
            for length, height in zip(annotations.lengths, heights):
                tip = teaching_explanation(length.kind)[1]
                start, end = length.start_z_mm, length.end_z_mm
                tick = 0.015 * (y_range[1] - y_range[0])
                z = [start, start, start, end, end, end]
                y = [height - tick, height + tick, height, height, height - tick, height + tick]
                self._curve(z, y, palette.LENGTH, 1.0, tip)
                self._label(
                    length.label, 0.5 * (start + end), height, palette.LENGTH, (0.5, 1.0), tip
                )

    # ------------------------------------------------------------------ internals

    def _add(self, item: pg.GraphicsObject) -> None:
        item.setZValue(OVERLAY_Z_VALUE)
        self.plot.addItem(item, ignoreBounds=True)  # the view is not refitted to them
        self.items.append(item)

    def _curve(self, z, y, colour: str, width: float, tip: str, dashed=False, dotted=False):
        style = Qt.PenStyle.SolidLine
        if dashed:
            style = Qt.PenStyle.DashLine
        if dotted:
            style = Qt.PenStyle.DotLine
        curve = pg.PlotCurveItem(
            x=list(z), y=list(y), pen=pg.mkPen(colour, width=width, style=style), connect="finite"
        )
        curve.setToolTip(tip)
        self._add(curve)

    def _label(self, text: str, z: float, y: float, colour: str, anchor, tip: str) -> None:
        label = pg.TextItem(text, color=colour, anchor=anchor)
        label.setToolTip(tip)
        label.setPos(z, y)
        self._add(label)
