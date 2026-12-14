"""The "Rays at focus" tab: a close-up of the rays near the image plane, by wavelength (#82).

``FocalRaysPanel.refresh`` computes ``raycrafter.core.focal_rays`` on the model and draws it,
as the report does. The main window calls it while the tab shows, on every change (it takes
about a millisecond, #360). Unlike the other plots this one can be zoomed (wheel) and panned
(drag). With "Colour by height" (#360) the field's fan is the side view's 7 rays, each in the
colour of its height in the pupil (``core.height_colours``).
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.focal_rays import FocalRaysResult, WavelengthRays, focus_groups
from raycrafter.core.height_colours import HEIGHT_RAY_COUNT, fan_ray_classes
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import focus_entry_labels, ray_line_segments
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import colour_with_alpha, style_plot

FOCUS_LINE_ALPHA = 90  # of 255: the best foci are pale, see-through lines


class FocalRaysPanel(QWidget):
    """A drop-down of the design's beams or points, over a close-up of the chosen one's rays.

    ``field_chosen`` is emitted with a field's number when the user picks another entry: the
    window then selects that field. The drop-down shows the entry of the selected field.
    """

    field_chosen = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.entry_box = CurrentFirstComboBox()
        self.entry_box.setToolTip("The beam or object point to draw, at every wavelength")
        self.entry_box.activated.connect(self._on_entry_chosen)
        self.reset_button = QPushButton("Reset view")
        self.reset_button.setToolTip("Undo zooming and panning")
        self.reset_button.clicked.connect(self.reset_view)

        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, "distance from image plane (mm)", "height (um)", zoomable=True)
        plot = self.plot_widget.getPlotItem()
        # A pale backing keeps the legend readable over the rays.
        self.legend = plot.addLegend(offset=(5, 5), brush=colour_with_alpha(palette.PAPER, 220))
        self.plots = (self.plot_widget,)
        self._ranges: tuple | None = None  # what "Reset view" goes back to

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Field"))
        controls.addWidget(self.entry_box, stretch=1)
        controls.addWidget(self.reset_button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        layout.addWidget(self.plot_widget, stretch=1)

    def refresh(self, model: OpticalModel, by_height: bool = False) -> None:
        """List the design's entries, and trace and draw the selected field's; ``by_height``:
        its fan is the 7 rays coloured by height."""
        state = model.state
        groups = focus_groups(state)
        self.entry_box.blockSignals(True)
        self.entry_box.clear()
        for group, label in zip(groups, focus_entry_labels(state, groups)):
            # The selected field stands for its group, so choosing the entry again keeps it.
            selected = state.selected_field_index
            self.entry_box.addItem(label, selected if selected in group else group[0])
        self.entry_box.setCurrentIndex(self.entry_box.findData(state.selected_field_index))
        self.entry_box.blockSignals(False)
        if by_height:
            self.show_result(model.compute_focal_rays(fan_rays=HEIGHT_RAY_COUNT), by_height)
        else:
            self.show_result(model.compute_focal_rays())

    def show_result(self, result: FocalRaysResult, by_height: bool = False) -> None:
        """Draw the rays, the image plane and each wavelength's best focus; with ``by_height``
        (and one wavelength), each ray in the colour of its height in the pupil."""
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.legend.clear()
        self._ranges = None
        if result.unavailable_reason:
            plot.setTitle(result.unavailable_reason, size="9pt")
            return
        plot.setTitle(None)
        plot.addLine(x=0, pen=pg.mkPen(palette.IMAGE, width=2))
        colours = palette.curve_colours([each.wavelength_nm for each in result.wavelengths])
        for rays, colour in zip(result.wavelengths, colours):
            if np.isfinite(rays.best_focus_mm):
                pale = pg.mkColor(colour)
                pale.setAlpha(FOCUS_LINE_ALPHA)
                plot.addLine(x=rays.best_focus_mm, pen=pg.mkPen(pale, width=5))
            if by_height and len(result.wavelengths) == 1 and rays.pupil_y is not None:
                self._plot_by_height(result.z_range_mm, rays)
                continue
            z, y = ray_line_segments(result.z_range_mm, rays)
            plot.plot(
                z, y, pen=pg.mkPen(colour), connect="finite", name=f"{rays.wavelength_nm:g} nm"
            )
        heights = np.concatenate(
            [np.concatenate([each.start_y_um, each.end_y_um]) for each in result.wavelengths]
        )
        reach = float(np.abs(heights).max(initial=0.0)) or 1.0
        self._ranges = (result.z_range_mm, (-1.05 * reach, 1.05 * reach))
        self.reset_view()

    def _plot_by_height(self, z_range_mm: tuple[float, float], rays: WavelengthRays) -> None:
        """Draw a fan of ``HEIGHT_RAY_COUNT`` rays, one line per height in its colour."""
        plot = self.plot_widget.getPlotItem()
        assert rays.pupil_y is not None  # compute_focal_rays always gives it
        # The rays that arrived, by their place in the fan of HEIGHT_RAY_COUNT.
        places = np.rint((rays.pupil_y + 1.0) * (HEIGHT_RAY_COUNT - 1) / 2.0).astype(int)
        classes = fan_ray_classes()[places]
        for height_class, colour in enumerate(palette.HEIGHT_COLOURS):
            mine = classes == height_class
            some = replace(rays, start_y_um=rays.start_y_um[mine], end_y_um=rays.end_y_um[mine])
            z, y = ray_line_segments(z_range_mm, some)
            plot.plot(z, y, pen=pg.mkPen(colour, width=1.5), connect="finite")

    def reset_view(self) -> None:
        """Show the whole of what was computed."""
        if self._ranges is not None:
            z_range, y_range = self._ranges
            self.plot_widget.getPlotItem().setRange(xRange=z_range, yRange=y_range, padding=0)

    def _on_entry_chosen(self, position: int) -> None:
        field_index = self.entry_box.itemData(position, Qt.ItemDataRole.UserRole)
        if field_index is not None:
            self.field_chosen.emit(field_index)
