"""The "Footprints" tab (#238): every field's rays on one surface, as Zemax's.

A drop-down above the plot lists every element, each surface of a lens and the image plane; the
plot shows the rim rays of every field (an outline of its beam, as Zemax's) in its colour and
marker (hollow where the surface cuts them off; "Fill beams" adds the rays over each beam's
area), the surface's clear aperture as a circle and a legend over the plot; Zemax's numbers
are in the plot's tooltip. Footprints that are tiny dots far apart, as at an image, are each
drawn magnified in place, the title saying by how much
(``core.footprint_diagram.footprint_magnification``). ``FootprintDiagramPanel.refresh``
computes ``raycrafter.core.footprint_diagram`` on the model and draws it, as the report does
(``raycrafter.report.footprint_figures``); the main window calls it only while the tab shows,
once changes have settled.

With a tissue phantom in the design the plot shows its photons on the surface instead, as a
density image (``gui.phantom_density``), worked out on a thread; the object points' rays are
left out (they are the phantom's emitters, not its light) and "Fill beams" is greyed out.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core import scanners
from raycrafter.core.field_colours import field_colours
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    FootprintDiagramResult,
    FootprintSurface,
    default_surface,
    footprint_magnification,
    footprint_surfaces,
    headline_text,
    legend_label,
    rays_drawn,
    view_half_width_mm,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.phantom_footprint import (
    PhantomOnSurface,
    density_image,
    design_phantom_on_surface,
)
from raycrafter.core.phantom_footprint import view_half_width_mm as phantom_view_half_width_mm
from raycrafter.core.plot_geometry import opening_outline
from raycrafter.core.state import OpticalState
from raycrafter.gui.analysis_panels import LEGEND_OFFSET_PX, corner_away_from_data
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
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
from raycrafter.gui.style import (
    LEGEND_MARGINS_PX,
    add_legend,
    check_box,
    colour_with_alpha,
    style_plot,
)

# One pyqtgraph symbol for each field, in turn, as Zemax gives each its own.
FIELD_SYMBOLS = ("o", "s", "t", "d", "t1", "star", "x")
RAY_SIZE_PX = 4
LEGEND_ROW_HEIGHT_PX = 20  # pyqtgraph's: the height of its symbol samples


def surface_key(state: OpticalState, surface: FootprintSurface) -> str:
    """What names a surface so that it survives edits: its element's id (``IMAGE_PLANE`` for
    the image plane) and its number in the element, as text (a drop-down's data)."""
    if surface.element_index is None:
        return IMAGE_PLANE
    return f"{state.elements[surface.element_index].element_id}:{surface.surface_number}"


class FootprintDiagramPanel(QWidget):
    """A drop-down of surfaces over the footprint diagram of the chosen one, and its numbers.

    Until the user picks a surface the panel follows ``default_surface`` (the back aperture,
    else the stop, else the first lens); once they have, it keeps their choice for as long as
    that element is on the bench. ``choice_changed`` is emitted when they pick one: the window
    then recomputes.
    """

    choice_changed = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.surface_box = CurrentFirstComboBox()
        self.surface_box.setToolTip(
            "The surface to look at: any element, each surface of a lens, or the image plane"
        )
        self.surface_box.activated.connect(self._on_surface_chosen)
        self.fill_beams_box = check_box("Fill beams")
        self.fill_beams_box.setToolTip(
            "Off: only the rays round the edge of each beam, an outline per field, as Zemax's "
            "Footprint Diagram. On: also the rays over the beam's area"
        )
        self.fill_beams_box.toggled.connect(lambda _checked: self.choice_changed.emit())
        self.chosen_key: str | None = None  # None until the user picks one
        self.phantom_job = PhantomJob(self)
        self.phantom_job.finished.connect(self.show_phantom)
        self.density = DensityLayer()

        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, "x (mm)", "y (mm)")
        plot = self.plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        # Over the plot, as the focus rays' (Rob 261214): beside it, it took too much room. A
        # pale backing keeps it readable over the rays.
        self.legend = add_legend(
            plot,
            offset=(LEGEND_OFFSET_PX, LEGEND_OFFSET_PX),
            brush=colour_with_alpha(palette.PAPER, 220),
            labelTextSize="8pt",
        )
        plot.getViewBox().sigResized.connect(self.fit_legend)
        self.drawn_points: list[tuple[np.ndarray, np.ndarray]] = []  # for the legend's corner
        self.plots = (self.plot_widget,)
        # A plot widget asks for ~480 px of height, which squeezed the side view away (#288).
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        controls = QHBoxLayout()
        self.surface_box.setAccessibleName("Surface")
        self.surface_box.setMinimumWidth(183)
        self.surface_box.setMaximumWidth(225)
        controls.addWidget(self.surface_box, stretch=1)
        controls.addWidget(self.fill_beams_box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.heading_controls = QWidget()
        controls.setContentsMargins(0, 0, 0, 0)
        self.heading_controls.setLayout(controls)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.plot_widget, stretch=1)

    def refresh(self, model: OpticalModel) -> None:
        """List the design's surfaces, and trace and draw the chosen one's footprint."""
        state = model.state
        surfaces = footprint_surfaces(state)
        keys = [surface_key(state, surface) for surface in surfaces]
        if self.chosen_key not in keys:
            self.chosen_key = None  # the element was removed: follow the default again
        shown = self.chosen_key or surface_key(state, default_surface(state))
        self.surface_box.blockSignals(True)
        self.surface_box.clear()
        for key, surface in zip(keys, surfaces):
            self.surface_box.addItem(surface.label, key)
        self.surface_box.setCurrentIndex(self.surface_box.findData(shown))
        self.surface_box.blockSignals(False)
        self.heading_controls.setToolTip(self.surface_box.currentText())
        surface = surfaces[keys.index(shown)]
        self.fill_beams_box.setEnabled(state.tissue_phantom is None)
        if state.tissue_phantom is not None:
            self.request_phantom(state, surface, shown)
            return
        self.phantom_job.forget()
        element = IMAGE_PLANE if surface.is_image_plane else surface.element_index
        number = None if surface.is_image_plane else surface.surface_number
        self.show_result(state, model.compute_footprint_diagram(element, number))

    def show_result(self, state: OpticalState, result: FootprintDiagramResult) -> None:
        """Draw the rays of every field, the clear aperture, the legend and the numbers."""
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.legend.clear()
        self.drawn_points = []
        magnified = footprint_magnification(result)
        title = result.label
        if magnified is not None:
            title += f" · footprints ×{magnified.factor}"
        plot.setTitle(title if magnified is not None else None, size="10pt")
        self.plot_widget.setToolTip(headline_text(result))  # the numbers, on hover
        if result.unavailable_reason:
            plot.setTitle(f"{result.label}: no light (hover for why)", size="10pt")
            return

        if result.radius_mm is not None:
            plot.plot(
                *opening_outline(result.radius_mm, result.rectangle_half_sides_mm),
                pen=pg.mkPen(palette.APERTURE, width=2),
            )
        colours = field_colours(state)
        several_wavelengths = len(result.wavelengths_nm) > 1
        # With scanners there is a field per scan point: a legend of them hides the plot (Rob,
        # 261221), and the points' places say which is which.
        with_legend = not scanners.has_scanners(state)
        fill_beams = self.fill_beams_box.isChecked() or result.has_beam_without_rim
        for number, footprint in enumerate(result.footprints):
            colour = colours[footprint.field_index]
            symbol = FIELD_SYMBOLS[footprint.field_index % len(FIELD_SYMBOLS)]
            x, y, inside = rays_drawn(footprint, fill_beams)
            chief_x, chief_y = footprint.chief_ray_point
            if magnified is not None:  # about its own centre, which stays put
                factor, (middle_x, middle_y) = magnified.factor, magnified.centres_mm[number]
                x, y = middle_x + factor * (x - middle_x), middle_y + factor * (y - middle_y)
            self.drawn_points.append((x, y))
            drawn = pg.ScatterPlotItem(
                x=x[inside], y=y[inside], symbol=symbol, size=RAY_SIZE_PX, pen=None, brush=colour
            )
            plot.addItem(drawn)
            if with_legend:
                self.legend.addItem(drawn, legend_label(state, footprint, several_wavelengths))
            cut_off = ~inside
            if cut_off.any():  # hollow: the surface stops these
                plot.addItem(
                    pg.ScatterPlotItem(
                        x=x[cut_off],
                        y=y[cut_off],
                        symbol=symbol,
                        size=RAY_SIZE_PX,
                        pen=pg.mkPen(colour),
                        brush=None,
                    )
                )
            # A magnified footprint has no cross: it would hide the little shape.
            if magnified is None and np.isfinite((chief_x, chief_y)).all():
                plot.addItem(
                    pg.ScatterPlotItem(
                        x=[chief_x],
                        y=[chief_y],
                        symbol="+",
                        size=11,
                        pen=pg.mkPen(colour, width=1.5),
                        brush=None,
                    )
                )
        half_width = view_half_width_mm(result)
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        self.fit_legend()

    def request_phantom(self, state: OpticalState, surface: FootprintSurface, key: str) -> None:
        """Start tracing the phantom's photons to the surface, unless they are shown already;
        the picture shown stays with a title saying so, until they come."""
        work = run_on_copy(state, lambda copied: design_phantom_on_surface(copied, surface))
        if self.phantom_job.request(design_key(state, key), work):
            self.plot_widget.getPlotItem().setTitle(COMPUTING_TEXT, size="10pt")

    def show_phantom(self, result: PhantomOnSurface | Exception) -> None:
        """Draw the phantom's photons on the surface as a density image, with its aperture."""
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.legend.clear()
        self.drawn_points = []
        if isinstance(result, Exception):
            plot.setTitle("Tissue phantom: failed (hover for why)", size="10pt")
            self.plot_widget.setToolTip(f"Tissue phantom: {result}")
            return
        plot.setTitle(f"{result.surface.label}: tissue phantom", size="10pt")
        if result.unavailable_reason:
            plot.setTitle(f"{result.surface.label}: no photons (hover for why)", size="10pt")
            self.plot_widget.setToolTip(f"Tissue phantom: {result.unavailable_reason}")
            return
        half_width = phantom_view_half_width_mm(result.opening_reach_mm, result.x_mm, result.y_mm)
        self.density.show(density_image(result.x_mm, result.y_mm, result.photons, half_width))
        plot.addItem(self.density.item)
        if result.radius_mm is not None:
            outline = opening_outline(result.radius_mm, result.rectangle_half_sides_mm)
            plot.plot(*outline, pen=pg.mkPen(palette.PAPER, width=OUTLINE_UNDERLAY_PX))
            plot.plot(*outline, pen=pg.mkPen(palette.APERTURE, width=2))
            size = f"\u00d8{2 * result.radius_mm:.4g}"
            if result.rectangle_half_sides_mm is not None:
                half_width_mm, half_height_mm = result.rectangle_half_sides_mm
                size = f"{2 * half_width_mm:.4g} \u00d7 {2 * half_height_mm:.4g}"
            inside = f"{share_text(result.fraction_inside)} inside the {size} mm aperture"
        else:
            inside = "no clear aperture"
        self.plot_widget.setToolTip(
            f"Tissue phantom photons ({SCALE_TEXT}): {share_text(result.fraction_arriving)} of "
            f"those emitted reach this surface, {inside}"
        )
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        self.fit_legend()

    def fit_legend(self) -> None:
        """Give the legend as many columns as its height needs to fit in the plot, and put it
        in the corner with the fewest rays under it."""
        view_box = self.plot_widget.getViewBox()
        self.legend.setColumnCount(1)
        height_px = view_box.height() - 2 * LEGEND_OFFSET_PX - 2 * LEGEND_MARGINS_PX[1]
        rows = int(height_px // LEGEND_ROW_HEIGHT_PX)
        if rows > 1:  # fewer: the plot is not laid out yet
            self.legend.setColumnCount(max(1, math.ceil(len(self.legend.items) / rows)))
        x_range, y_range = view_box.viewRange()
        self.legend.setOffset(corner_away_from_data(self.drawn_points, x_range, y_range))

    def _on_surface_chosen(self, position: int) -> None:
        key = self.surface_box.itemData(position, Qt.ItemDataRole.UserRole)
        if key is not None:
            self.chosen_key = key
            self.choice_changed.emit()
