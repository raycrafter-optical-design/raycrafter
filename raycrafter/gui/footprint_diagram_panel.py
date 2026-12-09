"""The "Footprint diagram" tab (#238): every field's rays on one surface, as Zemax's.

A drop-down above the plot lists every element, each surface of a lens and the image plane;
the plot shows the rim rays of every field (an outline of its beam, as Zemax's) in its colour
and marker (hollow where the surface cuts them off; "Fill beams" adds the rays over each beam's
area), the surface's clear aperture as a circle and a legend, and two lines of text give
Zemax's numbers. ``FootprintDiagramPanel.refresh`` computes ``raycrafter.core.footprint_diagram``
on the model and draws it, as the report does (``raycrafter.report.footprint_figures``); the
main window calls it only while the tab shows, once changes have settled.

With a tissue phantom in the design the plot shows its photons on the surface instead, as a
density image (``gui.phantom_density``), worked out on a thread; the object points' rays are
left out (they are the phantom's emitters, not its light) and "Fill beams" is greyed out.
"""

from __future__ import annotations

import math

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QHBoxLayout, QLabel, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.field_colours import field_colours
from raycrafter.core.footprint_diagram import (
    IMAGE_PLANE,
    FootprintDiagramResult,
    FootprintSurface,
    compact_summary_lines,
    default_surface,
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
from raycrafter.core.plot_geometry import circle_outline
from raycrafter.core.state import OpticalState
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
from raycrafter.gui.style import style_plot

# One pyqtgraph symbol for each field, in turn, as Zemax gives each its own.
FIELD_SYMBOLS = ("o", "s", "t", "d", "t1", "star", "x")
RAY_SIZE_PX = 4
SUMMARY_FONT_SCALE = 0.9
LEGEND_MIN_WIDTH_PX = 120  # the legend's column beside the plot: as wide as its text, within
LEGEND_MAX_WIDTH_PX = 360  # these bounds, and at most this share of the panel's width, so
LEGEND_MAX_SHARE = 0.45  # the plot keeps room (an extreme legend is then cut off at the right)
LEGEND_MARGIN_PX = 8
LEGEND_LEAST_HEIGHT_PX = 50  # below this the view is not laid out yet: one column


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
        self.fill_beams_box = QCheckBox("Fill beams")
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
        # The legend sits beside the plot, not over it: with many fields it would hide the rays
        # and the aperture.
        self.legend_view = pg.GraphicsView()
        self.legend_view.setBackground(palette.PAPER)
        self.legend_view.setFixedWidth(LEGEND_MIN_WIDTH_PX)
        self.legend_view.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Ignored)
        self.legend = pg.LegendItem(offset=(0, 0), labelTextSize="8pt")
        self.legend_view.setCentralItem(self.legend)
        self.plots = (self.plot_widget,)
        # The summary below wraps, so this panel's height depends on its width and the window's
        # layout asks for it. A plot widget and a graphics view each ask for ~480 px, which
        # then pushed the bottom row up and squeezed the side view away (#288): ignore both.
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.summary = QLabel()
        self.summary.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        font = self.summary.font()
        font.setPointSizeF(font.pointSizeF() * SUMMARY_FONT_SCALE)
        self.summary.setFont(font)
        # Wraps rather than being cut off (several wavelengths are long); three lines high
        # whatever it says, so the plot does not jump as the surface changes.
        self.summary.setWordWrap(True)
        self.summary.setMinimumHeight(3 * self.summary.fontMetrics().lineSpacing())
        self.summary.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)

        controls = QHBoxLayout()
        controls.addWidget(QLabel("Surface"))
        controls.addWidget(self.surface_box, stretch=1)
        controls.addWidget(self.fill_beams_box)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addLayout(controls)
        plot_row = QHBoxLayout()
        plot_row.setSpacing(2)
        plot_row.addWidget(self.plot_widget, stretch=1)
        plot_row.addWidget(self.legend_view)
        layout.addLayout(plot_row, stretch=1)
        layout.addWidget(self.summary)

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
        plot.setTitle(result.label, size="10pt")
        lines = compact_summary_lines(result)
        self.summary.setText("<br>".join(lines))
        self.plot_widget.setToolTip(headline_text(result))
        if result.unavailable_reason:
            return

        if result.radius_mm is not None:
            plot.plot(*circle_outline(result.radius_mm), pen=pg.mkPen(palette.APERTURE, width=2))
        colours = field_colours(state)
        several_wavelengths = len(result.wavelengths_nm) > 1
        for footprint in result.footprints:
            colour = colours[footprint.field_index]
            symbol = FIELD_SYMBOLS[footprint.field_index % len(FIELD_SYMBOLS)]
            x, y, inside = rays_drawn(footprint, self.fill_beams_box.isChecked())
            drawn = pg.ScatterPlotItem(
                x=x[inside], y=y[inside], symbol=symbol, size=RAY_SIZE_PX, pen=None, brush=colour
            )
            plot.addItem(drawn)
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
            if np.isfinite(footprint.chief_ray_point).all():
                plot.addItem(
                    pg.ScatterPlotItem(
                        x=[footprint.chief_ray_point[0]],
                        y=[footprint.chief_ray_point[1]],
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
        the picture shown stays (faded by its caption) until they come."""
        work = run_on_copy(state, lambda copied: design_phantom_on_surface(copied, surface))
        if self.phantom_job.request(design_key(state, key), work):
            self.summary.setText(COMPUTING_TEXT)

    def show_phantom(self, result: PhantomOnSurface | Exception) -> None:
        """Draw the phantom's photons on the surface as a density image, with its aperture."""
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.legend.clear()
        if isinstance(result, Exception):
            self.summary.setText(f"Tissue phantom: {result}")
            return
        plot.setTitle(f"{result.surface.label}: tissue phantom", size="10pt")
        if result.unavailable_reason:
            self.summary.setText(f"Tissue phantom: {result.unavailable_reason}")
            return
        half_width = phantom_view_half_width_mm(result.radius_mm, result.x_mm, result.y_mm)
        self.density.show(density_image(result.x_mm, result.y_mm, result.photons, half_width))
        plot.addItem(self.density.item)
        if result.radius_mm is not None:
            outline = circle_outline(result.radius_mm)
            plot.plot(*outline, pen=pg.mkPen(palette.PAPER, width=OUTLINE_UNDERLAY_PX))
            plot.plot(*outline, pen=pg.mkPen(palette.APERTURE, width=2))
            inside = (
                f"{share_text(result.fraction_inside)} inside the "
                f"\u00d8{2 * result.radius_mm:.4g} mm aperture"
            )
        else:
            inside = "no clear aperture"
        self.summary.setText(
            f"Tissue phantom photons ({SCALE_TEXT}): {share_text(result.fraction_arriving)} of "
            f"those emitted reach this surface, {inside}"
        )
        self.plot_widget.setToolTip("")
        plot.setRange(xRange=(-half_width, half_width), yRange=(-half_width, half_width), padding=0)
        self.fit_legend()

    def fit_legend(self) -> None:
        """Give the legend as many columns as its height needs to fit beside the plot, and its
        view the width of the text (long labels, with wavelengths, are not cut off)."""
        self.legend.setColumnCount(1)
        height_px = self.legend_view.height()
        if height_px >= LEGEND_LEAST_HEIGHT_PX:
            needed = math.ceil(self.legend_text_size().height() / height_px)
            self.legend.setColumnCount(max(1, needed))
        width_px = self.legend_text_size().width() + LEGEND_MARGIN_PX
        widest_px = min(LEGEND_MAX_WIDTH_PX, LEGEND_MAX_SHARE * self.width())
        self.legend_view.setFixedWidth(int(max(min(width_px, widest_px), LEGEND_MIN_WIDTH_PX)))

    def legend_text_size(self):
        """The size its entries need (QSizeF, px): the legend item itself is stretched to fill
        its view."""
        return self.legend.layout.effectiveSizeHint(Qt.SizeHint.PreferredSize)

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """Re-fit the legend's columns to the new height."""
        super().resizeEvent(event)
        self.fit_legend()

    def _on_surface_chosen(self, position: int) -> None:
        key = self.surface_box.itemData(position, Qt.ItemDataRole.UserRole)
        if key is not None:
            self.chosen_key = key
            self.choice_changed.emit()
