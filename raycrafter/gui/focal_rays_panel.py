"""The "Rays at focus" tab: a close-up of the rays near the image plane, by wavelength (#82).
With one wavelength the rays are in the field's colour.

``FocalRaysPanel.refresh`` computes ``raycrafter.core.focal_rays`` on the model and draws it,
as the report does. The main window calls it while the tab shows, on every change (it takes
about a millisecond, #360). Unlike the other plots this one can be zoomed (wheel) and panned
(drag). With "Colour by height" (#360) the field's fan is the side view's 7 rays, each in the
colour of its height in the pupil (``core.height_colours``).

The image plane's line can be dragged, to move the image plane finely: a pixel here is a few
micrometres, against a fraction of a millimetre in the side view. While it is dragged the
frame stays still (distances are from where the plane was when the drag began), so the plane
is seen to sweep through the rays; on release it is redrawn about the plane's new place. A
zoom the user has made (wheel, or the - and + buttons, which zoom about the image plane) is
kept across updates until "Reset view" (the round arrow). The rays are drawn out to fill a
wider view than was worked out, back as far as the last lens.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtGui import QColor, QIcon, QPainter, QPainterPath, QPen, QPixmap
from PyQt6.QtWidgets import QComboBox, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.focal_rays import (
    FocalRaysResult,
    WavelengthRays,
    extended_rays,
    focus_groups,
)
from raycrafter.core.height_colours import HEIGHT_RAY_COUNT, fan_ray_classes
from raycrafter.core.model import OpticalModel
from raycrafter.core.plot_geometry import focus_entry_labels, ray_line_segments
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.lost_release import release_line
from raycrafter.gui.style import add_legend, colour_with_alpha, style_plot

FOCUS_LINE_ALPHA = 180  # of 255: the best foci are dashed, a little see-through
FOCUS_LINE_WIDTH_PX = 2
ZOOM_STEP = 2.0  # each click of + or - zooms by this much, about the image plane


def _zoom_icon(name: str) -> QIcon:
    """Small ink marks for the three zoom controls."""
    pixmap = QPixmap(64, 64)
    pixmap.fill(Qt.GlobalColor.transparent)
    painter = QPainter(pixmap)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing)
    painter.scale(4, 4)
    pen = QPen(QColor(palette.TOOL_INK), 1.5)
    pen.setCapStyle(Qt.PenCapStyle.RoundCap)
    painter.setPen(pen)
    if name == "Reset view":
        painter.drawArc(3, 3, 10, 10, -175 * 16, 270 * 16)
        arrow = QPainterPath()
        arrow.moveTo(9, 0)
        arrow.quadTo(7, 2, 4, 3.5)
        arrow.quadTo(7, 4, 9, 6.5)
        arrow.quadTo(7.8, 3, 9, 0)
        painter.fillPath(arrow, pen.color())
    else:
        painter.drawLine(3, 8, 13, 8)
        if name == "Zoom in":
            painter.drawLine(8, 3, 8, 13)
    painter.end()
    return QIcon(pixmap)


class FocalRaysPanel(QWidget):
    """A drop-down of the design's beams or points, over a close-up of the chosen one's rays.

    ``field_chosen`` is emitted with a field's number when the user picks another entry: the
    window then selects that field. The drop-down shows the entry of the selected field.
    """

    field_chosen = pyqtSignal(int)
    image_dragged = pyqtSignal(float)  # the z (mm) the image plane is dragged to
    drag_finished = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.single_field = QLabel()
        self.single_field.setObjectName("panelValue")
        self.entry_box = CurrentFirstComboBox()
        self.entry_box.setObjectName("focusField")
        self.entry_box.setAccessibleName("Field")
        self.entry_box.setToolTip("The beam or object point to draw, at every wavelength")
        self.entry_box.activated.connect(self._on_entry_chosen)
        # As wide as its longest entry, no wider, leaving room for the zoom buttons.
        self.entry_box.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToContents)
        self.zoom_out_button = QPushButton()
        self.zoom_out_button.setToolTip("Zoom out, about the image plane")
        self.zoom_out_button.clicked.connect(lambda: self.zoom(1.0 / ZOOM_STEP))
        self.reset_button = QPushButton()
        self.reset_button.setToolTip("Reset view: undo zooming and panning")
        self.reset_button.clicked.connect(self.reset_view)
        self.zoom_in_button = QPushButton()
        self.zoom_in_button.setToolTip("Zoom in, about the image plane")
        self.zoom_in_button.clicked.connect(lambda: self.zoom(ZOOM_STEP))

        self.plot_widget = pg.PlotWidget()
        style_plot(
            self.plot_widget, "distance from image plane (mm)", "height in y (µm)", zoomable=True
        )
        plot = self.plot_widget.getPlotItem()
        # A pale backing keeps the legend readable over the rays.
        self.legend = add_legend(plot, offset=(5, 5), brush=colour_with_alpha(palette.PAPER, 220))
        self.plots = (self.plot_widget,)
        self._ranges: tuple | None = None  # what "Reset view" goes back to
        self._drawn: list = []  # what show_result drew, taken away by the next one
        # The ray curves, each with its rays, to draw them out again as the view widens
        self._fans: list[tuple[pg.PlotDataItem, WavelengthRays]] = []
        self._result: FocalRaysResult | None = None
        self._zoomed = False  # the user has zoomed or panned since the last reset
        self._field_index: int | None = None  # whose rays are drawn
        plot.getViewBox().sigRangeChangedManually.connect(self._on_zoomed)
        plot.getViewBox().sigXRangeChanged.connect(self.fill_view_with_rays)
        self.image_z = 0.0  # the image plane's z (mm) when last drawn
        self._drag_start_z: float | None = None  # the image plane's z when a drag began
        # Kept across redraws (a drawn item taken off the plot would drop the mouse).
        self.image_line = pg.InfiniteLine(
            pos=0.0,
            angle=90,
            movable=True,
            pen=pg.mkPen(palette.IMAGE, width=2),
            hoverPen=pg.mkPen(palette.IMAGE, width=4),
        )
        self.image_line.setToolTip("The image plane: drag it to move it finely")
        self.image_line.setZValue(5)
        self.image_line.sigPositionChanged.connect(self._on_image_line_moved)
        self.image_line.sigPositionChangeFinished.connect(self._on_image_line_released)
        plot.addItem(self.image_line)

        controls = QHBoxLayout()
        controls.setSpacing(1)
        controls.addWidget(self.single_field)
        controls.addWidget(self.entry_box)
        controls.addSpacing(10)
        for button, name in (
            (self.zoom_out_button, "Zoom out"),
            (self.reset_button, "Reset view"),
            (self.zoom_in_button, "Zoom in"),
        ):
            button.setObjectName("focusZoom")
            button.setAccessibleName(name)
            button.setIcon(_zoom_icon(name))
            button.setFixedSize(25, 24)
            controls.addWidget(button)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        self.heading_controls = QWidget()
        controls.setContentsMargins(0, 0, 0, 0)
        self.heading_controls.setLayout(controls)
        layout.addWidget(self.heading_controls)
        layout.addWidget(self.plot_widget, stretch=1)

    def refresh(
        self, model: OpticalModel, by_height: bool = False, image_movable: bool = True
    ) -> None:
        """List the design's entries, and trace and draw the selected field's; ``by_height``:
        its fan is the 7 rays coloured by height. ``image_movable``: whether the image
        plane's line may be dragged (not with "Lock focus" on or its gap locked)."""
        state = model.state
        self.image_z = state.image_z
        movable = image_movable or self.image_line.moving
        self.image_line.setMovable(movable)
        if movable:  # the double arrow, as over the side view's planes
            self.image_line.setCursor(Qt.CursorShape.SizeHorCursor)
        else:
            self.image_line.unsetCursor()
        groups = focus_groups(state)
        self.entry_box.blockSignals(True)
        self.entry_box.clear()
        for group, label in zip(groups, focus_entry_labels(state, groups)):
            # The selected field stands for its group, so choosing the entry again keeps it.
            selected = state.selected_field_index
            self.entry_box.addItem(label, selected if selected in group else group[0])
        self.entry_box.setCurrentIndex(self.entry_box.findData(state.selected_field_index))
        self.entry_box.blockSignals(False)
        self.entry_box.setVisible(len(groups) > 1)
        self.single_field.setText(self.entry_box.currentText())
        self.single_field.setVisible(len(groups) == 1)
        if by_height:
            self.show_result(model.compute_focal_rays(fan_rays=HEIGHT_RAY_COUNT), by_height)
        else:
            self.show_result(model.compute_focal_rays())

    def show_result(self, result: FocalRaysResult, by_height: bool = False) -> None:
        """Draw the rays, the image plane and each wavelength's best focus; with ``by_height``
        (and one wavelength), each ray in the colour of its height in the pupil."""
        plot = self.plot_widget.getPlotItem()
        for item in self._drawn:
            plot.removeItem(item)
        self._drawn = []
        self._fans = []
        self._result = result
        self.legend.clear()
        if result.field_index != self._field_index:
            self._zoomed = False  # a zoom on one field's rays means nothing for another's
            self._field_index = result.field_index
        # Distances are drawn from the frame's origin: the image plane, or while it is
        # dragged, where it was when the drag began.
        shift = self.frame_shift_mm()
        self.image_line.blockSignals(True)
        self.image_line.setValue(shift)
        self.image_line.blockSignals(False)
        if result.unavailable_reason:
            plot.setTitle(result.unavailable_reason, size="9pt")
            self._ranges = None
            return
        plot.setTitle(None)
        for rays, colour in zip(result.wavelengths, result.colours):
            if np.isfinite(rays.best_focus_mm):
                pale = pg.mkColor(colour)
                pale.setAlpha(FOCUS_LINE_ALPHA)
                # Dashed, to tell them from the image plane's line, which can be dragged
                pen = pg.mkPen(pale, width=FOCUS_LINE_WIDTH_PX, style=Qt.PenStyle.DashLine)
                line = plot.addLine(x=rays.best_focus_mm + shift, pen=pen)
                self._drawn.append(line)
            if by_height and len(result.wavelengths) == 1 and rays.pupil_y is not None:
                self._plot_by_height(rays)
                continue
            curve = plot.plot(
                pen=pg.mkPen(colour), connect="finite", name=f"{rays.wavelength_nm:g} nm"
            )
            self._drawn.append(curve)
            self._fans.append((curve, rays))
        self.fill_view_with_rays()
        if self._drag_start_z is not None:
            return  # the frame stays still while the image plane is dragged
        heights = np.concatenate(
            [np.concatenate([each.start_y_um, each.end_y_um]) for each in result.wavelengths]
        )
        reach = float(np.abs(heights).max(initial=0.0)) or 1.0
        self._ranges = (result.z_range_mm, (-1.05 * reach, 1.05 * reach))
        if not self._zoomed:
            self.reset_view()

    def fill_view_with_rays(self, *_args) -> None:
        """Draw each fan from one edge of the view to the other, or as far as it was worked
        out if that is further."""
        if self._result is None or not self._fans:
            return
        shift = self.frame_shift_mm()
        left, right = self.plot_widget.getViewBox().viewRange()[0]
        for curve, rays in self._fans:
            z_range, longer = extended_rays(self._result, rays, left - shift, right - shift)
            z, y = ray_line_segments(z_range, longer)
            curve.setData(z + shift, y, connect="finite")

    def _plot_by_height(self, rays: WavelengthRays) -> None:
        """Make the curves of a fan of ``HEIGHT_RAY_COUNT`` rays, one line per height in its
        colour; ``fill_view_with_rays`` draws them."""
        plot = self.plot_widget.getPlotItem()
        assert rays.pupil_y is not None  # compute_focal_rays always gives it
        # The rays that arrived, by their place in the fan of HEIGHT_RAY_COUNT.
        places = np.rint((rays.pupil_y + 1.0) * (HEIGHT_RAY_COUNT - 1) / 2.0).astype(int)
        classes = fan_ray_classes()[places]
        for height_class, colour in enumerate(palette.HEIGHT_COLOURS):
            mine = classes == height_class
            some = replace(rays, start_y_um=rays.start_y_um[mine], end_y_um=rays.end_y_um[mine])
            curve = plot.plot(pen=pg.mkPen(colour, width=1.5), connect="finite")
            self._drawn.append(curve)
            self._fans.append((curve, some))

    def frame_shift_mm(self) -> float:
        """How far the image plane is from the frame's origin: 0 unless it is being dragged."""
        return 0.0 if self._drag_start_z is None else self.image_z - self._drag_start_z

    def is_dragging(self) -> bool:
        """True while the image plane's line is held."""
        return self.image_line.moving

    def end_drag(self) -> None:
        """Let go of the image plane's line, as a release of the mouse does."""
        release_line(self.image_line)

    def _on_image_line_moved(self) -> None:
        if not self.image_line.moving:
            return  # moved by the program, not the mouse
        if self._drag_start_z is None:
            self._drag_start_z = self.image_z
        self.image_dragged.emit(self._drag_start_z + self.image_line.value())

    def _on_image_line_released(self) -> None:
        shift = self.frame_shift_mm()
        self._drag_start_z = None
        if self._zoomed:  # the next redraw is about the new plane: move the view to match
            view_box = self.plot_widget.getViewBox()
            (left, right), y_range = view_box.viewRange()
            view_box.setRange(xRange=(left - shift, right - shift), yRange=y_range, padding=0)
        self.drag_finished.emit()

    def zoom(self, factor: float) -> None:
        """Magnify the view ``factor`` times (less than 1 zooms out), about the image plane
        and the chief ray, so the plane stays where it is on screen."""
        view_box = self.plot_widget.getViewBox()
        (left, right), (bottom, top) = view_box.viewRange()
        plane = self.image_line.value()
        if not left <= plane <= right:  # panned off screen: about the middle instead
            plane = 0.5 * (left + right)
        middle_y = 0.5 * (bottom + top)
        view_box.setRange(
            xRange=(plane + (left - plane) / factor, plane + (right - plane) / factor),
            yRange=(middle_y + (bottom - middle_y) / factor, middle_y + (top - middle_y) / factor),
            padding=0,
        )
        self._zoomed = True

    def _on_zoomed(self, *_args) -> None:
        self._zoomed = True

    def reset_view(self) -> None:
        """Show the whole of what was computed."""
        self._zoomed = False
        if self._ranges is not None:
            z_range, y_range = self._ranges
            self.plot_widget.getPlotItem().setRange(xRange=z_range, yRange=y_range, padding=0)

    def _on_entry_chosen(self, position: int) -> None:
        field_index = self.entry_box.itemData(position, Qt.ItemDataRole.UserRole)
        if field_index is not None:
            self.field_chosen.emit(field_index)
