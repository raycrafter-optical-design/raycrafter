"""The "Quality 2D" tab (#645): the Strehl ratio or the RMS wavefront error over both angles of a
scan (``core.scan_map``), a coloured cell for each pair of angles with its value written in it.

It is there only with two scanners that turn (``AnalysisTabControl.show_present_tabs``); if they all scan the same
way it says so in place of the map (#652). A map takes from under a second to several, so it is worked
out on a thread of its own on a copy of the design (``star_panels.PicturePanel``), only while its tab is in
front and nothing is dragged. Changing between the two values draws the same map again.

The words, colours and marks are the core's, as in the web report (``report.scan_map_report``).
"""

from __future__ import annotations

import copy

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, QRectF, Qt
from PyQt6.QtGui import QFont, QFontMetricsF, QPolygonF
from PyQt6.QtWidgets import QButtonGroup

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.scan_map import (
    GRID_SIZES,
    RMS_WAVEFRONT,
    STREHL,
    ScanMapResult,
    angle_ticks,
    axis_label,
    cell_colour,
    cell_position_text,
    cell_text,
    cell_value_lines,
    compute_scan_map,
    ink_on,
    is_marked,
    same_map_field_index,
    title_text,
    top_of_scale,
)
from raycrafter.gui.bar_controls import page_row
from raycrafter.gui.own_focus_row import OwnFocusRow
from raycrafter.gui.star_panels import PicturePanel
from raycrafter.gui.style import notes_tooltip, plot_choices

# In the order, and at the end of the row, that the "Quality" tab has them
VIEW_NAMES = (RMS_WAVEFRONT, STREHL)
GRID_NAMES = tuple(f"{size} × {size}" for size in GRID_SIZES)
LARGEST_TEXT_PX, SMALLEST_TEXT_PX = 13, 7
TEXT_SHARE = 0.86  # of a cell's width that its value may take
CORNER_SHARE = 0.12  # of a cell's sides that a missing corner takes
REASON_WIDTH_PX = 260
FRAME_INSET = 0.07  # of a cell, between its edge and the frame of a diffraction-limited one


class ScanMapPanel(PicturePanel):
    """The map, with buttons for the value shown and the number of cells."""

    background, title_colour = palette.PAPER, palette.TEXT

    def __init__(self) -> None:
        super().__init__("", "", zoomable=False)
        plot = self.plot_widget.getPlotItem()
        plot.showGrid(x=False, y=False)
        self.view_buttons, self.grid_buttons = QButtonGroup(self), QButtonGroup(self)
        self.own_focus = OwnFocusRow()
        self.layout().insertWidget(1, self.own_focus)  # over the map
        row = page_row(self.controls)
        row.addWidget(plot_choices(self.grid_buttons, GRID_NAMES))
        row.addWidget(plot_choices(self.view_buttons, VIEW_NAMES))
        self.choose(STREHL)
        self.view_buttons.idToggled.connect(self._on_view_toggled)
        self.grid_buttons.idToggled.connect(self._on_grid_toggled)
        self.notes.hide()  # no line under the map, which has its room (Rob)
        self.notes_text = ""  # what it would say: the tooltip beside the cells
        self.result: ScanMapResult | None = None
        self.reason_text: pg.TextItem | None = None  # why there is no map, while there is none
        self.texts: list[pg.TextItem] = []  # the cells' values, row by row from the lowest angle
        plot.getViewBox().sigResized.connect(lambda _box: self._fit_texts())
        self.plot_widget.scene().sigMouseMoved.connect(self._show_cell_under_pointer)

    def _on_view_toggled(self, _number: int, chosen: bool) -> None:
        if chosen:  # the button ticked; the other, unticked, has its own signal
            self.redraw()
            if self.result is not None and self.job.latest_key != self.job.shown_key:
                self.say_computing()  # still of the design before: its successor is on the way

    def _on_grid_toggled(self, _number: int, chosen: bool) -> None:
        if chosen:
            self.settings_changed.emit()

    @property
    def view(self) -> str:
        """The value shown, one of ``scan_map.VIEWS``."""
        return VIEW_NAMES[self.view_buttons.checkedId()]

    def choose(self, view: str) -> None:
        """Show one of ``scan_map.VIEWS``, as if its button were clicked."""
        self.view_buttons.button(VIEW_NAMES.index(view)).setChecked(True)

    @property
    def grid_size(self) -> int:
        """How many cells each way the map has."""
        return GRID_SIZES[self.grid_buttons.checkedId()]

    def refresh(self, model: OpticalModel) -> None:
        """Work out the design's map on a thread; it is drawn when it comes. Every position of the
        scan has the same map, so choosing another asks for nothing new."""
        size = self.grid_size
        self.own_focus.show_design(model.state)
        state = copy.copy(model.state)
        state.selected_field_index = same_map_field_index(state)
        self.request(state, lambda state: compute_scan_map(state, size), "scan_map", size)

    def _on_finished(self, result: object) -> None:
        if isinstance(result, Exception):  # nothing may bring the map before back
            self.result, self.texts = None, []
            self.own_focus.show_sheet(None)
            self.notes_text = ""
        super()._on_finished(result)

    def show_result(self, result: ScanMapResult) -> None:
        """Draw a map; with none, the title says why."""
        self.result = result
        self.own_focus.show_sheet(result.sheet, result.thin_lens_note)
        self.redraw()

    def redraw(self) -> None:
        """Draw the last map's Strehl ratio or wavefront error, as the buttons say."""
        result, view = self.result, self.view
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.texts, self.reason_text = [], None
        if result is None:
            return
        self.plot_widget.setToolTip("")
        self.notes_text = ""
        if result.unavailable_reason:
            self._say(result.unavailable_reason)
            return
        self.set_title(title_text(result, view))
        self._draw_cells(result, view)
        for side, name, angles in (
            ("bottom", result.across_name, result.across_deg),
            ("left", result.up_name, result.up_deg),
        ):
            plot.setLabel(side, axis_label(name))
            ticks = [(float(angle), text) for angle, text in zip(angles, angle_ticks(angles))]
            labelled = ticks if len(ticks) <= GRID_SIZES[0] else ticks[::2]
            plot.getAxis(side).setTicks([labelled, []])
        step_x, step_y = (each[1] - each[0] for each in (result.across_deg, result.up_deg))
        plot.setRange(
            xRange=(result.across_deg[0] - step_x / 2, result.across_deg[-1] + step_x / 2),
            yRange=(result.up_deg[0] - step_y / 2, result.up_deg[-1] + step_y / 2),
            padding=0,
        )
        plane = [result.evaluation_plane] if result.evaluation_plane else []
        self.notes_text = notes_tooltip([*plane, *result.notes])
        self.plot_widget.setToolTip(self.notes_text)
        self._fit_texts()

    def _say(self, reason: str) -> None:
        """Why there is no map, in its place."""
        plot = self.plot_widget.getPlotItem()
        self.set_title("No map")
        self.plot_widget.setToolTip(reason)
        for side in ("bottom", "left"):
            plot.setLabel(side, "")
            plot.getAxis(side).setTicks([[], []])
        plot.setRange(xRange=(-1.0, 1.0), yRange=(-1.0, 1.0), padding=0)
        said = pg.TextItem(reason, color=palette.TEXT, anchor=(0.5, 0.5))
        said.setTextWidth(REASON_WIDTH_PX)
        plot.addItem(said)
        self.reason_text = said

    def _draw_cells(self, result: ScanMapResult, view: str) -> None:
        """Draw every cell in its colour, with its value, its frame and its missing corner."""
        plot = self.plot_widget.getPlotItem()
        values, marked = result.values(view), is_marked(result, view)
        top = top_of_scale(result, view)
        step_x, step_y = (each[1] - each[0] for each in (result.across_deg, result.up_deg))
        for row, y in enumerate(result.up_deg):
            for column, x in enumerate(result.across_deg):
                colour = cell_colour(float(values[row, column]), view, top)
                ink = ink_on(colour)
                cell = pg.QtWidgets.QGraphicsRectItem(
                    QRectF(x - step_x / 2, y - step_y / 2, step_x, step_y)
                )
                cell.setBrush(pg.mkBrush(colour or palette.PAPER))
                cell.setPen(pg.mkPen(palette.PAPER if colour else palette.BORDER_SOFT))
                plot.addItem(cell)
                if marked[row, column]:
                    inset_x, inset_y = (0.5 - FRAME_INSET) * step_x, (0.5 - FRAME_INSET) * step_y
                    frame = pg.QtWidgets.QGraphicsRectItem(
                        QRectF(x - inset_x, y - inset_y, 2 * inset_x, 2 * inset_y)
                    )
                    frame.setPen(pg.mkPen(ink, width=2))
                    plot.addItem(frame)
                if result.vignetted[row, column]:
                    right, upper = x + step_x / 2, y + step_y / 2
                    corner = pg.QtWidgets.QGraphicsPolygonItem(
                        QPolygonF(
                            [
                                QPointF(right - CORNER_SHARE * step_x, upper),
                                QPointF(right, upper),
                                QPointF(right, upper - CORNER_SHARE * step_y),
                            ]
                        )
                    )
                    corner.setBrush(pg.mkBrush(palette.PAPER))
                    corner.setPen(pg.mkPen(None))
                    plot.addItem(corner)
                # Two words have a line each, as a cell is narrow
                text = pg.TextItem(
                    cell_text(result, view, row, column).replace(" l", "\nl"),
                    color=ink,
                    anchor=(0.5, 0.5),
                )
                text.setPos(x, y)
                text.setZValue(10)
                plot.addItem(text)
                self.texts.append(text)

    def _fit_texts(self) -> None:
        """Letter the cells as large as the widest value, and two lines, leave room for."""
        if not self.texts or self.result is None:
            return
        box = self.plot_widget.getPlotItem().getViewBox()
        count = self.result.across_deg.size
        width_px, height_px = TEXT_SHARE * box.width() / count, box.height() / count
        words = {line for text in self.texts for line in text.toPlainText().split("\n")}
        lines = max(text.toPlainText().count("\n") + 1 for text in self.texts)
        font = QFont(self.font())
        for size_px in range(LARGEST_TEXT_PX, SMALLEST_TEXT_PX - 1, -1):
            font.setPixelSize(size_px)
            metrics = QFontMetricsF(font)
            widest_px = max(metrics.horizontalAdvance(word) for word in words)
            if widest_px <= width_px and lines * metrics.height() <= height_px:
                break
        for text in self.texts:
            text.textItem.document().setDocumentMargin(0)
            text.textItem.document().setDefaultTextOption(
                pg.QtGui.QTextOption(Qt.AlignmentFlag.AlignHCenter)
            )
            text.setFont(font)
            text.textItem.setTextWidth(text.textItem.document().idealWidth())
            text.updateTextPos()

    def _show_cell_under_pointer(self, scene_point) -> None:
        """Name the cell under the pointer in the plot's tooltip, with both its values; beside the
        cells, the notes on the map."""
        result = self.result
        if result is None or result.unavailable_reason:
            return
        point = self.plot_widget.getPlotItem().getViewBox().mapSceneToView(scene_point)
        place = []
        for angle, angles in ((point.x(), result.across_deg), (point.y(), result.up_deg)):
            number = round((angle - angles[0]) / (angles[1] - angles[0]))
            if not 0 <= number < angles.size:
                self.plot_widget.setToolTip(self.notes_text)
                return
            place.append(number)
        column, row = place
        lines = [cell_position_text(result, row, column), *cell_value_lines(result, row, column)]
        self.plot_widget.setToolTip("\n".join(lines))
