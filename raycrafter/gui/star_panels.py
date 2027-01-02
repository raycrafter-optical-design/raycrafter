"""The star pictures (#379): the "Stars" tab (a field of stars, ``core.star_field``) and the
"Star test" tab (one star in and out of focus, ``core.star_test``).

Each takes a fraction of a second to a second, so it is worked out on a thread of its own
(``phantom_density.PhantomJob``) on a copy of the design, and only while its tab is in front
once changes have settled (``MainWindow.plot_updates``); the picture shown stays, its title
saying it is being worked out, until the new one comes. A result for a design that has since
changed is dropped.

The pictures are those of the report (``raycrafter.report.star_figures``): the same titles
and the same values on the screen (``StarFieldResult.shown``, ``StarTestFrame.shown``). One
short line under each says what to bear in mind (the notes of the result); it keeps its room
when empty, so that nothing moves as it comes and goes.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from raycrafter import palette
from raycrafter.core.model import OpticalModel
from raycrafter.core.star_field import MAGNIFICATIONS, StarFieldResult, compute_star_field
from raycrafter.core.star_test import (
    DEFAULT_LARGEST_DEFOCUS_WAVES,
    DEFOCUS_RANGE_WAVES,
    StarTestResult,
    compute_star_test,
    frame_title,
    frame_width_text,
)
from raycrafter.core.state import OpticalState
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row
from raycrafter.gui.phantom_density import PhantomJob, design_key, run_on_copy
from raycrafter.gui.style import SquareView, label_axes_inside, style_plot
from raycrafter.report.star_figures import star_field_title

AUTOMATIC = 0.0  # in the width box and the magnification drop-down: chosen for the design
COMPUTING_SUFFIX = ": working it out…"
FRAME_GAP = 0.08  # between the star test's frames, in frame widths
LABEL_ROOM = 0.22  # above and below each frame, for its title and width, in frame widths


class NoteLine(QLabel):
    """The one short line under a picture: muted, its room kept, cut short with "…" to its
    width (again whenever that changes); ``full_text`` is all of it."""

    def __init__(self) -> None:
        super().__init__("")
        self.full_text = ""
        self.setStyleSheet(f"color: {palette.TEXT_MUTED};")
        self.setMinimumWidth(1)  # a long note must not force the pane wider
        self.setFixedHeight(self.fontMetrics().height())
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def show_notes(self, notes: list[str]) -> None:
        """Put the notes on the line, in order, joined by " · "."""
        self.full_text = " · ".join(note for note in notes if note)
        self._fit()

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        super().resizeEvent(event)
        self._fit()

    def _fit(self) -> None:
        self.setText(
            self.fontMetrics().elidedText(
                self.full_text, Qt.TextElideMode.ElideRight, max(self.width(), 1)
            )
        )


class PicturePanel(QWidget):
    """A row of settings, a picture and a note line; the work on a thread."""

    settings_changed = pyqtSignal()  # the main window redraws the panel if it is in front
    background, title_colour = "k", palette.ON_DARK

    def __init__(self, x_label: str, y_label: str, zoomable: bool) -> None:
        super().__init__()
        self.plot_widget = pg.PlotWidget()
        style_plot(self.plot_widget, x_label, y_label, zoomable=zoomable)
        self.plot_widget.setBackground(self.background)
        # A plot widget asks for ~480 px of height, which squeezed the side view away (#288).
        self.plot_widget.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Ignored)
        self.notes = NoteLine()
        self.job = PhantomJob(self)
        self.job.finished.connect(self._on_finished)
        self.controls = QWidget()
        self.heading_controls = self.controls
        self.title = ""

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(2)
        layout.addWidget(self.controls)
        layout.addWidget(self.plot_widget, stretch=1)
        layout.addWidget(self.notes)

    @property
    def plots(self) -> tuple[pg.PlotWidget, ...]:
        """The widgets the main window fades while a drag leaves them out of date."""
        return (self.plot_widget,)

    def set_title(self, text: str) -> None:
        self.title = text
        self.plot_widget.getPlotItem().setTitle(text, size="10pt", color=self.title_colour)

    def request(self, state: OpticalState, work, *settings) -> None:
        """Start working out the picture of the design (a copy of it) unless it is shown."""
        if self.job.request(design_key(state, *settings), run_on_copy(state, work)):
            self.say_computing()

    def say_computing(self) -> None:
        """Add to the title that what is shown is out of date and its successor on the way."""
        self.set_title(self.title.split(COMPUTING_SUFFIX)[0] + COMPUTING_SUFFIX)

    def _on_finished(self, result: object) -> None:
        if isinstance(result, Exception):
            self.plot_widget.getPlotItem().clear()
            self.set_title("Failed (hover for why)")
            self.plot_widget.setToolTip(str(result))
            return
        self.plot_widget.setToolTip("")
        self.show_result(result)

    def show_result(self, result) -> None:
        raise NotImplementedError


class StarFieldPanel(PicturePanel):
    """The "Stars" tab: a field of stars on the image plane, each star traced (geometric),
    their images drawn enlarged about their centres. Zoom with the wheel; drag to pan."""

    def __init__(self) -> None:
        super().__init__("x (mm)", "y (mm)", zoomable=True)
        self.plot_widget.getPlotItem().setAspectLocked(True)
        SquareView(self.plot_widget)
        label_axes_inside(self.plot_widget, "x (mm)", "y (mm)", palette.ON_DARK, fill=None)
        self.image = pg.ImageItem(axisOrder="row-major")
        self.width_box = number_box(78, (AUTOMATIC, 60.0), 3, "°")
        self.width_box.setSpecialValueText("auto")
        self.width_box.setValue(AUTOMATIC)
        self.width_box.setToolTip("Width of the patch of sky")
        self.width_box.editingFinished.connect(self.settings_changed.emit)
        self.magnification_box = drop_down(64)
        self.magnification_box.addItem("auto", AUTOMATIC)
        for factor in MAGNIFICATIONS:
            self.magnification_box.addItem(f"×{factor}", float(factor))
        self.magnification_box.setToolTip("How much each star's image is enlarged")
        self.magnification_box.activated.connect(lambda _index: self.settings_changed.emit())
        row = page_row(self.controls)
        row.addWidget(group("width =", self.width_box))
        row.addWidget(group("stars drawn", self.magnification_box))
        row.addStretch()
        self.result: StarFieldResult | None = None

    def settings(self) -> tuple[float | None, float | None]:
        """The width (degrees) and the magnification asked for; None where automatic."""
        width = self.width_box.value()
        magnification = self.magnification_box.currentData()
        return (
            None if width == AUTOMATIC else width,
            None if not magnification else float(magnification),
        )

    def refresh(self, model: OpticalModel) -> None:
        """Work out the design's star field on a thread; it is drawn when it comes."""
        width, magnification = self.settings()
        self.request(
            model.state,
            lambda state: compute_star_field(state, width, magnification),
            "star_field",
            width,
            magnification,
        )

    def show_result(self, result: StarFieldResult) -> None:
        """Draw the stars; with none, the title says why."""
        self.result = result
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        if result.unavailable_reason:
            self.set_title("No star field (hover for why)")
            self.plot_widget.setToolTip(result.unavailable_reason)
            self.notes.show_notes([])
            return
        self.set_title(star_field_title(result))
        self.image.setImage(np.ascontiguousarray(result.shown[::-1]), levels=(0.0, 1.0))
        half = result.half_width_mm
        self.image.setRect(QRectF(-half, -half, 2.0 * half, 2.0 * half))
        plot.addItem(self.image)
        plot.setRange(xRange=(-half, half), yRange=(-half, half), padding=0)
        self.notes.show_notes([result.evaluation_plane, *result.notes, result.image_orientation])


class StarTestPanel(PicturePanel):
    """The "Star test" tab: a row of frames for the star on the axis (and one for the selected
    field if it is off the axis), from inside focus to outside it, each titled with its
    defocus and its width under it."""

    def __init__(self) -> None:
        super().__init__("", "", zoomable=False)
        plot = self.plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.showGrid(x=False, y=False)
        self.defocus_box = number_box(92, DEFOCUS_RANGE_WAVES, 1, " waves")
        self.defocus_box.setValue(DEFAULT_LARGEST_DEFOCUS_WAVES)
        self.defocus_box.setToolTip("Largest defocus from the best focus")
        self.defocus_box.editingFinished.connect(self.settings_changed.emit)
        row = page_row(self.controls)
        row.addWidget(group("largest defocus =", self.defocus_box))
        row.addStretch()
        self.result: StarTestResult | None = None
        self.images: list[pg.ImageItem] = []

    def refresh(self, model: OpticalModel) -> None:
        """Work out the design's star test on a thread; it is drawn when it comes."""
        largest = self.defocus_box.value()
        self.request(
            model.state, lambda state: compute_star_test(state, largest), "star_test", largest
        )

    def show_result(self, result: StarTestResult) -> None:
        """Draw the frames side by side, a row for each star; with none, the title says why."""
        self.result = result
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        self.images = []
        if result.unavailable_reason:
            self.set_title("No star test (hover for why)")
            self.plot_widget.setToolTip(result.unavailable_reason)
            self.notes.show_notes([])
            return
        self.set_title(
            f"Star test, {result.wavelength_nm:g} nm, about the best focus"
            f" ({result.best_focus_mm:+.3f} mm)"
        )
        step_down = 1.0 + 2.0 * LABEL_ROOM
        for row_number, row in enumerate(result.rows):
            top = -row_number * step_down
            for column, frame in enumerate(row):
                left = column * (1.0 + FRAME_GAP)
                image = pg.ImageItem(axisOrder="row-major")
                image.setImage(frame.shown, levels=(0.0, 1.0))
                image.setRect(QRectF(left, top - 1.0, 1.0, 1.0))
                plot.addItem(image)
                self.images.append(image)
                for text, anchor, height in (
                    (frame_title(frame), (0.5, 1.0), top + 0.02),
                    (frame_width_text(frame), (0.5, 0.0), top - 1.02),
                ):
                    label = pg.TextItem(text, color=palette.ON_DARK, anchor=anchor)
                    label.setPos(left + 0.5, height)
                    plot.addItem(label)
        columns = max(len(row) for row in result.rows)
        plot.setRange(
            xRange=(-FRAME_GAP, columns * (1.0 + FRAME_GAP)),
            yRange=(-len(result.rows) * step_down + LABEL_ROOM, LABEL_ROOM),
            padding=0.02,
        )
        star_names = [] if len(result.rows) < 2 else ["rows: on the axis, then the selected field"]
        self.notes.show_notes(
            [result.evaluation_plane, *star_names, *result.notes, result.image_orientation],
        )
