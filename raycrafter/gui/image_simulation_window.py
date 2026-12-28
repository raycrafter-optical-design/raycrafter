"""The "Image simulation" window (View menu): a picture beside the design's image of it (#125).

Nothing is computed until **Render** is pressed, never while something is dragged. The rays
are traced first, in the window's own thread (a fraction of a second); the light is then
added up in a second thread (``raycrafter.core.image_simulation.render_image``, arrays only),
so the rest of RayCrafter stays usable, with a bar to show how far it is; the Render button
reads **Stop** meanwhile. A picture shown stays until the next rendering, with a note once the design has
changed.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, Qt, QThread, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QApplication,
    QDialog,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core import image_simulation as simulation
from raycrafter.core.model import OpticalModel
from raycrafter.core.state import state_to_dict
from raycrafter.gui.app import resize_within_screen
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import style_plot

WINDOW_SIZE_PX = (1000, 620)
WIDTH_BOX_MIN_WIDTH_PX = 106  # "150.000 deg", with room for Linux's wider serif
CHESSBOARD_ENTRY = ""  # the picture box's data for the built-in chessboard
PIXEL_CHOICES = (200, 400, 800)
LIGHT_CHOICES = {  # the light box's data and entries
    "automatic": "Automatic",
    "white": "White light (656, 588, 486 nm)",
    "design": "The design's wavelengths",
    "selected": "The selected field's wavelength",
}
PICTURE_FILES = "Pictures (*.png *.jpg *.jpeg *.tif *.tiff *.bmp);;All files (*)"
STALE_TEXT = "The design has changed since this was rendered: press Render"
SMALL_SPOTS_TEXT = (
    "The spots are smaller than a pixel here, so this blur comes from the pixels, not the lens. "
    "Reduce Width or choose more pixels to see the lens's own blur."
)
HINT_TEXT = (
    "Geometric only (no diffraction). White is as bright as a white picture next to the axis. "
    "Scroll to zoom, drag to move."
)


class _Renderer(QThread):
    """Adds up the light of one prepared simulation beside the window's own work."""

    progressed = pyqtSignal(int)  # percent done

    def __init__(self, plan: simulation.ImagePlan, parent: QWidget) -> None:
        super().__init__(parent)
        self.plan = plan
        self.result: simulation.ImageSimulationResult | None = None  # None if stopped
        self.error: Exception | None = None

    def run(self) -> None:
        """Render, reporting progress until asked to stop (``requestInterruption``)."""
        try:
            self.result = simulation.render_image(self.plan, self._report)
        except Exception as error:  # noqa: BLE001 - shown to the user by the window
            self.error = error

    def _report(self, share: float) -> bool:
        self.progressed.emit(round(100 * share))
        return not self.isInterruptionRequested()


class ImageSimulationWindow(QDialog):
    """A source picture and its image, with the settings and a Render button above them.

    Parameters
    ----------
    model : OpticalModel
        The window's model: what is rendered is its design when Render is pressed.
    parent : QWidget, optional
        The main window.
    """

    def __init__(self, model: OpticalModel, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.model = model
        self.setWindowTitle("Image simulation")
        resize_within_screen(self, *WINDOW_SIZE_PX)
        self.result: simulation.ImageSimulationResult | None = None  # the one shown
        self._renderer: _Renderer | None = None
        self._rendered_design: dict | None = None
        self._pending_design: dict | None = None  # of what is shown or being rendered
        self._finite = model.state.has_finite_object  # what the width box's unit suits
        self._build_widgets()
        self._show_width_unit()

    # ------------------------------------------------------------------ setup

    def _build_widgets(self) -> None:
        self.picture_box = CurrentFirstComboBox()
        self.picture_box.addItem("Chessboard", CHESSBOARD_ENTRY)
        for name in simulation.BUILT_IN_PICTURES:
            self.picture_box.addItem(name, name)  # load_picture takes a built-in's name
        self.load_button = QPushButton("Load picture...")
        self.load_button.clicked.connect(self.choose_picture)

        self.width_box = QDoubleSpinBox()
        self.width_box.setDecimals(3)
        self.width_box.setSpecialValueText("Automatic")  # shown at the minimum, 0
        self.width_box.setMinimumWidth(WIDTH_BOX_MIN_WIDTH_PX)
        self.width_box.setToolTip(
            "The picture's width. Automatic puts its corners at the design's farthest field"
        )

        self.light_box = CurrentFirstComboBox()
        for data, label in LIGHT_CHOICES.items():
            self.light_box.addItem(label, data)
        self.light_box.setToolTip(
            "Automatic is white light if all the design's wavelengths are visible, else the "
            "design's own"
        )

        self.pixels_box = CurrentFirstComboBox()
        for pixels in PIXEL_CHOICES:
            self.pixels_box.addItem(f"{pixels} pixels", pixels)
        self.pixels_box.setCurrentIndex(self.pixels_box.findData(simulation.DEFAULT_PIXELS))

        # One button: "Render", and "Stop" while a rendering is under way.
        self.render_button = QPushButton("Render")
        self.render_button.setDefault(True)
        self.render_button.clicked.connect(self._render_or_stop)
        self.stop_delay = QTimer(self)  # before "Stop" works (see _show_running)
        self.stop_delay.setSingleShot(True)
        self.stop_delay.timeout.connect(lambda: self.render_button.setEnabled(True))
        self.progress_bar = QProgressBar()
        self.progress_bar.setRange(0, 100)
        self.render_button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        settings = QHBoxLayout()
        for label, widget in (
            ("Picture", self.picture_box),
            ("", self.load_button),
            ("Width", self.width_box),
            ("Light", self.light_box),
            ("Image", self.pixels_box),
        ):
            if label:
                settings.addWidget(QLabel(label))
            settings.addWidget(widget)
        settings.addStretch()
        run = QHBoxLayout()
        run.addWidget(self.render_button)
        run.addWidget(self.progress_bar, stretch=100)
        run.addStretch(1)  # keeps the buttons to the left while the bar is hidden

        self.source_plot, self.source_item = _picture_plot()
        self.image_plot, self.image_item = _picture_plot()
        for plot in (self.source_plot, self.image_plot):  # no axes: the titles give the sizes
            for axis_name in ("bottom", "left"):
                plot.getPlotItem().hideAxis(axis_name)
        plots = QHBoxLayout()
        plots.addWidget(self.source_plot)
        plots.addWidget(self.image_plot)

        # Under the image. Its room is kept while it is hidden, so nothing moves.
        self.small_spots_label = QLabel(SMALL_SPOTS_TEXT)
        self.small_spots_label.setWordWrap(True)
        policy = self.small_spots_label.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.small_spots_label.setSizePolicy(policy)
        self.small_spots_label.hide()
        under_plots = QHBoxLayout()
        under_plots.addStretch(1)
        under_plots.addWidget(self.small_spots_label, stretch=1)

        self.stale_label = QLabel(STALE_TEXT)
        self.stale_label.hide()
        self.notes_label = QLabel(HINT_TEXT)
        self.notes_label.setWordWrap(True)

        layout = QVBoxLayout(self)
        layout.addLayout(settings)
        layout.addLayout(run)
        layout.addLayout(plots, stretch=1)
        layout.addLayout(under_plots)
        layout.addWidget(self.stale_label)
        layout.addWidget(self.notes_label)
        self._show_running(False)

    # ------------------------------------------------------------------ settings

    def choose_picture(self) -> None:
        """Ask for an image file and make it the picture."""
        path, _filter = QFileDialog.getOpenFileName(self, "Load a picture", "", PICTURE_FILES)
        if path:
            self.add_picture(path)

    def add_picture(self, path: str) -> None:
        """Choose this image file as the picture."""
        if self.picture_box.findData(path) < 0:
            self.picture_box.addItem(Path(path).name, path)
        self.picture_box.setCurrentIndex(self.picture_box.findData(path))

    def wavelengths_nm(self) -> tuple[float, ...] | None:
        """The wavelengths of the chosen light (None for the automatic choice)."""
        choice = self.light_box.currentData()
        if choice == "white":
            return simulation.WHITE_WAVELENGTHS_NM
        if choice == "design":
            return simulation.design_wavelengths_nm(self.model.state)
        if choice == "selected":
            return (self.model.state.selected_field.wavelength_nm,)
        return None

    def _show_width_unit(self) -> None:
        self._finite = self.model.state.has_finite_object
        self.width_box.setValue(0.0)  # a width in degrees means nothing in mm
        self.width_box.setSuffix(" mm" if self._finite else " deg")
        self.width_box.setRange(0.0, 10_000.0 if self._finite else simulation.MAX_BEAM_WIDTH_DEG)

    def design_changed(self) -> None:
        """Called by the main window once changes have settled."""
        if self.model.state.has_finite_object != self._finite:
            self._show_width_unit()
        stale = self._rendered_design not in (None, state_to_dict(self.model.state))
        self.stale_label.setVisible(stale)

    # ------------------------------------------------------------------ rendering

    @property
    def is_rendering(self) -> bool:
        """True while the light is being added up."""
        return self._renderer is not None

    def render_image(self) -> None:
        """Trace the design as it is now and start rendering its image."""
        if self.is_rendering:
            return
        path = self.picture_box.currentData()
        width = self.width_box.value() or None
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            picture = None if path == CHESSBOARD_ENTRY else simulation.load_picture(path)
            plan = simulation.prepare_image_simulation(
                self.model.state,
                picture,
                width,
                self.wavelengths_nm(),
                self.pixels_box.currentData(),
            )
        except ValueError as error:
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Image simulation", str(error))
            return
        QApplication.restoreOverrideCursor()
        # Taken as the design shown only once its image is.
        self._pending_design = state_to_dict(self.model.state)
        self.stale_label.hide()
        renderer = _Renderer(plan, self)
        renderer.progressed.connect(self.progress_bar.setValue)
        renderer.finished.connect(lambda: self._on_finished(renderer))
        self._renderer = renderer
        self.progress_bar.setValue(0)
        self._show_running(True)
        renderer.start()

    def _render_or_stop(self) -> None:
        if self.is_rendering:
            self.stop()
        else:
            self.render_image()

    def stop(self) -> None:
        """Stop a rendering under way, keeping what is shown (one just finished is shown)."""
        if self._renderer is not None:
            self._renderer.requestInterruption()
            self.wait_until_rendered()

    def wait_until_rendered(self) -> None:
        """Block until a rendering under way is done and shown (for tests and scripts)."""
        if self._renderer is not None:
            self._renderer.wait()
            self._on_finished(self._renderer)

    def _on_finished(self, renderer: _Renderer) -> None:
        # Its "finished" signal can arrive after it has been dealt with, even once another
        # rendering is under way.
        if renderer is not self._renderer:
            return
        self._renderer = None
        self._show_running(False)
        renderer.deleteLater()
        if renderer.error is not None:
            QMessageBox.warning(self, "Image simulation", f"Rendering failed: {renderer.error}")
        elif renderer.result is not None:
            self._rendered_design = self._pending_design
            self.show_result(renderer.result)
        self.design_changed()  # what is shown may not be the design as it is now

    def show_result(self, result: simulation.ImageSimulationResult) -> None:
        """Draw the picture and its image, or say why there is none."""
        self.result = result
        notes = [result.unavailable_reason] if result.unavailable_reason else list(result.notes)
        if result.image_orientation:
            notes.append(result.image_orientation)
        if result.evaluation_plane:
            notes.append(f"Imaged {result.evaluation_plane}")
        self.notes_label.setText("\n".join([*notes, HINT_TEXT]))
        source_title = ""
        if not np.isnan(result.height):
            source_title = f"Picture: {result.width:.3g} x {result.height:.3g} {result.width_unit}"
        source = result.shown_source
        rows, columns, _channels = source.shape
        _show_picture(self.source_plot, self.source_item, source, 0.5 * columns, 0.5 * rows)
        self.source_plot.getPlotItem().setTitle(source_title, size="10pt")
        self.small_spots_label.setVisible(result.spots_smaller_than_pixel is True)
        if result.unavailable_reason:
            self.image_item.clear()
            self.image_plot.getPlotItem().setTitle("No image", size="10pt")
            return
        _show_picture(
            self.image_plot,
            self.image_item,
            result.shown,
            result.half_width_mm,
            result.half_height_mm,
        )
        self.image_plot.getPlotItem().setTitle(result.image_title(), size="10pt")

    def _show_running(self, running: bool) -> None:
        self.render_button.setText("Stop" if running else "Render")
        # The trace before a rendering blocks the window: a second click made meanwhile must
        # not arrive as "Stop", so the button waits a double click's time before it works.
        self.render_button.setEnabled(not running)
        if running:
            self.stop_delay.start(QApplication.doubleClickInterval())
        else:
            self.stop_delay.stop()
        self.progress_bar.setVisible(running)

    def done(self, result: int) -> None:
        """Closing the window stops a rendering under way."""
        self.stop()
        super().done(result)


def _picture_plot() -> tuple[pg.PlotWidget, pg.ImageItem]:
    """A plot that shows a picture with square pixels, and can be zoomed."""
    widget = pg.PlotWidget()
    style_plot(widget, zoomable=True)
    plot = widget.getPlotItem()
    plot.showGrid(x=False, y=False)
    plot.setAspectLocked(True)
    item = pg.ImageItem(axisOrder="row-major")
    plot.addItem(item)
    return widget, item


def _show_picture(
    widget: pg.PlotWidget,
    item: pg.ImageItem,
    picture: np.ndarray,
    half_width: float,
    half_height: float,
) -> None:
    """Put a picture (rows x columns x colour, 0 to 1, first row at the top) about the
    origin of a plot, and show all of it."""
    # The plot's y goes up, so the first row given is the bottom one.
    item.setImage(np.round(255 * picture[::-1]).astype(np.uint8), levels=(0, 255))
    item.setRect(QRectF(-half_width, -half_height, 2 * half_width, 2 * half_height))
    widget.getPlotItem().autoRange(padding=0.01)
