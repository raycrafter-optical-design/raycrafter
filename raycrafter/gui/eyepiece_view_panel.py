"""The "Eyepiece" tab (#417): a double star through the telescope's eyepiece, with seeing.

The picture is ``core.eyepiece_sky.compute_eyepiece_view``: the eyepiece's round field, north
up and east left, with the true field, apparent field and magnification in its top left corner.
Above it, the target, the seeing (the Pickering scale) and the zoom. It is worked out on a
thread (``PicturePanel``, as the star pictures), only while its tab is in front and once
changes have settled; the design's pupil and the seeing are kept between pictures
(``EyepieceViewCache``), so a new target or zoom comes in a fraction of a second.
"""

from __future__ import annotations

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF

from raycrafter import palette
from raycrafter.core.eyepiece_sky import (
    AUTOMATIC,
    PICKERING_NAMES,
    ZOOMS,
    EyepieceViewCache,
    EyepieceViewResult,
    compute_eyepiece_view,
    target_names,
)
from raycrafter.core.model import OpticalModel
from raycrafter.core.seeing import DEFAULT_PICKERING
from raycrafter.gui.bar_controls import drop_down, group, page_row
from raycrafter.gui.star_panels import PicturePanel

NO_SEEING = 0  # the seeing drop-down's data for none
AUTOMATIC_ZOOM = 0.0  # the zoom drop-down's data for automatic
ASPECT_RANGE = (0.5, 3.0)  # of the picture, which takes the pane's shape
ASPECT_STEP = 0.1  # the picture's shape is rounded to this, so a small resize keeps it


class EyepieceViewPanel(PicturePanel):
    """The "Eyepiece" tab: the target in the eyepiece's field, as the eye sees it."""

    def __init__(self) -> None:
        super().__init__("", "", zoomable=False)
        plot = self.plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.showGrid(x=False, y=False)
        plot.layout.setContentsMargins(0, 0, 0, 0)  # the picture fills the pane under its title
        self.image = pg.ImageItem(axisOrder="row-major")
        self.cache = EyepieceViewCache()
        self.result: EyepieceViewResult | None = None

        # What the eyepiece shows, in the picture's top left corner.
        self.corner = pg.TextItem("", color=palette.ON_DARK, anchor=(0.0, 0.0))

        self.target_box = drop_down(196)
        for key, name in target_names():
            self.target_box.addItem(name, key)
        self.target_box.setToolTip("Target")
        self.seeing_box = drop_down(124)
        self.seeing_box.addItem("none", NO_SEEING)
        for grade, words in PICKERING_NAMES.items():
            self.seeing_box.addItem(f"{grade} {words}", grade)
        self.seeing_box.setCurrentIndex(self.seeing_box.findData(DEFAULT_PICKERING))
        self.seeing_box.setToolTip("Seeing on the Pickering scale")
        self.zoom_box = drop_down(72)
        self.zoom_box.addItem("auto", AUTOMATIC_ZOOM)
        for factor in ZOOMS:
            self.zoom_box.addItem("whole" if factor == 1 else f"×{factor}", float(factor))
        self.zoom_box.setToolTip("Enlargement of the field")
        for box in (self.target_box, self.seeing_box, self.zoom_box):
            box.activated.connect(lambda _index: self.settings_changed.emit())
        row = page_row(self.controls)
        row.addWidget(group(self.target_box))
        row.addWidget(group("seeing", self.seeing_box))
        row.addWidget(group("zoom", self.zoom_box))
        row.addStretch()

    def settings(self) -> tuple[str, int | None, float | None]:
        """The target's key, the Pickering grade (None: no seeing) and the zoom (None:
        automatic)."""
        grade = self.seeing_box.currentData()
        zoom = self.zoom_box.currentData()
        return (
            str(self.target_box.currentData()),
            None if grade == NO_SEEING else int(grade),
            AUTOMATIC if zoom == AUTOMATIC_ZOOM else float(zoom),
        )

    def aspect(self) -> float:
        """The width over the height of the picture's room, rounded (``ASPECT_STEP``)."""
        view = self.plot_widget.getPlotItem().getViewBox()
        width, height = view.width(), view.height()
        if width <= 0.0 or height <= 0.0:
            return 1.0
        low, high = ASPECT_RANGE
        return round(min(high, max(low, width / height)) / ASPECT_STEP) * ASPECT_STEP

    def resizeEvent(self, event) -> None:  # noqa: N802 (Qt's name)
        """Ask for the view again if the pane's shape, rounded, is no longer the picture's
        (the main window works it out only while the tab is in front)."""
        super().resizeEvent(event)
        picture = None if self.result is None else self.result.picture
        if picture is not None:
            shown_aspect = picture.width_arcsec / picture.height_arcsec
            if abs(self.aspect() - shown_aspect) > 0.5 * ASPECT_STEP:
                self.settings_changed.emit()

    def refresh(self, model: OpticalModel) -> None:
        """Work out the view on a thread; it is drawn when it comes."""
        target, grade, zoom = self.settings()
        aspect = self.aspect()
        self.request(
            model,
            lambda state: compute_eyepiece_view(
                state, target, grade, zoom, aspect=aspect, cache=self.cache
            ),
            "eyepiece_view",
            target,
            grade,
            zoom,
            aspect,
        )

    def show_result(self, result: EyepieceViewResult) -> None:
        """Draw the view; with none, the title says why."""
        self.result = result
        plot = self.plot_widget.getPlotItem()
        plot.clear()
        if result.unavailable_reason or result.picture is None:
            self.set_title("No eyepiece view (hover for why)")
            self.plot_widget.setToolTip(result.unavailable_reason)
            self.notes.show_notes([])
            return
        self.set_title(f"{result.target}, {result.seeing}")
        picture = result.picture
        half_width = 0.5 * picture.width_arcsec
        half_height = 0.5 * picture.height_arcsec
        # Row 0 of the picture is its top (north); the plot's y goes up.
        self.image.setImage(np.ascontiguousarray(picture.shown[::-1]), levels=(0.0, 1.0))
        self.image.setRect(QRectF(-half_width, -half_height, 2.0 * half_width, 2.0 * half_height))
        plot.addItem(self.image)
        plot.setRange(
            xRange=(-half_width, half_width), yRange=(-half_height, half_height), padding=0
        )
        self.corner.setText("\n".join(result.corner_lines()))
        self.corner.setPos(-half_width, half_height)
        plot.addItem(self.corner)
        self.notes.show_notes([result.designation, *result.notes])
