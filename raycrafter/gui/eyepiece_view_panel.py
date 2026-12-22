"""The "Eyepiece" tab (#417): a double star through the telescope's eyepiece, with seeing.

The picture is ``core.eyepiece_sky.compute_eyepiece_view``: the eyepiece's round field, north
up and east left, with the true field, apparent field and magnification in its top left corner.
Above it, the target, the seeing (the Pickering scale) and the zoom. It is worked out on a
thread (``PicturePanel``, as the star pictures), only while its tab is in front and once
changes have settled; the design's pupil and the seeing are kept between pictures
(``EyepieceViewCache``), so a new target or zoom comes in a fraction of a second.

Jupiter is shown as it is now: the time is in the corner, and the view is worked out again
each minute (``clock_timer``) while it is shown. When it is first shown, where its Great Red
Spot is now is fetched on a thread (``raycrafter.red_spot_fetch``); until it comes, or with no
network, the stored track is used.

**Animate** runs the seeing in real time: every ``FRAME_INTERVAL_MS`` the frame of the time now
(each frame the eye's ``EYE_INTEGRATION_S`` of seeing) is worked out on the thread, from the copy
of the design made at the last refresh, so a frame never copies the design. A tick is skipped
while the tab is hidden, while something is being dragged (``is_paused``, the main window's
``is_dragging``) or while the last frame is still being worked out, so a slow machine shows
fewer frames, never a queue of old ones, and the seeing still changes at its real speed.
"""

from __future__ import annotations

import copy
import threading
import time
from collections.abc import Callable
from datetime import UTC, datetime

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QRectF, QTimer, pyqtSignal
from PyQt6.QtWidgets import QToolButton

from raycrafter import palette
from raycrafter.core.eyepiece_sky import (
    AUTOMATIC,
    JUPITER,
    PICKERING_NAMES,
    ZOOMS,
    EyepieceViewCache,
    EyepieceViewResult,
    compute_eyepiece_view,
    target_names,
)
from raycrafter.core.jupiter import RedSpotTrack, red_spot_track, use_red_spot_track
from raycrafter.core.model import OpticalModel
from raycrafter.core.seeing import DEFAULT_PICKERING, EYE_INTEGRATION_S
from raycrafter.core.state import OpticalState
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, page_row
from raycrafter.gui.phantom_density import design_key
from raycrafter.gui.star_panels import COMPUTING_SUFFIX, PicturePanel
from raycrafter.red_spot_fetch import fetch_red_spot_track

NO_SEEING = 0  # the seeing drop-down's data for none
AUTOMATIC_ZOOM = 0.0  # the zoom drop-down's data for automatic
ASPECT_RANGE = (0.5, 3.0)  # of the picture, which takes the pane's shape
ASPECT_STEP = 0.1  # the picture's shape is rounded to this, so a small resize keeps it
FRAME_INTERVAL_MS = round(1000 * EYE_INTEGRATION_S)  # the animation runs in real time
CLOCK_INTERVAL_MS = 20_000  # how often a planet's view checks whether its minute has changed


class EyepieceViewPanel(PicturePanel):
    """The "Eyepiece" tab: the target in the eyepiece's field, as the eye sees it."""

    red_spot_fetched = pyqtSignal(object)  # from the fetching thread: a RedSpotTrack

    def __init__(self) -> None:
        super().__init__("", "", zoomable=False)
        # Where the Red Spot is now is fetched once, when Jupiter is first shown.
        self.fetch_red_spot = fetch_red_spot_track
        self._red_spot_asked = False
        self.red_spot_fetched.connect(self._use_red_spot)
        plot = self.plot_widget.getPlotItem()
        plot.setAspectLocked(True)
        plot.hideAxis("left")
        plot.hideAxis("bottom")
        plot.showGrid(x=False, y=False)
        plot.layout.setContentsMargins(0, 0, 0, 0)  # the picture fills the pane under its title
        self.image = pg.ImageItem(axisOrder="row-major")
        self.cache = EyepieceViewCache()
        self.result: EyepieceViewResult | None = None
        self.is_paused: Callable[[], bool] = lambda: False  # the main window's is_dragging
        self.frame = 0  # of the seeing: while animating, the time since it started, in frames
        self._animation_started_s = 0.0  # time.monotonic() when it started
        # The design and settings of the last refresh, which the animation's frames use, and
        # their design_key.
        self._latest: tuple[OpticalState, tuple, str] | None = None
        self.frame_timer = QTimer(self)
        self.frame_timer.setInterval(FRAME_INTERVAL_MS)
        self.frame_timer.timeout.connect(self._next_frame)
        # A planet is shown as it is now: its view is worked out again each minute.
        self.clock_timer = QTimer(self)
        self.clock_timer.setInterval(CLOCK_INTERVAL_MS)
        self.clock_timer.timeout.connect(self._clock_tick)
        self.clock_timer.start()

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
        self.animate_button = QToolButton()
        self.animate_button.setText("Animate")
        self.animate_button.setToolTip("Animate the seeing")
        self.animate_button.setFixedHeight(BOX_HEIGHT_PX)
        self.animate_button.setCheckable(True)
        self.animate_button.toggled.connect(self._set_animating)
        self.seeing_box.currentIndexChanged.connect(self._enable_animate)
        row = page_row(self.controls)
        row.addWidget(group(self.target_box))
        row.addWidget(group("seeing", self.seeing_box, self.animate_button))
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
        if self.target_box.currentData() == JUPITER and not self._red_spot_asked:
            self._red_spot_asked = True
            threading.Thread(target=self._fetch_red_spot, daemon=True).start()
        settings = (*self.settings(), self.aspect(), self._minute())
        key = design_key(model.state, *settings)
        if self._latest is None or key != self._latest[2]:
            self._latest = (copy.deepcopy(model.state), settings, key)
        if self._request_frame(self._latest):
            self.set_title(self.title.split(COMPUTING_SUFFIX)[0] + COMPUTING_SUFFIX)

    def _request_frame(self, latest: tuple[OpticalState, tuple, str]) -> bool:
        """Ask for the current frame of the last refresh's design; True if it will be worked
        out (it is not already shown or under way)."""
        state, (target, grade, zoom, aspect, _minute), key = latest
        frame = self.frame if grade is not None else 0  # without seeing every frame is alike

        def work() -> tuple[EyepieceViewResult, np.ndarray | None]:
            result = compute_eyepiece_view(
                state, target, grade, zoom, aspect=aspect, frame=frame, cache=self.cache
            )
            return result, screen_image(result)

        return self.job.request(f"{key} frame {frame}", work)

    @property
    def animating(self) -> bool:
        """True while the seeing is being animated."""
        return self.animate_button.isChecked() and self.animate_button.isEnabled()

    def _set_animating(self, on: bool) -> None:
        if on:
            # Go on from the frame shown, in real time (``_next_frame``).
            self._animation_started_s = time.monotonic() - self.frame * EYE_INTEGRATION_S
            self.frame_timer.start()
        else:
            self.frame_timer.stop()

    def _enable_animate(self) -> None:
        """No seeing, nothing to animate: the button is greyed (and stays pressed)."""
        self.animate_button.setEnabled(self.seeing_box.currentData() != NO_SEEING)

    def _minute(self) -> str:
        """The minute shown, for a planet, and the Red Spot's track (its view depends on both)."""
        if self.target_box.currentData() != JUPITER:
            return ""
        return f"{datetime.now(UTC):%Y-%m-%d %H:%M} {red_spot_track().source}"

    def _fetch_red_spot(self) -> None:
        """On a thread: fetch the Red Spot's track; hand it to the window's thread if it came."""
        track = self.fetch_red_spot()
        if track is not None:
            try:
                self.red_spot_fetched.emit(track)
            except RuntimeError:  # the panel was deleted meanwhile (its window closed)
                pass

    def _use_red_spot(self, track: RedSpotTrack) -> None:
        use_red_spot_track(track)
        self.settings_changed.emit()  # drawn again where it is now, if Jupiter is shown

    def _clock_tick(self) -> None:
        """Ask for the view again if a planet is shown and its minute has passed."""
        if self._latest is None or not self.isVisible() or self.is_paused():
            return
        if self._latest[1][-1] not in ("", self._minute()):
            self.settings_changed.emit()

    def _next_frame(self) -> None:
        """The timer's tick: the next frame, unless now is no time for one (module docstring)."""
        if (
            not self.animating
            or self._latest is None
            or self.job.busy
            or not self.isVisible()
            or self.is_paused()
        ):
            return
        # The frame of the time now: the seeing runs at its real speed however many frames
        # the machine manages to show.
        frame = int((time.monotonic() - self._animation_started_s) / EYE_INTEGRATION_S)
        if frame == self.frame:
            return
        self.frame = frame
        self._request_frame(self._latest)

    def show_result(self, drawn: tuple[EyepieceViewResult, np.ndarray | None]) -> None:
        """Draw the view (the result and its ``screen_image``); with none, the title says why."""
        result, image = drawn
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
        self.image.setImage(image, autoLevels=False, levels=(0, 255))
        self.image.setRect(QRectF(-half_width, -half_height, 2.0 * half_width, 2.0 * half_height))
        plot.addItem(self.image)
        plot.setRange(
            xRange=(-half_width, half_width), yRange=(-half_height, half_height), padding=0
        )
        self.corner.setText("\n".join(result.corner_lines()))
        self.corner.setPos(-half_width, half_height)
        plot.addItem(self.corner)
        self.notes.show_notes([result.designation, *result.notes])


def screen_image(result: EyepieceViewResult) -> np.ndarray | None:
    """The picture as the plot draws it, made on the thread so that drawing a frame is quick:
    8-bit sRGB, its rows from the bottom up (row 0 of the picture is north; the plot's y goes
    up)."""
    if result.picture is None:
        return None
    return np.ascontiguousarray(result.picture.screen_bytes()[::-1])
