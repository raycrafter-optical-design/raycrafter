"""Zooming into the side view, and panning while zoomed (#303).

A pinch, or Cmd (Ctrl on Windows and Linux) with scrolling, zooms about the pointer, by the same
factor along z and y, so that lens shapes and ray angles look as they do in the whole view.
While zoomed in, plain scrolling pans, as does dragging empty space with the left button, or
anything with the middle one. The view of the whole design (``SideView.fitted_z_range`` and
``fitted_y_range``) is the furthest out; there, scrolling does nothing, so a stray swipe cannot
move the bench. "Fit" (``gui.view_buttons``, and View > Zoom to fit) goes back to it.

"1:1" (the same pill, and View > True scale) draws z and y at the same scale, so that a lens on a
long bench is not squeezed: the whole height is shown, and as much of the axis as then fits. It is a
kind of zoom too: scrolling moves along the bench, zooming in keeps it, and "Fit" leaves it.

``BenchZoom`` holds what is on screen while zoomed in; an edit of the design leaves that alone.
Zooming and panning only redraw: nothing optical is worked out.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QEvent, QObject, QPointF, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCursor

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

AxisRange = tuple[float, float]  # the (min, max) of an axis, in mm

LEAST_SHOWN_Z_MM = 0.5  # the most zoomed in: this length of the axis across the view
WHEEL_NOTCH = 120  # the ``angleDelta`` of one notch of a mouse wheel
ZOOM_PER_NOTCH = 1.25
PAN_PER_NOTCH_PX = 60.0
SETTLE_MS = 150  # a gesture is over once nothing has moved for this long
# While zoomed in, the view can go this fraction of its length beyond the whole view's edges, so
# that a plane at z = 0 and its labels are not stuck against the border. Less when only slightly
# zoomed in, so that zooming out ends exactly on the whole view.
EDGE_ROOM_FRACTION = 0.1
REVEAL_MARGIN_FRACTION = 0.1  # of the view, beside a gap that ``reveal`` brings into it


def limited_shift(shown: AxisRange, fitted: AxisRange, shift: float) -> AxisRange:
    """``shown`` moved by ``shift`` (mm), no further beyond ``fitted`` than the room at its
    edges. A range that is further out already (an edit made the design shorter) may stay."""
    low, high = shown
    length, fitted_length = high - low, fitted[1] - fitted[0]
    room = EDGE_ROOM_FRACTION * length * max(1.0 - length / fitted_length, 0.0)
    lowest = min(fitted[0] - room, low)
    highest = max(fitted[1] + room - length, low)
    new_low = min(max(low + shift, lowest), highest)
    return new_low, new_low + length


def brought_back(shown: AxisRange, fitted: AxisRange) -> AxisRange:
    """``shown`` as it is if any of ``fitted`` is in it, else moved to the nearer end of that."""
    length = shown[1] - shown[0]
    if shown[0] >= fitted[1]:
        return fitted[1] - length, fitted[1]
    if shown[1] <= fitted[0]:
        return fitted[0], fitted[0] + length
    return shown


def zoomed_range(shown: AxisRange, fitted: AxisRange, factor: float, anchor: float) -> AxisRange:
    """``shown`` zoomed in by ``factor`` (below 1: out) with ``anchor`` (mm) kept where it is on
    screen, as far as ``fitted`` allows; ``fitted`` itself once all of it would show."""
    low, high = shown
    length, fitted_length = (high - low) / factor, fitted[1] - fitted[0]
    if length >= fitted_length * (1.0 - 1e-9):
        return fitted
    new_low = anchor - (anchor - low) / factor
    # Placed inside the limits first, so that only the shift from there is limited.
    inside = (fitted[0], fitted[0] + length)
    return limited_shift(inside, fitted, new_low - fitted[0])


class BenchViewBox(pg.ViewBox):
    """The side view's plotting area, which reports drags that start on nothing draggable."""

    dragged = pyqtSignal(QPointF)  # by this many pixels since the last report

    def mouseDragEvent(self, ev, axis=None) -> None:
        """Report a drag with the left or middle button, along one axis only if it started on
        that axis's numbers."""
        ev.accept()
        if ev.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return
        moved = ev.pos() - ev.lastPos()
        self.dragged.emit(QPointF(0.0 if axis == 1 else moved.x(), 0.0 if axis == 0 else moved.y()))


class BenchZoom(QObject):
    """What part of the bench the side view shows, and the gestures that change it.

    Parameters
    ----------
    view : SideView
        The side view. Its fitted ranges are the limits, and its ``apply_shown_ranges`` is
        called after every change here.
    """

    zoomed_changed = pyqtSignal(bool)  # zoomed in (True), or back to the whole view (False)
    true_scale_changed = pyqtSignal(bool)

    def __init__(self, view: SideView) -> None:
        super().__init__(view)
        self.view = view
        # The z and y ranges on screen while zoomed in; None while the whole view is shown.
        self.ranges: tuple[AxisRange, AxisRange] | None = None
        self.true_scale = False  # z and y are drawn at the same scale
        self._whole_height = True  # the y range on screen is all of the fitted one
        self.is_moving = False  # during a gesture: many rays are then drawn quickly
        self._fitted_number_width_px = 0.0  # see _hold_plot_width
        self._scrolling_zooms = False  # what the scroll that may now coast on was doing
        self._settle_timer = QTimer(self)
        self._settle_timer.setSingleShot(True)
        self._settle_timer.setInterval(SETTLE_MS)
        self._settle_timer.timeout.connect(self._on_settled)
        view.getPlotItem().vb.dragged.connect(self.pan)
        view.getPlotItem().vb.sigResized.connect(self._keep_true_scale)

    @property
    def is_zoomed(self) -> bool:
        """True while something else than the whole view is shown, true scale included."""
        return self.ranges is not None

    # ------------------------------------------------------------------ changing the view

    def zoom(self, factor: float, scene_position: QPointF) -> None:
        """Zoom in by ``factor`` (below 1: out) about a point of the view's scene. Ignored
        while something is dragged: the axes stay still under what is held."""
        if self.view.is_dragging():
            return
        z_range, y_range = self._shown()
        factor = min(factor, max((z_range[1] - z_range[0]) / LEAST_SHOWN_Z_MM, 1.0))
        point = self.view.getPlotItem().vb.mapSceneToView(scene_position)
        # A pointer over the axis numbers counts as at the edge of the plot.
        anchor_z = min(max(point.x(), z_range[0]), z_range[1])
        anchor_y = min(max(point.y(), y_range[0]), y_range[1])
        new_y_range = zoomed_range(y_range, self.view.fitted_y_range, factor, anchor_y)
        if self.true_scale:  # the whole height is the furthest out, also along z
            factor = (y_range[1] - y_range[0]) / (new_y_range[1] - new_y_range[0])
        new_z_range = zoomed_range(z_range, self.view.fitted_z_range, factor, anchor_z)
        self._show(new_z_range, new_y_range, by_gesture=True)

    def pan(self, moved_px: QPointF) -> None:
        """Move the picture by this much on screen, if zoomed in and nothing is dragged."""
        if not self.is_zoomed or self.view.is_dragging():
            return
        z_range, y_range = self._shown()
        mm_per_px_z, mm_per_px_y = self.view.getPlotItem().vb.viewPixelSize()
        self._show(
            limited_shift(z_range, self.view.fitted_z_range, -moved_px.x() * mm_per_px_z),
            limited_shift(y_range, self.view.fitted_y_range, moved_px.y() * mm_per_px_y),
            by_gesture=True,
        )

    def fit(self) -> None:
        """Go back to the view of the whole design."""
        was_true_scale, self.true_scale = self.true_scale, False
        if self.is_zoomed:
            self._show(self.view.fitted_z_range, self.view.fitted_y_range)
        if was_true_scale:
            self.true_scale_changed.emit(False)

    def show_true_scale(self, centre_z: float | None = None) -> None:
        """Show the whole height with z at the same scale: about ``centre_z`` (mm), or what is in
        the middle of a zoomed view, or else from the start of the bench."""
        if self.true_scale or self.view.is_dragging():
            return
        (low, high), fitted = self._shown()[0], self.view.fitted_z_range
        length = self._true_length(self.view.fitted_y_range)
        if centre_z is None:
            centre_z = 0.5 * (low + high) if self.is_zoomed else fitted[0] + 0.5 * length
        self.true_scale = True
        inside = (fitted[0], fitted[0] + length)
        self._show(
            limited_shift(inside, fitted, centre_z - 0.5 * length - fitted[0]),
            self.view.fitted_y_range,
        )
        self.true_scale_changed.emit(True)

    def set_true_scale(self, on: bool) -> None:
        """Draw z and y at the same scale, or fit the whole bench again."""
        if on:
            self.show_true_scale()
        else:
            self.fit()

    def _true_length(self, y_range: AxisRange) -> float:
        """The length of the axis (mm) that fits across the plot at the scale of ``y_range``."""
        plot = self.view.getPlotItem().vb
        return (y_range[1] - y_range[0]) * plot.width() / max(plot.height(), 1.0)

    def _at_true_scale(self, z_range: AxisRange, y_range: AxisRange) -> AxisRange:
        """``z_range`` made as long as true scale takes, about its middle; a bench that is shorter
        stands in the middle of the view."""
        fitted = self.view.fitted_z_range
        length = self._true_length(y_range)
        if length >= fitted[1] - fitted[0]:
            low = 0.5 * (sum(fitted) - length)
            return low, low + length
        if abs(length - (z_range[1] - z_range[0])) < 1e-9 * length:
            return z_range
        inside = (fitted[0], fitted[0] + length)
        return limited_shift(inside, fitted, 0.5 * (sum(z_range) - length) - fitted[0])

    def _keep_true_scale(self, *_args) -> None:
        """The plot has another size now."""
        if self.true_scale:
            self._show(*self._shown())

    def follow_fitted_ranges(self) -> None:
        """The design's own ranges have changed. While zoomed in, what is on screen stays, so
        that an edit does not make the view jump; only an axis of which more is shown than the
        whole view now has goes back to that. A view that the design is no longer in, as another
        one is much shorter, moves to the end of it."""
        z_range, y_range = (
            fitted if shown[1] - shown[0] >= fitted[1] - fitted[0] else brought_back(shown, fitted)
            for shown, fitted in zip(
                self._shown(), (self.view.fitted_z_range, self.view.fitted_y_range)
            )
        )
        if self.true_scale and self._whole_height:
            y_range = self.view.fitted_y_range  # a taller part shows whole
        self._show(z_range, y_range)

    def end_z_at(self, z_mm: float) -> None:
        """Pan, if zoomed in, so that the right-hand edge of the view is at ``z_mm``."""
        if self.is_zoomed:
            (low, high), y_range = self._shown()
            self._show((low + z_mm - high, z_mm), y_range)

    def reveal(self, start_z: float, end_z: float) -> None:
        """If zoomed in and all of a stretch of the axis (mm) is out of view, pan just far
        enough to show its near end."""
        (low, high), y_range = self._shown()
        if not self.is_zoomed or (end_z >= low and start_z <= high):
            return
        length = high - low
        wanted = min(end_z - start_z, 0.5 * length) + REVEAL_MARGIN_FRACTION * length
        shift = start_z + wanted - high if start_z > high else end_z - wanted - low
        self._show(limited_shift((low, high), self.view.fitted_z_range, shift), y_range)

    def _shown(self) -> tuple[AxisRange, AxisRange]:
        return self.view.shown_z_range, self.view.shown_y_range

    def _show(self, z_range: AxisRange, y_range: AxisRange, by_gesture: bool = False) -> None:
        was_zoomed = self.is_zoomed
        if self.true_scale:
            z_range = self._at_true_scale(z_range, y_range)
        self._whole_height = y_range == self.view.fitted_y_range
        whole_view = (self.view.fitted_z_range, self.view.fitted_y_range)
        is_whole = (z_range, y_range) == whole_view and not self.true_scale
        self.ranges = None if is_whole else (z_range, y_range)
        if by_gesture:
            self._settle_timer.start()
            if not self.is_moving:
                self.is_moving = True
                self.view.restyle_ray_curves()
        if self.is_zoomed != was_zoomed:
            self._hold_plot_width(self.is_zoomed)
        self.view.apply_shown_ranges()
        if self.is_zoomed != was_zoomed:
            self.zoomed_changed.emit(self.is_zoomed)

    def _hold_plot_width(self, hold: bool) -> None:
        """Do not let the plot widen while zoomed in, as the y axis's numbers get shorter: the
        picture would shift sideways under the pointer. (Longer numbers still take the room they
        need.) Back at the whole view, the axis is as wide as it was."""
        axis = self.view.getPlotItem().getAxis("left")
        if hold:
            self._fitted_number_width_px = axis.textWidth
        else:
            axis.textWidth = self._fitted_number_width_px
        axis.setStyle(autoReduceTextSpace=not hold)  # this also applies the width

    def _on_settled(self) -> None:
        """The gesture is over: draw the rays smoothly again, and look at what the pointer is
        over now."""
        self.is_moving = False
        self.view.restyle_ray_curves()
        viewport = self.view.viewport()
        if viewport.underMouse() and not self.view.is_dragging():
            self.view.on_hover(self.view.mapToScene(viewport.mapFromGlobal(QCursor.pos())))

    # ------------------------------------------------------------------ gestures

    def handle_event(self, event: QEvent) -> bool:
        """Take a scroll or a pinch over the side view. True if the event was one of them: Qt
        must not have it too, as it would scroll the plot by the few pixels it can."""
        if event.type() == QEvent.Type.Wheel:
            self._on_scroll(event)
        elif (
            event.type() == QEvent.Type.NativeGesture
            and event.gestureType() == Qt.NativeGestureType.ZoomNativeGesture
        ):
            # ``value`` is the change of scale since the last event of the pinch.
            self.zoom(max(1.0 + event.value(), 0.1), self._scene_position(event))
        else:
            return False
        event.accept()
        return True

    def _on_scroll(self, event: QEvent) -> None:
        """Zoom with Cmd/Ctrl held (Windows reports a pinch on its touchpads so too), and pan
        otherwise."""
        holds_control = bool(event.modifiers() & Qt.KeyboardModifier.ControlModifier)
        if event.phase() == Qt.ScrollPhase.ScrollMomentum:
            # The fingers have left the trackpad: a pan coasts on, but a zoom stops, and
            # neither turns into the other as Cmd is pressed or let go.
            if self._scrolling_zooms:
                return
        else:
            self._scrolling_zooms = holds_control
        if self._scrolling_zooms:
            notches = event.angleDelta().y() / WHEEL_NOTCH
            if notches:
                self.zoom(ZOOM_PER_NOTCH**notches, self._scene_position(event))
            return

        moved_px = QPointF(event.pixelDelta())  # a trackpad's; a mouse wheel has none
        if moved_px.isNull():
            moved_px = QPointF(event.angleDelta()) * (PAN_PER_NOTCH_PX / WHEEL_NOTCH)
            along = self._whole_height  # a wheel has nowhere else to go
        else:
            along = False
        along |= bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
        if along and moved_px.x() == 0.0:  # along the axis, for a wheel that only goes
            moved_px = QPointF(moved_px.y(), 0.0)  # up and down (macOS swaps them itself)
        self.pan(moved_px)

    def _scene_position(self, event: QEvent) -> QPointF:
        return self.view.mapToScene(event.position().toPoint())
