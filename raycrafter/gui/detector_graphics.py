"""The detector on the side view: a thick bar on the image surface as tall as its active area.

``SideDetector`` draws the bench's detector and handles it with the mouse: hovering,
selecting, and placing one, when a see-through ghost follows the pointer. It is kept apart from
``raycrafter.gui.side_view``, which passes it the mouse events, to keep that file a
manageable size. The housing of a named detector is drawn faintly (``detector_parts``).
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import numpy as np
import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt

from raycrafter import palette
from raycrafter.core.detector import place_detector
from raycrafter.core.detector_parts import housing_lines_at
from raycrafter.core.image_surface import image_profile, image_sag_mm, image_shape
from raycrafter.core.section_view import drawn_detector
from raycrafter.core.state import Detector
from raycrafter.gui.style import colour_with_alpha, join_with_gaps

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

BAR_WIDTH_PX = 7
MARKED_BAR_WIDTH_PX = 9  # under the pointer or selected
HOUSING_WIDTH_PX = 1.5  # the lines of a named detector's housing
HOUSING_Z_VALUE = 5  # under the bar
GRAB_HALF_WIDTH_PX = 6  # the pointer is over the detector this far either side of the plane
BAR_Z_VALUE = 20  # above the rays and the image line, below the captions
GHOST_Z_VALUE = 80  # as the ghost of a lens
GHOST_ALPHA = 130  # opacity (0-255) of the ghost of a detector being placed


class SideDetector:
    """The detector's bar, the ghost of one being placed, and what the mouse does to them.

    Parameters
    ----------
    view : SideView
        The side view: its model and plot are used, and its ``detector_selected`` and
        ``detector_placed`` signals emitted.

    Attributes
    ----------
    hovered, selected : bool
        Whether the pointer is over the detector, and whether it is selected.
    placing : bool
        True while a ghost follows the pointer, waiting for a click.
    pending : Detector
        The detector being placed, with the shape and size chosen for it.
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.plot_item = view.getPlotItem()
        self.hovered = False
        self.selected = False
        self.placing = False
        self.pending = Detector()
        self.ghost_z = 0.0  # where the ghost was last drawn, mm
        self.z = 0.0  # of the bar, mm
        self.half_height_mm = 0.0
        self.bar = pg.PlotCurveItem()
        self.bar.setZValue(BAR_Z_VALUE)
        self.ghost = pg.PlotCurveItem()
        self.ghost.setZValue(GHOST_Z_VALUE)
        # A named detector's housing (#593), and the ghost's: a line above the axis and one below
        self.housing = self._housing_curve(palette.DETECTOR_HOUSING, HOUSING_Z_VALUE)
        self.ghost_housing = self._housing_curve(
            colour_with_alpha(palette.DETECTOR_HOUSING, GHOST_ALPHA), GHOST_Z_VALUE
        )
        for item in (self.bar, self.ghost, self.ghost_housing):
            self.plot_item.addItem(item, ignoreBounds=True)
            item.hide()
        self.plot_item.addItem(self.housing, ignoreBounds=True)

    @staticmethod
    def _housing_curve(colour, z_value: int) -> pg.PlotCurveItem:
        curve = pg.PlotCurveItem(connect="finite", pen=pg.mkPen(colour, width=HOUSING_WIDTH_PX))
        curve.setZValue(z_value)
        return curve

    @staticmethod
    def _draw_housing(curve: pg.PlotCurveItem, detector: Detector | None, image_z: float) -> None:
        """Draw the housing of a named detector whose active area is at ``image_z``; nothing for
        any other."""
        lines = housing_lines_at(detector, image_z)
        curve.setData(
            *(join_with_gaps([z for z, _ in lines], [y for _, y in lines]) if lines else ([], []))
        )

    # ------------------------------------------------------------------ drawing

    def update(self) -> None:
        """Draw the bench's detector on the image plane (in the section shown, #449); deselect
        one that has gone."""
        state = self.view.drawn_state
        self._draw_housing(self.housing, state.detector, state.image_z)
        if state.detector is None:
            was_selected = self.selected
            self.hovered = self.selected = False
            self.bar.hide()
            if was_selected:
                self.view.detector_selected.emit(False)
            return
        self.z, self.half_height_mm = state.image_z, state.detector.half_height_mm
        self.bar.setData(*image_profile(state, self.half_height_mm))
        marked = self.hovered or self.selected  # then darker and wider
        self.bar.setPen(
            self._pen(
                palette.DETECTOR_HOVER if marked else palette.DETECTOR,
                MARKED_BAR_WIDTH_PX if marked else BAR_WIDTH_PX,
            )
        )
        self.bar.show()

    @staticmethod
    def _pen(colour, width_px: int):
        pen = pg.mkPen(colour, width=width_px)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # the bar ends where the active area does
        return pen

    def is_at(self, view_point: QPointF) -> bool:
        """True if the point (in the plot's mm) is on the detector, or a few pixels beside."""
        if not self.bar.isVisible():
            return False
        margin_mm = GRAB_HALF_WIDTH_PX * self.plot_item.vb.viewPixelSize()[0]
        if abs(view_point.y()) > self.half_height_mm:
            return False
        shape = image_shape(self.view.drawn_state)
        sag_mm = float(image_sag_mm(shape, 0.0, view_point.y()))
        return bool(abs(view_point.x() - self.z - np.nan_to_num(sag_mm)) <= margin_mm)

    # ------------------------------------------------------------ hover and select

    def set_hovered(self, hovered: bool) -> None:
        """Remember whether the pointer is over the detector, and redraw it if that changed."""
        if hovered != self.hovered:
            self.hovered = hovered
            self.update()
            self.view.place_name_tag()

    def set_selected(self, selected: bool) -> None:
        """Select the detector, or deselect it, and emit ``detector_selected``."""
        selected = selected and self.view.model.state.detector is not None
        if selected == self.selected:
            return
        self.selected = selected
        self.update()
        self.view.detector_selected.emit(selected)

    # ------------------------------------------------------------------ placing

    def start_placement(self, pending: Detector) -> None:
        """A ghost of ``pending`` follows the pointer; a click puts the image plane there
        with it."""
        view = self.view
        view.cancel_placement()  # of lenses, or of an earlier detector
        view.close_gap_editor()
        self.pending = pending
        self.placing = True
        for graphics in view.element_graphics:
            graphics.set_movable(False)
        view.update_image_line_movable()  # a click near it now places
        view.set_hovered_element(None)
        view.viewport().setCursor(Qt.CursorShape.CrossCursor)
        state = view.model.state
        fixed = view.image_line_locked or (bool(state.elements) and state.image_gap_locked)
        where = (
            "The image plane is locked: click to put the detector on it."
            if fixed
            else "Click on the axis to put the image plane and its detector there."
        )
        view.message_requested.emit(
            f"{where} Its shape and size are set above. Esc or right-click to cancel."
        )

    def end_placement(self) -> None:
        """Remove the ghost and make the bench draggable again."""
        self.placing = False
        self.hide_ghost()
        for graphics in self.view.element_graphics:
            graphics.set_movable(True)
        self.view.update_image_line_movable()
        self.view.viewport().unsetCursor()

    def hide_ghost(self) -> None:
        """Hide the detector that follows the pointer, and its housing."""
        self.ghost.hide()
        self.ghost_housing.hide()

    def move_ghost(self, scene_position: QPointF) -> None:
        """Show the ghost where a click would put the detector (hidden outside the plot)."""
        view_box = self.plot_item.vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            self.hide_ghost()
            return
        trial = copy.deepcopy(self.view.model.state)  # to see where it would end up
        place_detector(
            trial,
            view_box.mapSceneToView(scene_position).x(),
            max_z_mm=self.view.image_max_z(),
            image_fixed=self.view.image_line_locked,
        )
        self.ghost_z = trial.image_z
        self._draw_ghost()

    def change_pending(self, pending: Detector) -> None:
        """New settings for the detector being placed: redraw its ghost, if it shows."""
        self.pending = pending
        if self.ghost.isVisible():
            self._draw_ghost()

    def _draw_ghost(self) -> None:
        half_height_mm = drawn_detector(self.pending, self.view.section).half_height_mm
        state = self.view.drawn_state
        z, y = image_profile(state, half_height_mm)
        self.ghost.setData(z + (self.ghost_z - state.image_z), y)
        see_through = colour_with_alpha(palette.DETECTOR, GHOST_ALPHA)
        self.ghost.setPen(self._pen(see_through, BAR_WIDTH_PX))
        self.ghost.show()
        self._draw_housing(self.ghost_housing, self.pending, self.ghost_z)
        self.ghost_housing.show()

    def place_at(self, scene_position: QPointF) -> bool:
        """A click while placing: put the detector there. False if outside the plot."""
        view_box = self.plot_item.vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            return False
        self.view.model.place_detector(
            view_box.mapSceneToView(scene_position).x(),
            max_z_mm=self.view.image_max_z(),
            image_fixed=self.view.image_line_locked,
            new_detector=self.pending,
        )
        return True
