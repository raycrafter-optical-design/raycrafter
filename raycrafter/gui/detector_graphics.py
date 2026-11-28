"""The detector on the side view: a thick bar on the image plane as tall as its active area.

``SideDetector`` draws the bench's detector and handles it with the mouse: hovering,
selecting, and placing one, when a dashed ghost follows the pointer. It is kept apart from
``raycrafter.gui.side_view``, which passes it the mouse events, to keep that file a
manageable size.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt

from raycrafter import palette
from raycrafter.core.detector import place_detector
from raycrafter.core.state import Detector

if TYPE_CHECKING:
    from raycrafter.gui.side_view import SideView

BAR_WIDTH_PX = 7
MARKED_BAR_WIDTH_PX = 9  # under the pointer or selected
GRAB_HALF_WIDTH_PX = 6  # the pointer is over the detector this far either side of the plane
BAR_Z_VALUE = 20  # above the rays and the image line, below the captions
GHOST_Z_VALUE = 80  # as the ghost of a lens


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
    """

    def __init__(self, view: SideView) -> None:
        self.view = view
        self.plot_item = view.getPlotItem()
        self.hovered = False
        self.selected = False
        self.placing = False
        self.z = 0.0  # of the bar, mm
        self.half_height_mm = 0.0
        self.bar = pg.PlotCurveItem()
        self.bar.setZValue(BAR_Z_VALUE)
        self.ghost = pg.PlotCurveItem()
        self.ghost.setZValue(GHOST_Z_VALUE)
        for item in (self.bar, self.ghost):
            self.plot_item.addItem(item, ignoreBounds=True)
            item.hide()

    # ------------------------------------------------------------------ drawing

    def update(self) -> None:
        """Draw the bench's detector on the image plane; deselect one that has gone."""
        state = self.view.model.state
        if state.detector is None:
            was_selected = self.selected
            self.hovered = self.selected = False
            self.bar.hide()
            if was_selected:
                self.view.detector_selected.emit(False)
            return
        self.z, self.half_height_mm = state.image_z, state.detector.half_height_mm
        self.bar.setData([self.z, self.z], [-self.half_height_mm, self.half_height_mm])
        marked = self.hovered or self.selected  # then darker and wider
        self.bar.setPen(
            self._pen(
                palette.DETECTOR_HOVER if marked else palette.DETECTOR,
                MARKED_BAR_WIDTH_PX if marked else BAR_WIDTH_PX,
            )
        )
        self.bar.show()

    @staticmethod
    def _pen(colour: str, width_px: int, style: Qt.PenStyle = Qt.PenStyle.SolidLine):
        pen = pg.mkPen(colour, width=width_px, style=style)
        pen.setCapStyle(Qt.PenCapStyle.FlatCap)  # the bar ends where the active area does
        return pen

    def is_at(self, view_point: QPointF) -> bool:
        """True if the point (in the plot's mm) is on the detector, or a few pixels beside."""
        if not self.bar.isVisible():
            return False
        margin_mm = GRAB_HALF_WIDTH_PX * self.plot_item.vb.viewPixelSize()[0]
        return (
            abs(view_point.x() - self.z) <= margin_mm and abs(view_point.y()) <= self.half_height_mm
        )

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

    def start_placement(self) -> None:
        """A ghost detector follows the pointer; a click puts the image plane there with it."""
        view = self.view
        view.cancel_placement()  # of lenses, or of an earlier detector
        view.close_gap_editor()
        self.placing = True
        for graphics in view.element_graphics:
            graphics.region.setMovable(False)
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
        view.message_requested.emit(f"{where} Esc or right-click to cancel.")

    def end_placement(self) -> None:
        """Remove the ghost and make the bench draggable again."""
        self.placing = False
        self.ghost.hide()
        for graphics in self.view.element_graphics:
            graphics.region.setMovable(True)
        self.view.update_image_line_movable()
        self.view.viewport().unsetCursor()

    def move_ghost(self, scene_position: QPointF) -> None:
        """Show the ghost where a click would put the detector (hidden outside the plot)."""
        view_box = self.plot_item.vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            self.ghost.hide()
            return
        trial = copy.deepcopy(self.view.model.state)  # to see where it would end up
        place_detector(
            trial,
            view_box.mapSceneToView(scene_position).x(),
            max_z_mm=self.view.image_max_z(),
            image_fixed=self.view.image_line_locked,
        )
        assert trial.detector is not None  # placing gives it one
        self._draw_ghost(trial.detector, trial.image_z)

    def _draw_ghost(self, detector: Detector, z_mm: float) -> None:
        half_height_mm = detector.half_height_mm
        self.ghost.setData([z_mm, z_mm], [-half_height_mm, half_height_mm])
        self.ghost.setPen(self._pen(palette.DETECTOR, BAR_WIDTH_PX, Qt.PenStyle.DotLine))
        self.ghost.show()

    def place_at(self, scene_position: QPointF) -> bool:
        """A click while placing: put the detector there. False if outside the plot."""
        view_box = self.plot_item.vb
        if not view_box.sceneBoundingRect().contains(scene_position):
            return False
        self.view.model.place_detector(
            view_box.mapSceneToView(scene_position).x(),
            max_z_mm=self.view.image_max_z(),
            image_fixed=self.view.image_line_locked,
        )
        return True
