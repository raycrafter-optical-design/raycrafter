"""A curved image surface on the side view, and the menu actions that set its radius.

The straight image line stays as the thing that is dragged, at the vertex of the surface; for
a curved image it is drawn thin and the surface itself solid. It is kept apart from
``raycrafter.gui.side_view`` and ``raycrafter.gui.main_window`` to keep those files a
manageable size.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import QPointF, Qt
from PyQt6.QtWidgets import QInputDialog, QMenu

from raycrafter import palette
from raycrafter.core.image_surface import image_half_height_mm, image_profile, image_sag_mm

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.side_view import SideView

GRAB_HALF_WIDTH_PX = 6  # a right click this near the surface is on it
CURVE_Z_VALUE = 15  # above the rays, below the detector
STATUS_MESSAGE_MS = 8000
LARGEST_RADIUS_MM = 1e7  # of the dialog's box


class SideImageSurface:
    """The curve of a curved image surface on the side view."""

    def __init__(self, view: SideView) -> None:
        self.view = view
        pen = pg.mkPen(palette.IMAGE, width=3, style=Qt.PenStyle.SolidLine)
        self.curve = pg.PlotCurveItem(pen=pen)
        self.curve.setZValue(CURVE_Z_VALUE)
        view.getPlotItem().addItem(self.curve, ignoreBounds=True)

    def update(self, image_z_mm: float) -> None:
        """Draw the surface with its vertex at ``image_z_mm``, or nothing for a flat image."""
        state = self.view.model.state
        if math.isinf(state.image_radius_mm):
            self.curve.setVisible(False)
            return
        z, y = image_profile(state, image_half_height_mm(state))
        self.curve.setData(z + (image_z_mm - state.image_z), y)
        self.curve.setVisible(True)

    def is_at(self, scene_position: QPointF) -> bool:
        """Whether the pointer is on the image: its line, or its curve if it is curved."""
        state = self.view.model.state
        view_box = self.view.getPlotItem().vb
        point = view_box.mapSceneToView(scene_position)
        heights_z = [state.image_z]
        if math.isfinite(state.image_radius_mm) and abs(point.y()) <= image_half_height_mm(state):
            heights_z.append(
                state.image_z + float(image_sag_mm(state.image_radius_mm, 0, point.y()))
            )
        return any(
            abs(scene_position.x() - view_box.mapViewToScene(QPointF(z, point.y())).x())
            <= GRAB_HALF_WIDTH_PX
            for z in heights_z
        )


def add_image_surface_actions(menu: QMenu, window: MainWindow) -> None:
    """Add what can be done to the shape of the image surface to a menu."""
    menu.addAction("Image surface radius\u2026").triggered.connect(lambda: ask_image_radius(window))
    if math.isfinite(window.model.state.image_radius_mm):
        menu.addAction("Make the image flat").triggered.connect(lambda: set_radius(window, None))


def ask_image_radius(window: MainWindow) -> None:
    """Ask for the radius of the image surface and apply it."""
    present = window.model.state.image_radius_mm
    radius_mm, accepted = QInputDialog.getDouble(
        window,
        "Image surface radius",
        "Radius of curvature in mm (0 for flat).\n"
        "Positive: the centre is beyond the image; negative: towards the lenses.",
        value=0.0 if math.isinf(present) else present,
        min=-LARGEST_RADIUS_MM,
        max=LARGEST_RADIUS_MM,
        decimals=3,
    )
    if accepted:
        set_radius(window, radius_mm)


def set_radius(window: MainWindow, radius_mm: float | None) -> None:
    """Curve the image or make it flat, or say why that cannot be."""
    try:
        window.model.set_image_radius(radius_mm)
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        return
    window.request_update()
