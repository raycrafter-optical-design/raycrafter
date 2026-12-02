"""A curved image surface in the window: its curve on the side view and its radius box.

The box sits in the context bar whatever the tool, so that the setting can be seen. The
side view's straight image line stays as the thing that is dragged, at the vertex of the
surface; for a curved image it is drawn thin and the surface itself solid. It is kept apart
from ``raycrafter.gui.side_view`` and ``raycrafter.gui.context_bar`` to keep those files a
manageable size.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import pyqtgraph as pg
from PyQt6.QtCore import Qt
from PyQt6.QtGui import QValidator
from PyQt6.QtWidgets import QAbstractSpinBox, QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from raycrafter import palette
from raycrafter.core.image_surface import (
    SMALLEST_IMAGE_RADIUS_MM,
    image_half_height_mm,
    image_profile,
)
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.side_view import SideView

CURVE_Z_VALUE = 15  # above the rays, below the detector
STATUS_MESSAGE_MS = 8000
LARGEST_RADIUS_MM = 1e7  # of the box
BOX_WIDTH_PX = 106
# One press of an arrow changes the curvature (1 / radius) by this much, so that the steps
# are even in the shape of the surface: from flat the radius goes 2000, 1000, 667, 500 mm.
CURVATURE_STEP_PER_MM = 0.0005
FLAT_TEXT = "flat"
RADIUS_TIP = (
    "Radius of curvature of the image surface, in mm. Positive: its centre is beyond the "
    "image; negative: towards the lenses. The arrows bend it a step at a time. Type a "
    "radius, or 0 for a flat image."
)


class ImageRadiusSpinBox(QDoubleSpinBox):
    """A radius in mm, with 0 standing for a flat surface and shown as "flat"."""

    def __init__(self) -> None:
        super().__init__()
        self.setDecimals(3)
        self.setRange(-LARGEST_RADIUS_MM, LARGEST_RADIUS_MM)
        self.setKeyboardTracking(False)  # a radius being typed is applied once complete
        self.setToolTip(RADIUS_TIP)
        self.setFixedSize(BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)

    def textFromValue(self, value: float) -> str:
        """The radius with its unit, or "flat"."""
        if value == 0.0:
            return FLAT_TEXT
        return f"{value:.3f}".rstrip("0").rstrip(".") + " mm"

    @staticmethod
    def _number_text(text: str) -> str:
        return text.strip().lower().removesuffix("mm").strip().replace(",", ".")

    def valueFromText(self, text: str) -> float:
        """The radius typed; 0 for "flat" or nothing."""
        try:
            return float(self._number_text(text))
        except ValueError:
            return 0.0

    def validate(self, text: str, position: int) -> tuple[QValidator.State, str, int]:
        """Allow numbers, with or without the unit, and the word "flat"."""
        number = self._number_text(text)
        state = QValidator.State.Invalid
        if number == FLAT_TEXT:
            state = QValidator.State.Acceptable
        elif number in ("", "-", "+", ".", "-.") or FLAT_TEXT.startswith(number):
            state = QValidator.State.Intermediate
        else:
            try:
                if abs(float(number)) <= LARGEST_RADIUS_MM:
                    state = QValidator.State.Acceptable
            except ValueError:
                pass
        return state, text, position

    def stepBy(self, steps: int) -> None:
        """Bend the surface ``steps`` steps of curvature, stopping at flat on the way
        from one side to the other."""
        self.interpretText()
        before = 0.0 if self.value() == 0.0 else 1.0 / self.value()
        after = before + steps * CURVATURE_STEP_PER_MM
        if abs(after) < 1e-9 or before * after < 0.0:
            self.setValue(0.0)
            return
        limit = 1.0 / SMALLEST_IMAGE_RADIUS_MM
        self.setValue(1.0 / min(max(after, -limit), limit))

    def stepEnabled(self) -> QAbstractSpinBox.StepEnabledFlag:
        """Both arrows always work: they bend the surface one way or the other."""
        flags = QAbstractSpinBox.StepEnabledFlag
        return flags.StepUpEnabled | flags.StepDownEnabled


class ImageRadiusControl(QWidget):
    """The context bar's labelled box for the radius of the image surface."""

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        label = QLabel("Image R")
        label.setToolTip(RADIUS_TIP)
        layout.addWidget(label)
        self.box = ImageRadiusSpinBox()
        layout.addWidget(self.box)

    def show_radius(self, radius_mm: float) -> None:
        """Show the design's radius (inf: flat) without reporting it as a change."""
        value = 0.0 if math.isinf(radius_mm) else radius_mm
        if round(value, 3) == round(self.box.value(), 3):
            return
        self.box.blockSignals(True)
        self.box.setValue(value)
        self.box.blockSignals(False)


def set_radius(window: MainWindow, radius_mm: float) -> None:
    """Curve the image to the radius chosen (0: flat), or say why that cannot be."""
    try:
        window.model.set_image_radius(radius_mm)
    except ValueError as error:
        window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
        window.context_bar.image_radius.show_radius(window.model.state.image_radius_mm)
        return
    window.request_update(undo_merge_key="image radius")  # a run of steps undoes at once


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
