"""The context bar's controls for an obstruction (#374), selected or being placed.

A drop-down of the body's shapes, the body's size (a diameter, or width × height; the two
take turns in one slot as wide as the wider, so changing the shape moves nothing else), where
its centre is (x, y), and its spider vanes: how many, how wide ("×") and at what angle ("at"). The limits are
those of ``raycrafter.core.obstructions``.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QStackedWidget, QWidget

from raycrafter.core.obstructions import (
    CENTRE_RANGE_MM,
    MAX_VANE_COUNT,
    SIZE_RANGE_MM,
    VANE_WIDTH_RANGE_MM,
)
from raycrafter.core.state import ObstructionShape, PlacedObstruction
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row

SHAPE_BOX_WIDTH_PX = 106  # holds "Rectangular"
SIZE_BOX_WIDTH_PX = 90  # holds "100.0 mm"
CENTRE_BOX_WIDTH_PX = 86  # holds "-100.0 mm"
COUNT_BOX_WIDTH_PX = 40  # holds "12"
VANE_WIDTH_BOX_WIDTH_PX = 72  # holds "20.0 mm"
ANGLE_BOX_WIDTH_PX = 70  # holds "359.9°"
SHAPE_LABELS = {
    ObstructionShape.ROUND: "Round",
    ObstructionShape.ELLIPSE: "Elliptical",
    ObstructionShape.RECTANGLE: "Rectangular",
}


class ObstructionSettings(QWidget):
    """The settings of one obstruction.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: keyword arguments for ``OpticalModel.set_obstruction``.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        for shape, text in SHAPE_LABELS.items():
            self.shape_box.addItem(text, shape)
        self.shape_box.setToolTip("Shape of the body")
        self.shape_box.activated.connect(
            lambda row: self.settings_changed.emit({"shape": self.shape_box.itemData(row)})
        )
        layout.addWidget(self.shape_box)

        # A round body's diameter and the others' width and height take turns in one slot.
        self.size_slot = QStackedWidget()
        round_page, other_page = QWidget(), QWidget()
        round_row, other_row = page_row(round_page), page_row(other_page)
        self.size_slot.addWidget(round_page)
        self.size_slot.addWidget(other_page)
        layout.addWidget(self.size_slot)
        self.diameter_box = self._box("diameter_mm", SIZE_RANGE_MM, " mm", SIZE_BOX_WIDTH_PX)
        self.diameter_box.setToolTip("Diameter of the body (0: vanes only)")
        round_row.addWidget(group("⌀ =", self.diameter_box))
        round_row.addStretch(1)
        self.width_box = self._box("width_mm", SIZE_RANGE_MM, " mm", SIZE_BOX_WIDTH_PX)
        self.width_box.setToolTip("Width of the body, along x")
        self.height_box = self._box("height_mm", SIZE_RANGE_MM, " mm", SIZE_BOX_WIDTH_PX)
        self.height_box.setToolTip("Height of the body, along y")
        other_row.addWidget(group("size =", self.width_box, "×", self.height_box))

        centre_limits = (-CENTRE_RANGE_MM, CENTRE_RANGE_MM)
        self.centre_x_box = self._box("centre_x_mm", centre_limits, " mm", CENTRE_BOX_WIDTH_PX)
        self.centre_x_box.setToolTip("Centre of the body, x")
        self.centre_y_box = self._box("centre_y_mm", centre_limits, " mm", CENTRE_BOX_WIDTH_PX)
        self.centre_y_box.setToolTip("Centre of the body, y")
        layout.addWidget(group("x, y =", self.centre_x_box, self.centre_y_box))

        self.vane_count_box = number_box(COUNT_BOX_WIDTH_PX, (0, MAX_VANE_COUNT), 0)
        self.vane_count_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"vane_count": round(value)})
        )
        self.vane_count_box.setToolTip("Number of spider vanes")
        self.vane_width_box = self._box(
            "vane_width_mm", VANE_WIDTH_RANGE_MM, " mm", VANE_WIDTH_BOX_WIDTH_PX
        )
        self.vane_width_box.setToolTip("Width of each vane")
        self.vane_angle_box = self._box("vane_angle_deg", (0.0, 359.9), "°", ANGLE_BOX_WIDTH_PX)
        self.vane_angle_box.setWrapping(True)
        self.vane_angle_box.setToolTip("Direction of the first vane, from x towards y")
        vanes = (self.vane_count_box, "×", self.vane_width_box, "at", self.vane_angle_box)
        layout.addWidget(group("vanes =", *vanes))
        layout.addStretch(1)

    def _box(
        self, key: str, limits: tuple[float, float], suffix: str, width_px: int
    ) -> QDoubleSpinBox:
        """A box for the setting ``key``, which reports its changes."""
        box = number_box(width_px, limits, 1, suffix)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
        return box

    def show_obstruction(self, obstruction: PlacedObstruction) -> None:
        """Show an obstruction's settings, without emitting ``settings_changed``."""
        self.shape_box.setCurrentIndex(self.shape_box.findData(obstruction.shape))
        is_round = obstruction.shape == ObstructionShape.ROUND
        self.size_slot.setCurrentIndex(0 if is_round else 1)
        values = (
            (self.diameter_box, obstruction.diameter_mm),
            (self.width_box, obstruction.width_mm),
            (self.height_box, obstruction.height_mm),
            (self.centre_x_box, obstruction.centre_x_mm),
            (self.centre_y_box, obstruction.centre_y_mm),
            (self.vane_count_box, float(obstruction.vane_count)),
            (self.vane_width_box, obstruction.vane_width_mm),
            (self.vane_angle_box, obstruction.vane_angle_deg),
        )
        for box, value in values:
            self._set_value(box, value)

    @staticmethod
    def _set_value(box: QDoubleSpinBox, value: float) -> None:
        """Show a value in a box without emitting ``valueChanged``; a box being typed in is
        left alone when it already shows the value."""
        if box.value() != round(value, box.decimals()):
            box.blockSignals(True)
            box.setValue(value)
            box.blockSignals(False)
