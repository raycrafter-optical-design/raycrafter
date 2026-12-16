"""The context bar's control for a selected cylindrical or rectangular lens (#365): how far it
is turned about the axis, and which way a cylinder then has its power.

The rules are those of ``raycrafter.core.cylinders``; a refused value is explained by the tool
actions, which then show the lens as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.cylinders import power_angle_deg
from raycrafter.core.state import PlacedLens
from raycrafter.gui.bar_controls import group, number_box, page_row

TURN_BOX_WIDTH_PX = 90  # holds "179.9°", with room for Linux's wider serif
POWER_LABEL_WIDTH_PX = 130  # holds "power along 179.9°"


class LensTurnSettings(QWidget):
    """How far the selected lens is turned about the axis.

    Signals
    -------
    rotation_changed(float)
        The user changed the turn (degrees from +x towards +y).
    """

    rotation_changed = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        layout.addWidget(QLabel("Lens"))
        self.turn_box = number_box(TURN_BOX_WIDTH_PX, (0.0, 180.0), 1, "°")
        self.turn_box.setWrapping(True)  # half a turn is the same lens
        self.turn_box.setToolTip("Turned about the axis, from x towards y")
        self.turn_box.valueChanged.connect(self.rotation_changed.emit)
        layout.addWidget(group("turned =", self.turn_box))
        # Always there (empty for a rectangle of revolution), so that nothing moves.
        self.power_label = QLabel()
        self.power_label.setFixedWidth(POWER_LABEL_WIDTH_PX)
        self.power_label.setToolTip("Direction of a cylinder's power, from x towards y")
        layout.addWidget(self.power_label)

    def show_lens(self, lens: PlacedLens) -> None:
        """Show a lens's turn, without emitting ``rotation_changed``."""
        if self.turn_box.value() != round(lens.rotation_deg, self.turn_box.decimals()):
            self.turn_box.blockSignals(True)
            self.turn_box.setValue(lens.rotation_deg)
            self.turn_box.blockSignals(False)
        power = f"power along {power_angle_deg(lens):g}°" if lens.is_cylindrical else ""
        self.power_label.setText(power)
