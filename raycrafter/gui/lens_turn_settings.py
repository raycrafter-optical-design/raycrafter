"""The context bar's control for a selected cylindrical or rectangular lens (#365): whether it
is turned about the axis by 0 or 90 degrees, and which way a cylinder then has its power.

The rules are those of ``raycrafter.core.cylinders``; a refused value is explained by the tool
actions, which then show the lens as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.cylinders import QUARTER_TURN_DEG, power_axis
from raycrafter.core.state import PlacedLens
from raycrafter.gui.bar_controls import drop_down, group, page_row

TURN_BOX_WIDTH_PX = 70  # holds "90°" and the drop-down's arrow, with room for Linux's wider serif
POWER_LABEL_WIDTH_PX = 100  # holds "power in y"
TURNS_DEG = (0.0, QUARTER_TURN_DEG)


class LensTurnSettings(QWidget):
    """Whether the selected lens is turned about the axis by 0 or 90 degrees.

    Signals
    -------
    rotation_changed(float)
        The user changed the turn (0 or 90 degrees, from +x towards +y).
    """

    rotation_changed = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        layout.addWidget(QLabel("Lens"))
        self.turn_box = drop_down(TURN_BOX_WIDTH_PX)
        for turn_deg in TURNS_DEG:
            self.turn_box.addItem(f"{turn_deg:g}°", turn_deg)
        self.turn_box.setToolTip("Turned about the axis, from x towards y")
        self.turn_box.currentIndexChanged.connect(self._emit_turn)
        layout.addWidget(group("turned =", self.turn_box))
        # Always there (empty for a rectangle of revolution), so that nothing moves.
        self.power_label = QLabel()
        self.power_label.setFixedWidth(POWER_LABEL_WIDTH_PX)
        self.power_label.setToolTip("Direction of a cylinder's power")
        layout.addWidget(self.power_label)

    def _emit_turn(self) -> None:
        """Tell of the turn chosen."""
        self.rotation_changed.emit(float(self.turn_box.currentData()))

    def show_lens(self, lens: PlacedLens) -> None:
        """Show a lens's turn, without emitting ``rotation_changed``."""
        index = self.turn_box.findData(lens.rotation_deg)
        if index >= 0 and index != self.turn_box.currentIndex():
            self.turn_box.blockSignals(True)
            self.turn_box.setCurrentIndex(index)
            self.turn_box.blockSignals(False)
        axis = power_axis(lens)
        self.power_label.setText(f"power in {axis}" if axis else "")
