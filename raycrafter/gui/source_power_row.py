"""The Fields panel's row for the power of each beam, if the user gives it (#592): the light on the
detector is then given in mW too (``OpticalState.source_power_mw``)."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from raycrafter.core.source_power import LARGEST_POWER_MW
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

NOT_GIVEN = "not given"  # what the box says at 0
POWER_BOX_WIDTH_PX = 104


class SourcePowerRow(QWidget):
    """A box for the power in mW; 0 is "not given".

    Signals
    -------
    changed(object)
        The user gave a power (mW), or took it away (None).
    """

    changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.power_box = QDoubleSpinBox()
        self.power_box.setRange(0.0, LARGEST_POWER_MW)
        self.power_box.setDecimals(2)
        self.power_box.setStepType(QDoubleSpinBox.StepType.AdaptiveDecimalStepType)
        self.power_box.setSuffix(" mW")
        self.power_box.setSpecialValueText(NOT_GIVEN)
        self.power_box.setKeyboardTracking(False)  # wait for the whole number
        self.power_box.setToolTip("Power of each beam, for the mW on the detector. 0: not given")
        self.power_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.power_box.setFixedWidth(POWER_BOX_WIDTH_PX)
        leave_undo_keys_to_window(self.power_box)
        self.power_box.valueChanged.connect(lambda value: self.changed.emit(value or None))
        layout.addWidget(QLabel("Power"))
        layout.addWidget(self.power_box)
        layout.addStretch(1)

    def show_power(self, power_mw: float | None) -> None:
        """Show a design's power, without emitting ``changed``. A smaller one than the box has decimals
        for (from a script) is shown with more."""
        self.power_box.blockSignals(True)
        small = power_mw is not None and round(power_mw, 2) != power_mw
        self.power_box.setDecimals(6 if small else 2)
        self.power_box.setValue(power_mw or 0.0)
        self.power_box.blockSignals(False)
