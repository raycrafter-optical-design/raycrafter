"""The Fields panel's row for how the light starts: unpolarised, linear at an angle, or circular
(#592). One setting for every field (``OpticalState.source_polarisation``)."""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from raycrafter.core.state import PolarisationKind, SourcePolarisation
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

KINDS = (
    (PolarisationKind.UNPOLARISED, "Unpolarised", "Half of the light along any direction"),
    (PolarisationKind.LINEAR, "Linear", "Along one direction, at the angle beside it"),
    (
        PolarisationKind.RIGHT_CIRCULAR,
        "Right circular",
        "Turns clockwise, for an eye that the light comes to",
    ),
    (
        PolarisationKind.LEFT_CIRCULAR,
        "Left circular",
        "Turns anticlockwise, for an eye that the light comes to",
    ),
)
ANGLE_STEP_DEG = 5.0
ANGLE_BOX_EXTRA_PX = 38  # its arrows and border


class SourcePolarisationRow(QWidget):
    """A drop-down of the kinds of light, and the angle of linear light.

    Signals
    -------
    changed(str, object)
        The user chose a kind (a ``PolarisationKind``), with the angle in degrees for linear light and
        None for the others.
    """

    changed = pyqtSignal(str, object)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        self.kind_box = CurrentFirstComboBox()
        for row, (kind, text, tip) in enumerate(KINDS):
            self.kind_box.addItem(text, kind)
            self.kind_box.setItemData(row, tip, Qt.ItemDataRole.ToolTipRole)
        self.kind_box.setToolTip("Polarisation of the light, for every field")
        self.kind_box.activated.connect(lambda _row: self._report())
        self.angle_box = QDoubleSpinBox()
        self.angle_box.setRange(0.0, 180.0)
        self.angle_box.setWrapping(True)  # light along 180 is light along 0
        self.angle_box.setDecimals(1)
        self.angle_box.setSingleStep(ANGLE_STEP_DEG)
        self.angle_box.setSuffix("°")
        self.angle_box.setValue(SourcePolarisation().angle_deg)
        self.angle_box.setKeyboardTracking(False)  # wait for the whole number
        self.angle_box.setToolTip(
            "Direction of the light's field: 90° is up in the side view, 0° away from you"
        )
        leave_undo_keys_to_window(self.angle_box)
        self.angle_box.valueChanged.connect(lambda _value: self._report())
        self.angle_box.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        widest_px = self.angle_box.fontMetrics().horizontalAdvance("180.0°")
        self.angle_box.setFixedWidth(widest_px + ANGLE_BOX_EXTRA_PX)
        # Its room stays while it is hidden, so that nothing else moves
        policy = self.angle_box.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.angle_box.setSizePolicy(policy)
        layout.addWidget(QLabel("Polarisation"))
        layout.addWidget(self.kind_box)
        layout.addWidget(self.angle_box)
        layout.addStretch(1)

    def _report(self) -> None:
        kind = self.kind_box.currentData()
        self.changed.emit(kind, self.angle_box.value() if kind == PolarisationKind.LINEAR else None)

    def show_source(self, source: SourcePolarisation) -> None:
        """Show a design's light, without emitting ``changed``."""
        linear = source.kind == PolarisationKind.LINEAR
        for box in (self.kind_box, self.angle_box):
            box.blockSignals(True)
        self.kind_box.setCurrentIndex(self.kind_box.findData(source.kind))
        if linear:
            self.angle_box.setValue(source.angle_deg)
        for box in (self.kind_box, self.angle_box):
            box.blockSignals(False)
        self.angle_box.setVisible(linear)
