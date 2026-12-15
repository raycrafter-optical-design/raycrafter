"""The settings of a scanning mirror part way along the path (#375), in a small popup.

The mirror's context bar has no room for them (it must fit a 1150 px window), so its "Scan"
button opens this: whether the mirror scans, its largest optical angle each way, its number of
angles and how far behind the face it turns, and, with two or more scanners, which
combinations of their angles are fields. The limits are those of ``raycrafter.core.scanners``.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QLabel, QWidget

from raycrafter.core.scanners import (
    DEFAULT_SCAN,
    MAX_ANGLE_COUNT,
    PIVOT_DEPTH_RANGE_MM,
    SCAN_ANGLE_RANGE_DEG,
)
from raycrafter.core.state import MirrorScan, ScanPattern
from raycrafter.gui.bar_controls import drop_down, number_box

ANGLE_BOX_WIDTH_PX = 74
COUNT_BOX_WIDTH_PX = 56
DEPTH_BOX_WIDTH_PX = 90
PATTERN_BOX_WIDTH_PX = 150
PATTERN_LABELS = {
    ScanPattern.LINES_AND_OUTLINE: "Lines and outline",
    ScanPattern.LINES_AND_CORNERS: "Lines and corners",
    ScanPattern.GRID: "Grid",
}


class ScanSettings(QFrame):
    """A popup with one mirror's scan and the design's scan pattern.

    Signals
    -------
    scan_changed(object)
        The user changed the scan: a ``MirrorScan``, or None to stop it.
    pattern_changed(str)
        The user chose another ``ScanPattern`` (its value).
    """

    scan_changed = pyqtSignal(object)
    pattern_changed = pyqtSignal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Popup)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        self.scan = DEFAULT_SCAN  # the scan the boxes show, also while the mirror stands still
        grid = QGridLayout(self)
        self.scanning_box = QCheckBox("Scans")
        self.scanning_box.setToolTip("A galvo turning in its plane of incidence")
        self.scanning_box.toggled.connect(self._scanning_toggled)
        grid.addWidget(self.scanning_box, 0, 0, 1, 2)

        self.angle_box = self._box(
            "max_angle_deg", SCAN_ANGLE_RANGE_DEG, "°", 1, ANGLE_BOX_WIDTH_PX, "Optical angle"
        )
        self.count_box = self._box(
            "angle_count", (1, MAX_ANGLE_COUNT), "", 0, COUNT_BOX_WIDTH_PX, "Angles in the scan"
        )
        self.depth_box = self._box(
            "pivot_depth_mm",
            PIVOT_DEPTH_RANGE_MM,
            " mm",
            2,
            DEPTH_BOX_WIDTH_PX,
            "Pivot behind face",
        )
        for row, (label, box) in enumerate(
            (("± =", self.angle_box), ("angles =", self.count_box), ("pivot =", self.depth_box)),
            start=1,
        ):
            grid.addWidget(QLabel(label), row, 0)
            grid.addWidget(box, row, 1)

        self.pattern_box = drop_down(PATTERN_BOX_WIDTH_PX)
        for pattern, text in PATTERN_LABELS.items():
            self.pattern_box.addItem(text, pattern)
        self.pattern_box.setToolTip("Scan points of two or more mirrors")
        self.pattern_box.activated.connect(
            lambda _row: self.pattern_changed.emit(str(self.pattern_box.currentData()))
        )
        self.pattern_label = QLabel("pattern =")
        grid.addWidget(self.pattern_label, 4, 0)
        grid.addWidget(self.pattern_box, 4, 1)

    def _box(
        self,
        key: str,
        limits: tuple[float, float],
        suffix: str,
        decimals: int,
        width_px: int,
        tooltip: str,
    ) -> QDoubleSpinBox:
        """A box for one value of the scan, which reports its changes."""
        box = number_box(width_px, limits, decimals, suffix)
        box.setToolTip(tooltip)
        box.valueChanged.connect(lambda value, key=key: self._value_changed(key, value))
        return box

    def _value_changed(self, key: str, value: float) -> None:
        """A box changed: the mirror scans with the new value."""
        values = {
            "max_angle_deg": self.scan.max_angle_deg,
            "angle_count": self.scan.angle_count,
            "pivot_depth_mm": self.scan.pivot_depth_mm,
            key: int(round(value)) if key == "angle_count" else float(value),
        }
        self.scan_changed.emit(MirrorScan(**values))  # type: ignore[arg-type]

    def _scanning_toggled(self, scanning: bool) -> None:
        """The "Scans" box: scan with the values shown, or stand still."""
        self.scan_changed.emit(self.scan if scanning else None)

    def show_scan(self, scan: MirrorScan | None, pattern: ScanPattern, scanner_count: int) -> None:
        """Show a mirror's scan (None: it stands still) and the design's pattern, without
        emitting signals. The pattern applies only with two or more scanners."""
        if scan is not None:
            self.scan = scan
        widgets = (self.scanning_box, self.angle_box, self.count_box, self.depth_box)
        for widget in (*widgets, self.pattern_box):
            widget.blockSignals(True)
        self.scanning_box.setChecked(scan is not None)
        self.angle_box.setValue(self.scan.max_angle_deg)
        self.count_box.setValue(self.scan.angle_count)
        self.depth_box.setValue(self.scan.pivot_depth_mm)
        self.pattern_box.setCurrentIndex(self.pattern_box.findData(pattern))
        for widget in (*widgets, self.pattern_box):
            widget.blockSignals(False)
        for box in (self.angle_box, self.count_box, self.depth_box):
            box.setEnabled(scan is not None)
        several = scanner_count >= 2
        self.pattern_box.setEnabled(several)
        self.pattern_label.setEnabled(several)
