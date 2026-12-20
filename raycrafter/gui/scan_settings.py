"""The settings of a scanning mirror part way along the path (#375), in a small popup.

The mirror's context bar has no room for them (it must fit a 1150 px window), so its "Scan"
button opens this: whether the mirror scans, its largest optical angle each way, its number of
angles and how far behind the face it turns (fixed for a catalogue scanner, which has its
own), and, with two or more scanners, which combinations of their angles are fields and which
scanner is the design's fast axis (the one a sweep turns, #451). The limits are those of
``raycrafter.core.scanners``.
"""

from __future__ import annotations

from dataclasses import dataclass, replace

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QFrame, QGridLayout, QLabel, QWidget

from raycrafter.core import scanners
from raycrafter.core.scanners import (
    DEFAULT_SCAN,
    MAX_ANGLE_COUNT,
    PIVOT_DEPTH_RANGE_MM,
    SCAN_ANGLE_RANGE_DEG,
)
from raycrafter.core.state import MirrorScan, OpticalState, ScanPattern
from raycrafter.gui.bar_controls import CONTROL_GAP_PX, drop_down, group, number_box, page_row

ANGLE_BOX_WIDTH_PX = 74
COUNT_BOX_WIDTH_PX = 56
QUICK_ANGLE_BOX_WIDTH_PX = 54  # the bar's boxes are narrower: its mirror page is the widest
QUICK_COUNT_BOX_WIDTH_PX = 38
DEPTH_BOX_WIDTH_PX = 90
PATTERN_BOX_WIDTH_PX = 150
AUTOMATIC_DATA = -1  # the fast-axis drop-down's data for "Automatic"
FAST_BOX_WIDTH_PX = 190  # holds "Automatic (Thorlabs GVS002 fast)" in the serif
PATTERN_LABELS = {
    ScanPattern.LINES_AND_OUTLINE: "Lines and outline",
    ScanPattern.LINES_AND_CORNERS: "Lines and corners",
    ScanPattern.GRID: "Grid",
}


@dataclass(frozen=True)
class FastAxisChoice:
    """What the "Fast axis" drop-down shows: the automatic choice's name, the scanning mirrors'
    names with their element indices (in beam order), and the chosen element's index (None:
    automatic)."""

    automatic_name: str
    mirrors: tuple[tuple[str, int], ...]
    chosen_index: int | None


def fast_axis_choice(state: OpticalState) -> FastAxisChoice:
    """The fast-axis choices of a design (empty ``mirrors`` without scanners)."""
    scanning = scanners.scanning_mirrors(state)
    if not scanning:
        return FastAxisChoice("", (), None)
    positions = {id(element): index for index, element in enumerate(state.elements)}
    mirrors = tuple((mirror.name, positions[id(mirror)]) for mirror in scanning)
    chosen = None
    if state.fast_scanner_id is not None:
        chosen = next(
            (
                position
                for mirror, (_name, position) in zip(scanning, mirrors, strict=True)
                if mirror.element_id == state.fast_scanner_id
            ),
            None,
        )
    automatic = mirrors[scanners.automatic_fast_number(state)][0]
    return FastAxisChoice(automatic, mirrors, chosen)


class QuickScanBoxes(QWidget):
    """The scan's range and number of angles as two boxes in the context bar, so that the
    usual changes need no popup (#487). The popup keeps the rest of the scan.

    The boxes keep their room when the mirror does not scan (the whole widget is hidden or
    disabled by its page, never taken out of the row).

    Signals
    -------
    scan_changed(object)
        The user changed the scan: a ``MirrorScan`` (the shown one with the new value).
    """

    scan_changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        self.scan = DEFAULT_SCAN
        layout = page_row(self)
        layout.setSpacing(CONTROL_GAP_PX)  # close: the mirror page's bar has little room
        self.angle_box = number_box(QUICK_ANGLE_BOX_WIDTH_PX, SCAN_ANGLE_RANGE_DEG, 1, "°")
        self.angle_box.setToolTip("Scan range, optical, each side")
        self.count_box = number_box(QUICK_COUNT_BOX_WIDTH_PX, (1, MAX_ANGLE_COUNT), 0)
        self.count_box.setToolTip("Angles in the scan")
        self.angle_box.valueChanged.connect(lambda value: self._changed("max_angle_deg", value))
        self.count_box.valueChanged.connect(lambda value: self._changed("angle_count", value))
        layout.addWidget(group("\u00b1", self.angle_box))
        layout.addWidget(group("n", self.count_box))
        # A fixed size: a widget hidden before it was ever laid out would otherwise keep less
        # room than it needs, and the controls after it would move when it appears.
        self.setFixedSize(layout.sizeHint())
        policy = self.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.setSizePolicy(policy)

    def _changed(self, key: str, value: float) -> None:
        new_value = int(round(value)) if key == "angle_count" else float(value)
        self.scan_changed.emit(replace(self.scan, **{key: new_value}))  # type: ignore[arg-type]

    def show_scan(self, scan: MirrorScan | None) -> None:
        """Show a mirror's scan (None: it stands still, the boxes are off), without signals."""
        if scan is not None:
            self.scan = scan
        for box in (self.angle_box, self.count_box):
            box.blockSignals(True)
        self.angle_box.setValue(self.scan.max_angle_deg)
        self.count_box.setValue(self.scan.angle_count)
        for box in (self.angle_box, self.count_box):
            box.blockSignals(False)
            box.setEnabled(scan is not None)


class ScanSettings(QFrame):
    """A popup with one mirror's scan and the design's scan pattern.

    Signals
    -------
    scan_changed(object)
        The user changed the scan: a ``MirrorScan``, or None to stop it.
    pattern_changed(str)
        The user chose another ``ScanPattern`` (its value).
    fast_changed(object)
        The user chose the design's fast axis: an element index, or None for automatic.
    """

    scan_changed = pyqtSignal(object)
    pattern_changed = pyqtSignal(str)
    fast_changed = pyqtSignal(object)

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

        # Shown with two or more scanners; it keeps its room, so that nothing moves.
        self.fast_box = drop_down(FAST_BOX_WIDTH_PX)
        self.fast_box.setToolTip("Scanner the sweeps turn")
        self.fast_box.activated.connect(
            lambda _row: self.fast_changed.emit(
                None
                if self.fast_box.currentData() == AUTOMATIC_DATA
                else self.fast_box.currentData()
            )
        )
        self.fast_label = QLabel("fast axis =")
        for widget in (self.fast_label, self.fast_box):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            widget.setSizePolicy(policy)
            widget.setVisible(False)
        grid.addWidget(self.fast_label, 5, 0)
        grid.addWidget(self.fast_box, 5, 1)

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
        new_value = int(round(value)) if key == "angle_count" else float(value)
        # replace keeps the catalogue part (#451)
        self.scan_changed.emit(replace(self.scan, **{key: new_value}))  # type: ignore[arg-type]

    def _scanning_toggled(self, scanning: bool) -> None:
        """The "Scans" box: scan with the values shown, or stand still."""
        self.scan_changed.emit(self.scan if scanning else None)

    def show_scan(
        self,
        scan: MirrorScan | None,
        pattern: ScanPattern,
        scanner_count: int,
        fast: FastAxisChoice | None = None,
    ) -> None:
        """Show a mirror's scan (None: it stands still), the design's pattern and its fast axis
        (``fast``), without emitting signals. The pattern and the fast axis apply only with two
        or more scanners; a catalogue scanner's pivot depth is the part's, not to be changed."""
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
        self.depth_box.setEnabled(scan is not None and self.scan.part is None)
        several = scanner_count >= 2
        self.pattern_box.setEnabled(several)
        self.pattern_label.setEnabled(several)
        self._show_fast_axis(fast if scanner_count >= 2 else None)

    def _show_fast_axis(self, fast: FastAxisChoice | None) -> None:
        """Fill the fast-axis drop-down and show it (None: hide it, keeping its room)."""
        for widget in (self.fast_label, self.fast_box):
            widget.setVisible(fast is not None)
        if fast is None:
            return
        self.fast_box.blockSignals(True)
        self.fast_box.clear()
        self.fast_box.addItem(f"Automatic ({fast.automatic_name})", AUTOMATIC_DATA)
        for name, index in fast.mirrors:
            self.fast_box.addItem(name, index)
        chosen = AUTOMATIC_DATA if fast.chosen_index is None else fast.chosen_index
        self.fast_box.setCurrentIndex(self.fast_box.findData(chosen))
        self.fast_box.blockSignals(False)
