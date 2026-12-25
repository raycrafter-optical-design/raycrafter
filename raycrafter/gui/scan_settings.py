"""The scan's controls on the context bar (#375, #487): the scan's range and number of plotted
angles (``QuickScanBoxes``, on the mirror page and the scanner page) and, with two or more
scanners, the scan pattern (``PatternBox``, on the scanner page). The limits are those of
``raycrafter.core.scanners``.

Each keeps its room when it is hidden or greyed out, so that nothing else on the bar moves.
"""

from __future__ import annotations

from dataclasses import replace

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QWidget

from raycrafter.core.scanners import (
    DEFAULT_SCAN,
    MAX_ANGLE_COUNT,
    SCAN_ANGLE_RANGE_DEG,
)
from raycrafter.core.state import MirrorScan, ScanPattern
from raycrafter.gui.bar_controls import CONTROL_GAP_PX, drop_down, group, number_box, page_row
from raycrafter.gui.style import check_box

QUICK_ANGLE_BOX_WIDTH_PX = 50  # the bar's boxes are narrow: its mirror page is the widest
QUICK_COUNT_BOX_WIDTH_PX = 36
PATTERN_BOX_WIDTH_PX = 128  # holds "Lines and corners"
PATTERN_LABELS = {
    ScanPattern.LINES_AND_OUTLINE: "Lines and outline",
    ScanPattern.LINES_AND_CORNERS: "Lines and corners",
    ScanPattern.GRID: "Grid",
}


def _keep_room(widget: QWidget) -> None:
    """Fix a widget's size to its contents' and keep that room while it is hidden. A fixed size:
    a widget hidden before it was ever laid out would otherwise keep less room than it needs,
    and the controls after it would move when it appears."""
    widget.setFixedSize(widget.layout().sizeHint())
    policy = widget.sizePolicy()
    policy.setRetainSizeWhenHidden(True)
    widget.setSizePolicy(policy)


class QuickScanBoxes(QWidget):
    """The scan's range ("Scan ±") and number of plotted angles as two boxes.

    On the mirror page (``with_scans_box``) the first label is a check box, which makes the mirror
    scan or stand still, and the count is labelled "Angles": the page has no room for more. The
    boxes are greyed out while nothing scans.

    Signals
    -------
    scan_changed(object)
        The user changed the scan: a ``MirrorScan`` (the shown one with the new value), or with
        the check box None (stop) or the last scan shown.
    """

    scan_changed = pyqtSignal(object)

    def __init__(self, with_scans_box: bool = False) -> None:
        super().__init__()
        self.scan = DEFAULT_SCAN
        layout = page_row(self)
        layout.setSpacing(CONTROL_GAP_PX)  # close: the mirror page's bar has little room
        self.angle_box = number_box(QUICK_ANGLE_BOX_WIDTH_PX, SCAN_ANGLE_RANGE_DEG, 1, "°")
        self.angle_box.setToolTip("Scan range, optical, each side")
        self.count_box = number_box(QUICK_COUNT_BOX_WIDTH_PX, (1, MAX_ANGLE_COUNT), 0)
        self.count_box.setToolTip("Angles plotted in the scan")
        self.angle_box.valueChanged.connect(lambda value: self._changed("max_angle_deg", value))
        self.count_box.valueChanged.connect(lambda value: self._changed("angle_count", value))
        self.scans_box: QCheckBox | None = None
        if with_scans_box:
            self.scans_box = check_box("Scan \u00b1")
            self.scans_box.setToolTip("A galvo turning in its plane of incidence")
            self.scans_box.toggled.connect(
                lambda scanning: self.scan_changed.emit(self.scan if scanning else None)
            )
            layout.addWidget(group(self.scans_box, self.angle_box))
            layout.addWidget(group("Angles", self.count_box))
        else:
            layout.addWidget(group("Scan \u00b1", self.angle_box))
            layout.addWidget(group("Angles", self.count_box))
        _keep_room(self)

    def _changed(self, key: str, value: float) -> None:
        new_value = int(round(value)) if key == "angle_count" else float(value)
        self.scan_changed.emit(replace(self.scan, **{key: new_value}))  # type: ignore[arg-type]

    def show_scan(self, scan: MirrorScan | None) -> None:
        """Show a mirror's scan (None: it stands still, the boxes are off), without signals."""
        if scan is not None:
            self.scan = scan
        boxes = (self.angle_box, self.count_box)
        for box in boxes:
            box.blockSignals(True)
        self.angle_box.setValue(self.scan.max_angle_deg)
        self.count_box.setValue(self.scan.angle_count)
        for box in boxes:
            box.blockSignals(False)
            box.setEnabled(scan is not None)
        if self.scans_box is not None:
            self.scans_box.blockSignals(True)
            self.scans_box.setChecked(scan is not None)
            self.scans_box.blockSignals(False)


class PatternBox(QWidget):
    """Which combinations of two or more scanners' angles are fields (``ScanPattern``).

    Signals
    -------
    pattern_changed(str)
        The user chose another pattern (a ``ScanPattern`` value).
    """

    pattern_changed = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.pattern_box = drop_down(PATTERN_BOX_WIDTH_PX)
        for pattern, text in PATTERN_LABELS.items():
            self.pattern_box.addItem(text, pattern)
        self.pattern_box.setToolTip("Scan points of two or more scanners")
        self.pattern_box.activated.connect(
            lambda _row: self.pattern_changed.emit(str(self.pattern_box.currentData()))
        )
        layout.addWidget(group("Pattern", self.pattern_box))
        _keep_room(self)
        self.setVisible(False)

    def show_pattern(self, pattern: ScanPattern, scanner_count: int) -> None:
        """Show the design's pattern, without signals; shown only with two or more scanners."""
        self.pattern_box.blockSignals(True)
        self.pattern_box.setCurrentIndex(self.pattern_box.findData(pattern))
        self.pattern_box.blockSignals(False)
        self.setVisible(scanner_count >= 2)
