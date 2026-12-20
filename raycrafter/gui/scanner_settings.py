"""The context bar's controls for a catalogue scanner, being placed or selected (#451, #487).

The part is chosen in the scanner drawer (``scanner_browser``); the bar names it (read-only),
and has the rotation of the unit (0, 90, 180 or 270 degrees about the light that arrives), the
scan's range and number of angles (``scan_settings.QuickScanBoxes``) and the "Scan" button,
which opens the scan's popup (``scan_settings``) for the rest of the selected mirror's scan.
The scan's pivot depth is the part's. The core's rules are in ``raycrafter.core.scanner_parts``.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, pyqtSignal
from PyQt6.QtWidgets import QLabel, QPushButton, QWidget

from raycrafter.core.scanner_parts import ROTATIONS_DEG
from raycrafter.core.state import MirrorScan, ScanPattern
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, RIGHT_ALIGNED, drop_down, group, page_row
from raycrafter.gui.scan_settings import FastAxisChoice, QuickScanBoxes, ScanSettings

PART_LABEL_WIDTH_PX = 190  # holds "GVS002 mirror 2 alone", with room for Linux's serif
ROTATION_BOX_WIDTH_PX = 76
SCAN_BUTTON_WIDTH_PX = 80  # holds "Scanning", so the text changes and nothing moves


class ScannerSettings(QWidget):
    """The settings of a catalogue scanner: its rotation and scan.

    Signals
    -------
    rotation_changed(float)
        The user chose another rotation (degrees).
    scan_changed(object)
        The user changed the scan of the selected mirror: a ``MirrorScan``, or None.
    pattern_changed(str)
        The user chose another scan pattern for two or more scanners (a ``ScanPattern`` value).
    fast_changed(object)
        The user chose the design's fast axis: an element index, or None for automatic.
    """

    rotation_changed = pyqtSignal(float)
    scan_changed = pyqtSignal(object)
    pattern_changed = pyqtSignal(str)
    fast_changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        self.part_label = QLabel()
        self.part_label.setFixedSize(PART_LABEL_WIDTH_PX, BOX_HEIGHT_PX)
        self.part_label.setAlignment(RIGHT_ALIGNED)
        self.part_label.setToolTip("Scanner (chosen in the drawer)")
        layout.addWidget(group("Scanner", self.part_label))

        self.rotation_box = drop_down(ROTATION_BOX_WIDTH_PX)
        for rotation_deg in ROTATIONS_DEG:
            self.rotation_box.addItem(f"{rotation_deg:g}°", rotation_deg)
        self.rotation_box.setToolTip("Turn of the unit about the beam")
        self.rotation_box.activated.connect(
            lambda _row: self.rotation_changed.emit(float(self.rotation_box.currentData()))
        )
        layout.addWidget(group("turned", self.rotation_box))

        # The scan of the selected mirror: the usual two settings here, the rest in a popup.
        self.quick_scan = QuickScanBoxes()
        self.quick_scan.scan_changed.connect(self.scan_changed)
        self.quick_scan.show_scan(None)  # off until a scanner is selected
        layout.addWidget(self.quick_scan)
        self.scan_button = QPushButton("Scan")
        self.scan_button.setFixedSize(SCAN_BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        self.scan_button.setToolTip("Scanning mirror settings")
        self.scan_settings = ScanSettings(self)
        self.scan_settings.scan_changed.connect(self.scan_changed)
        self.scan_settings.pattern_changed.connect(self.pattern_changed)
        self.scan_settings.fast_changed.connect(self.fast_changed)
        self.scan_button.clicked.connect(self._open_scan_settings)
        layout.addWidget(self.scan_button)
        layout.addStretch(1)

    def _open_scan_settings(self) -> None:
        """Open the scan's popup under the "Scan" button."""
        corner = self.scan_button.mapToGlobal(QPoint(0, self.scan_button.height()))
        self.scan_settings.move(corner)
        self.scan_settings.show()

    def show_part(self, part_name: str, rotation_deg: float) -> None:
        """Show the scanner being placed, without emitting signals: the scan's controls wait
        for a mirror on the bench."""
        self._set_choices(part_name, rotation_deg)
        self.quick_scan.show_scan(None)
        self.scan_button.setText("Scan")
        self.scan_button.setEnabled(False)

    def show_scanner(
        self,
        part_name: str,
        rotation_deg: float,
        scan: MirrorScan | None,
        scan_pattern: ScanPattern,
        scanner_count: int,
        fast: FastAxisChoice | None,
    ) -> None:
        """Show a scanner on the bench (``part_name``: its mirror's name) and the scan of its
        selected mirror, without emitting signals."""
        self._set_choices(part_name, rotation_deg)
        self.quick_scan.show_scan(scan)
        self.scan_button.setEnabled(True)
        self.scan_button.setText("Scanning" if scan is not None else "Scan")
        self.scan_settings.show_scan(scan, scan_pattern, scanner_count, fast)

    def _set_choices(self, part_name: str, rotation_deg: float) -> None:
        """Show the part's name and the rotation."""
        self.part_label.setText(part_name)
        self.rotation_box.blockSignals(True)
        self.rotation_box.setCurrentIndex(self.rotation_box.findData(rotation_deg))
        self.rotation_box.blockSignals(False)
