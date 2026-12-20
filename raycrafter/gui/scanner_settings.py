"""The context bar's controls for a catalogue scanner, being placed or selected (#451).

A drop-down of the parts (a galvo, a close-coupled pair or a resonant scanner, grouped by maker),
the rotation of the unit (0, 90, 180 or 270 degrees about the light that arrives) and the "Scan"
button, which opens the scan's popup (``scan_settings``) for the selected mirror. A placed
scanner's part cannot be changed (the drop-down shows it, disabled); the scan's pivot depth is
the part's too. The core's rules are in ``raycrafter.core.scanner_parts``.
"""

from __future__ import annotations

from PyQt6.QtCore import QPoint, pyqtSignal
from PyQt6.QtWidgets import QPushButton, QWidget

from raycrafter.core.scanner_parts import ROTATIONS_DEG
from raycrafter.core.state import MirrorScan, ScanPattern
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, page_row
from raycrafter.gui.scan_settings import FastAxisChoice, ScanSettings
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.scanners import ScannerEntry

PART_BOX_WIDTH_PX = 300  # holds "Novanta CRS 12 kHz (resonant)", with room for Linux's serif
ROTATION_BOX_WIDTH_PX = 76
SCAN_BUTTON_WIDTH_PX = 92  # holds "Scanning", so the text changes and nothing moves


def part_text(entry: ScannerEntry) -> str:
    """How the drop-down names a part: "Thorlabs GVS002 (pair, 5 mm beam)"."""
    maker = entry.maker.split(" (")[0]  # "Novanta (Cambridge Technology)" is Novanta
    kind = "pair" if entry.is_pair else entry.kind
    beam = "" if entry.max_beam_diameter_mm is None else f", {entry.max_beam_diameter_mm:g} mm beam"
    return f"{maker} {entry.part_number} ({kind}{beam})"


def parts_by_maker() -> list[ScannerEntry]:
    """The catalogue's parts, grouped by maker (makers in alphabetical order, each maker's parts
    in the catalogue's order)."""
    entries = list(scanner_catalogue.load_scanners().values())
    makers = sorted({entry.maker for entry in entries})
    return [entry for maker in makers for entry in entries if entry.maker == maker]


class ScannerSettings(QWidget):
    """The settings of a catalogue scanner: its part, rotation and scan.

    Signals
    -------
    part_changed(str)
        The user chose another part (its part number); only while a scanner is being placed.
    rotation_changed(float)
        The user chose another rotation (degrees).
    scan_changed(object)
        The user changed the scan of the selected mirror: a ``MirrorScan``, or None.
    pattern_changed(str)
        The user chose another scan pattern for two or more scanners (a ``ScanPattern`` value).
    fast_changed(object)
        The user chose the design's fast axis: an element index, or None for automatic.
    """

    part_changed = pyqtSignal(str)
    rotation_changed = pyqtSignal(float)
    scan_changed = pyqtSignal(object)
    pattern_changed = pyqtSignal(str)
    fast_changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        self.part_box = drop_down(PART_BOX_WIDTH_PX)
        for entry in parts_by_maker():
            self.part_box.addItem(part_text(entry), entry.part_number)
        self.part_box.setToolTip("Scanner part")
        self.part_box.activated.connect(
            lambda _row: self.part_changed.emit(str(self.part_box.currentData()))
        )
        layout.addWidget(group("Scanner", self.part_box))

        self.rotation_box = drop_down(ROTATION_BOX_WIDTH_PX)
        for rotation_deg in ROTATIONS_DEG:
            self.rotation_box.addItem(f"{rotation_deg:g}°", rotation_deg)
        self.rotation_box.setToolTip("Turn of the unit about the beam")
        self.rotation_box.activated.connect(
            lambda _row: self.rotation_changed.emit(float(self.rotation_box.currentData()))
        )
        layout.addWidget(group("turned", self.rotation_box))

        # The scan of the selected mirror: its settings are in a popup, as the bar has no room.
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

    def show_part(self, part_number: str, rotation_deg: float) -> None:
        """Show the scanner being placed, without emitting signals: the Scan button waits for
        a mirror on the bench."""
        self._set_choices(part_number, rotation_deg, on_bench=False)
        self.scan_button.setText("Scan")
        self.scan_button.setEnabled(False)

    def show_scanner(
        self,
        part_number: str,
        rotation_deg: float,
        scan: MirrorScan | None,
        scan_pattern: ScanPattern,
        scanner_count: int,
        fast: FastAxisChoice | None,
    ) -> None:
        """Show a scanner on the bench (the part read-only) and the scan of its selected
        mirror, without emitting signals."""
        self._set_choices(part_number, rotation_deg, on_bench=True)
        self.scan_button.setEnabled(True)
        self.scan_button.setText("Scanning" if scan is not None else "Scan")
        self.scan_settings.show_scan(scan, scan_pattern, scanner_count, fast)

    def _set_choices(self, part_number: str, rotation_deg: float, on_bench: bool) -> None:
        """Show the part and the rotation (none for a rotation the unit cannot have)."""
        self.part_box.setEnabled(not on_bench)
        for box, value in ((self.part_box, part_number), (self.rotation_box, rotation_deg)):
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(value))
            box.blockSignals(False)
