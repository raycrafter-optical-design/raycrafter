"""The context bar's controls for a catalogue scanner, being placed or selected (#451, #487).

The part is chosen in the scanner drawer (``scanner_browser``); the bar names it, in bold where
other pages have their title (read-only), and has "Orientation": the direction the light goes
after the unit (+x, +y, -x or -y, which is the unit turned by 0, 90, 180 or 270 degrees, the
first mirror's ``turn_deg``; not for a close-coupled pair, which is not turned), the
scan's range and number of plotted angles (``scan_settings.QuickScanBoxes``), how the beam fills
the first scanner (``scanner_fill``) and, with two or more scanners, the scan pattern. A
catalogue part's pivot is the part's, so no pivot depth is shown. The core's rules are in
``raycrafter.core.scanner_parts``.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.element_drawing import TURN_DIRECTIONS, mirror_turn_text
from raycrafter.core.scanners import BeamFill
from raycrafter.core.state import MirrorScan, ScanPattern
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, page_row
from raycrafter.gui.scan_settings import PatternBox, QuickScanBoxes
from raycrafter.gui.scanner_fill import ScannerFillControls

PART_LABEL_MAX_WIDTH_PX = 150  # holds "GVS002 mirror 2 alone" in bold, with room for Linux's serif
PART_LABEL_PAD_PX = 8  # beyond the name, so that the next label does not touch it
ROTATION_BOX_WIDTH_PX = 64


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
    fill_changed(float)
        The user typed another beam fill (the beam's width over the scanner's: 1 is as wide).
    """

    rotation_changed = pyqtSignal(float)
    scan_changed = pyqtSignal(object)
    pattern_changed = pyqtSignal(str)
    fill_changed = pyqtSignal(float)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        # The name, in bold, where a page's title is (the "Mirror" of the mirror page)
        self.part_label = QLabel()
        font = self.part_label.font()
        font.setBold(True)
        self.part_label.setFont(font)
        self.part_label.setFixedHeight(BOX_HEIGHT_PX)
        self.part_label.setAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.part_label.setToolTip("Scanner (chosen in the drawer)")
        layout.addWidget(self.part_label)

        self.rotation_box = drop_down(ROTATION_BOX_WIDTH_PX)
        # The order the fold mirrors use: +y, -y, +x, -x (not interleaving x and y).
        for rotation_deg, _name in TURN_DIRECTIONS:
            self.rotation_box.addItem(mirror_turn_text(rotation_deg), rotation_deg)
        self.rotation_box.setToolTip("Direction the light goes after the scanner")
        self.rotation_box.activated.connect(
            lambda _row: self.rotation_changed.emit(float(self.rotation_box.currentData()))
        )
        # Hidden for a close-coupled pair, which keeps its room
        self.rotation_group = group("Orientation", self.rotation_box)
        policy = self.rotation_group.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.rotation_group.setSizePolicy(policy)
        layout.addWidget(self.rotation_group)

        self.quick_scan = QuickScanBoxes()
        self.quick_scan.scan_changed.connect(self.scan_changed)
        self.quick_scan.show_scan(None)  # off until a scanner is selected
        layout.addWidget(self.quick_scan)
        self.beam_fill = ScannerFillControls()
        self.beam_fill.fill_changed.connect(self.fill_changed)
        layout.addWidget(self.beam_fill)
        self.pattern = PatternBox()
        self.pattern.pattern_changed.connect(self.pattern_changed)
        layout.addWidget(self.pattern)
        layout.addStretch(1)

    def show_part(self, part_name: str, rotation_deg: float, is_pair: bool = False) -> None:
        """Show the scanner being placed (``is_pair``: a whole close-coupled pair), without
        emitting signals: the scan's controls wait for a mirror on the bench."""
        self._set_choices(part_name, rotation_deg, is_pair)
        self.quick_scan.show_scan(None)
        self.beam_fill.show_fill(None)
        self.pattern.setVisible(False)

    def show_scanner(
        self,
        part_name: str,
        rotation_deg: float,
        scan: MirrorScan | None,
        scan_pattern: ScanPattern,
        scanner_count: int,
        is_pair: bool = False,
        beam_fill: BeamFill | None = None,
    ) -> None:
        """Show a scanner on the bench (``part_name``: its mirror's name; ``is_pair``: both of
        a close-coupled pair's mirrors are still one assembly), the scan of its selected
        mirror and how the beam fills the first scanner (None: it is not shaped by it), without
        emitting signals."""
        self._set_choices(part_name, rotation_deg, is_pair)
        self.quick_scan.show_scan(scan)
        self.beam_fill.show_fill(beam_fill)
        self.pattern.show_pattern(scan_pattern, scanner_count)

    def _set_choices(self, part_name: str, rotation_deg: float, is_pair: bool) -> None:
        """Show the part's name and the rotation (not for a pair)."""
        self.part_label.setText(part_name)
        # As wide as the name (no wide gap after a short one), up to the longest's room.
        name_px = self.part_label.fontMetrics().horizontalAdvance(part_name) + PART_LABEL_PAD_PX
        self.part_label.setFixedWidth(min(name_px, PART_LABEL_MAX_WIDTH_PX))
        self.rotation_group.setVisible(not is_pair)
        self.rotation_box.blockSignals(True)
        self.rotation_box.setCurrentIndex(self.rotation_box.findData(rotation_deg))
        self.rotation_box.blockSignals(False)
