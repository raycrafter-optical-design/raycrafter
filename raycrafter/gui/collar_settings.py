"""The context bar's controls for a microscope objective's correction collar.

The thickness of cover glass at its mark, the gap inside the objective that is, and a button that finds the
best setting for the glass and water on the bench. The rules are those of
``raycrafter.core.correction_collar``; ``gui.collar_actions`` acts on the changes.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QToolButton, QWidget

from raycrafter.core.correction_collar import collar_gap_mm, cover_glass_mm
from raycrafter.core.state import PlacedLens
from raycrafter.gui.aperture_settings import show_value
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, group, number_box, page_row
from raycrafter.lenscatalog import cousa

GLASS_BOX_WIDTH_PX = 84  # holds "-0.32 mm"
GAP_BOX_WIDTH_PX = 92  # holds "5.622 mm"
GLASS_STEP_MM = 0.05
GAP_STEP_MM = 0.01


class CollarSettings(QWidget):
    """The settings of one correction collar.

    Signals
    -------
    cover_glass_changed(float)
        The user turned the collar to a mark (mm of cover glass).
    gap_changed(float)
        The user gave the gap (mm).
    best_wanted
        The user asked for the best setting for the bench.
    """

    cover_glass_changed = pyqtSignal(float)
    gap_changed = pyqtSignal(float)
    best_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.glass_box = number_box(GLASS_BOX_WIDTH_PX, cousa.COVER_GLASS_RANGE_MM, 2, " mm")
        self.glass_box.setSingleStep(GLASS_STEP_MM)
        self.glass_box.setToolTip(
            "Correction collar: thickness of the cover glass,\n"
            f"with {cousa.WATER_BEHIND_GLASS_MM:g} mm of water behind it, at "
            f"{cousa.DESIGN_WAVELENGTH_NM:g} nm"
        )
        self.glass_box.valueChanged.connect(self.cover_glass_changed.emit)
        layout.addWidget(group("Collar: cover glass", self.glass_box))

        self.gap_box = number_box(GAP_BOX_WIDTH_PX, cousa.COLLAR_RANGE_MM, 3, " mm")
        self.gap_box.setSingleStep(GAP_STEP_MM)
        self.gap_box.setToolTip("Gap between the lenses that the collar changes")
        self.gap_box.valueChanged.connect(self.gap_changed.emit)
        layout.addWidget(group("gap", self.gap_box))

        self.best_button = QToolButton()
        self.best_button.setText("Set for this bench")
        self.best_button.setFixedHeight(BOX_HEIGHT_PX)
        self.best_button.setToolTip(
            "Best setting for the glass and water on the bench,\n"
            "at the selected field's wavelength; then focuses again"
        )
        self.best_button.clicked.connect(lambda _checked: self.best_wanted.emit())
        layout.addWidget(self.best_button)

    def show_collar(self, lens: PlacedLens) -> None:
        """Show an objective's setting, without emitting a signal. A gap past the engraved marks
        shows as less than 0 or more than 1 mm of glass."""
        glass_mm = cover_glass_mm(lens)
        low, high = cousa.COVER_GLASS_RANGE_MM
        blocked = self.glass_box.blockSignals(True)
        self.glass_box.setRange(min(low, glass_mm), max(high, glass_mm))
        self.glass_box.blockSignals(blocked)
        show_value(self.glass_box, glass_mm)
        show_value(self.gap_box, collar_gap_mm(lens))
