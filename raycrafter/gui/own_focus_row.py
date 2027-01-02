"""The tick box "Ignore field curvature and tilt" over the plots of image quality (#646).

It shows and sets how the whole design is judged (``core.own_focus``): the "Quality" and "Quality 2D" tabs
each have one, and both, the tolerance analysis and the reports go by the one setting. Beside it
stands how far the foci spread along the axis where that is large, which the tick would otherwise
hide (``core.focal_bow``).
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QHBoxLayout, QLabel, QWidget

from raycrafter import palette
from raycrafter.core.focal_bow import FocalSheet
from raycrafter.core.own_focus import (
    IGNORE_CURVATURE,
    IGNORE_CURVATURE_TIP,
    ignores_field_curvature,
)
from raycrafter.core.state import OpticalState
from raycrafter.core.thin_lens_note import THIN_LENS_SHORT
from raycrafter.gui.style import check_box, notes_tooltip


class OwnFocusRow(QWidget):
    """The tick box and the warning beside it.

    Signals
    -------
    chosen(bool)
        The user ticked or unticked it.
    """

    chosen = pyqtSignal(bool)

    def __init__(self) -> None:
        super().__init__()
        self.box = check_box(IGNORE_CURVATURE)
        self.box.setToolTip(IGNORE_CURVATURE_TIP)
        self.box.clicked.connect(self.chosen.emit)  # not ``toggled``: ``show_design`` ticks it too
        self.warning = QLabel()
        self.warning.setStyleSheet(f"color: {palette.WARNING_TEXT};")
        row = QHBoxLayout(self)
        row.setContentsMargins(6, 0, 6, 0)
        row.addWidget(self.box)
        row.addStretch(1)
        row.addWidget(self.warning)

    def show_design(self, state: OpticalState) -> None:
        """Tick the box as the design is judged."""
        self.box.setChecked(ignores_field_curvature(state))

    def show_sheet(self, sheet: FocalSheet | None, thin_lens_note: str = "") -> None:
        """Say how far the foci spread, where that is large; or, as it matters more and there is
        room for one, that the last lens hides aberrations (``core.thin_lens_note``)."""
        large = sheet is not None and sheet.is_large
        text = f"Bow {sheet.at_sample_um:.0f} \u00b5m" if sheet and large else ""
        self.warning.setText(THIN_LENS_SHORT if thin_lens_note else text)
        notes = [thin_lens_note, sheet.text if sheet and large else ""]
        self.warning.setToolTip(notes_tooltip(note for note in notes if note))
