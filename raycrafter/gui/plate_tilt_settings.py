"""The context bar's control for tilting a flat plate (#425): a window, filter or dichroic.

How far it is tilted, and about which axis: x leans it up or down in the side view, y towards
or away from the viewer. The rules are those of ``raycrafter.core.plate_tilt``; a refused value
is explained by the tool actions, which then show the plate as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLabel, QWidget

from raycrafter.core.plate_tilt import MAX_PLATE_TILT_DEG, TILT_AXES
from raycrafter.core.state import PlacedLens
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row

TILT_BOX_WIDTH_PX = 76  # holds "-60.0°", with room for Linux's wider serif
AXIS_BOX_WIDTH_PX = 52  # holds "x" or "y" and the drop-down's arrow


class PlateTiltSettings(QWidget):
    """How far a flat plate is tilted, and about which axis.

    Parameters
    ----------
    title : str
        The word before the controls ("Plate"), or "" for none (on the window's page).

    Signals
    -------
    tilt_changed(float, str)
        The user changed the tilt: degrees, and the axis "x" or "y".
    """

    tilt_changed = pyqtSignal(float, str)

    def __init__(self, title: str = "") -> None:
        super().__init__()
        layout = page_row(self)
        if title:
            layout.addWidget(QLabel(title))
        limits = (-MAX_PLATE_TILT_DEG, MAX_PLATE_TILT_DEG)
        self.tilt_box = number_box(TILT_BOX_WIDTH_PX, limits, 1, "°")
        self.tilt_box.setToolTip("Tilt about the plate's centre")
        self.tilt_box.valueChanged.connect(self._emit_tilt)
        self.axis_box = drop_down(AXIS_BOX_WIDTH_PX)
        for axis in TILT_AXES:
            self.axis_box.addItem(axis, axis)
        self.axis_box.setToolTip("Axis of the tilt")
        self.axis_box.activated.connect(self._emit_tilt)
        layout.addWidget(group("tilt =", self.tilt_box, self.axis_box))

    def _emit_tilt(self) -> None:
        """Tell of the tilt chosen."""
        self.tilt_changed.emit(float(self.tilt_box.value()), str(self.axis_box.currentData()))

    def show_plate(self, lens: PlacedLens) -> None:
        """Show a plate's tilt, without emitting ``tilt_changed``. A straight plate keeps the
        axis last chosen."""
        if lens.tilt_y_deg != 0.0:
            axis, tilt_deg = "y", lens.tilt_y_deg
        elif lens.tilt_x_deg != 0.0:
            axis, tilt_deg = "x", lens.tilt_x_deg
        else:
            axis, tilt_deg = str(self.axis_box.currentData()), 0.0
        for widget in (self.tilt_box, self.axis_box):
            widget.blockSignals(True)
        self.tilt_box.setValue(tilt_deg)
        self.axis_box.setCurrentIndex(self.axis_box.findData(axis))
        for widget in (self.tilt_box, self.axis_box):
            widget.blockSignals(False)
