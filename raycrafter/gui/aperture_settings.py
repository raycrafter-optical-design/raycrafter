"""The context bar's controls for a selected aperture: its shape and its size (#23).

A round aperture has a diameter (``ApertureSlider``: closed at the left, open at the right), a
rectangular one a width and a height. The two take turns in one slot as wide as the wider, so
changing the shape moves nothing else. The rules are those of ``raycrafter.core.apertures``; a
refused change is explained by the tool actions, which then show the aperture as it is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QLabel, QStackedWidget, QWidget

from raycrafter.core.state import PlacedAperture
from raycrafter.gui.aperture_slider import ApertureSlider
from raycrafter.gui.bar_controls import (
    BOX_HEIGHT_PX,
    RIGHT_ALIGNED,
    drop_down,
    group,
    number_box,
    page_row,
)

SHAPE_BOX_WIDTH_PX = 106  # holds "Rectangular"
SIDE_BOX_WIDTH_PX = 98  # holds "1000.00 mm"
SIDE_RANGE_MM = (0.01, 9999.99)
ROUND, RECTANGLE = "round", "rectangle"  # the drop-down's data
SHAPE_LABELS = {ROUND: "Round", RECTANGLE: "Rectangular"}
SHAPE_PAGES = {ROUND: 0, RECTANGLE: 1}  # the page of each shape's boxes in the size slot


class ApertureSettings(QWidget):
    """The shape and size of one aperture.

    Signals
    -------
    diameter_changed(object)
        The user set a diameter in mm (also by choosing "Round"), or opened the aperture (None).
    rectangle_changed(float, float)
        The user set a width and height in mm (also by choosing "Rectangular").
    """

    diameter_changed = pyqtSignal(object)
    rectangle_changed = pyqtSignal(float, float)

    def __init__(self) -> None:
        super().__init__()
        self._square_side_mm = 0.0  # what choosing "Rectangular" makes of the aperture shown
        layout = page_row(self)
        layout.addWidget(QLabel("Aperture"))
        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        for shape, text in SHAPE_LABELS.items():
            self.shape_box.addItem(text, shape)
        self.shape_box.setToolTip("Shape of the aperture")
        self.shape_box.activated.connect(self._on_shape_chosen)
        layout.addWidget(self.shape_box)

        self.size_slot = QStackedWidget()
        round_page, rectangle_page = QWidget(), QWidget()
        round_row, rectangle_row = page_row(round_page), page_row(rectangle_page)
        self.size_slot.addWidget(round_page)
        self.size_slot.addWidget(rectangle_page)
        layout.addWidget(self.size_slot)

        self.slider = ApertureSlider()
        self.slider.box.setFixedHeight(BOX_HEIGHT_PX)
        self.slider.box.setAlignment(RIGHT_ALIGNED)
        self.slider.diameter_changed.connect(self.diameter_changed.emit)
        diameter_label = QLabel("\u2300 =")  # the diameter sign
        diameter_label.setObjectName("diameterSign")
        round_row.addWidget(group(diameter_label, self.slider))
        round_row.addStretch(1)

        self.width_box = self._side_box("Width of the aperture, along x")
        self.height_box = self._side_box("Height of the aperture, along y")
        rectangle_row.addWidget(group("size =", self.width_box, "×", self.height_box))
        rectangle_row.addStretch(1)

    def _side_box(self, tooltip: str) -> QDoubleSpinBox:
        box = number_box(SIDE_BOX_WIDTH_PX, SIDE_RANGE_MM, 2, " mm")
        box.setToolTip(tooltip)
        box.valueChanged.connect(lambda _value: self._emit_rectangle())
        return box

    def _emit_rectangle(self) -> None:
        self.rectangle_changed.emit(self.width_box.value(), self.height_box.value())

    def _on_shape_chosen(self, _row: int) -> None:
        """A round aperture becomes the square as wide as it is (or, open or closed, as the light
        there); a rectangular one the circle inside it. The shape it already has changes nothing:
        the boxes of the other shape hold an old size."""
        if self.size_slot.currentIndex() == SHAPE_PAGES[self.shape_box.currentData()]:
            return
        if self.shape_box.currentData() == RECTANGLE:
            self.rectangle_changed.emit(self._square_side_mm, self._square_side_mm)
        else:
            self.diameter_changed.emit(min(self.width_box.value(), self.height_box.value()))

    def show_aperture(
        self, aperture: PlacedAperture, open_diameter_mm: float, no_size: bool = False
    ) -> None:
        """Show an aperture, without emitting a signal. ``open_diameter_mm`` is the slider's right
        end; for it and ``no_size`` see ``ApertureSlider.show_aperture``."""
        is_round = aperture.rectangle_mm is None
        self.shape_box.setCurrentIndex(self.shape_box.findData(ROUND if is_round else RECTANGLE))
        self.size_slot.setCurrentIndex(SHAPE_PAGES[ROUND if is_round else RECTANGLE])
        if aperture.rectangle_mm is not None:
            for box, side_mm in zip((self.width_box, self.height_box), aperture.rectangle_mm):
                show_value(box, side_mm)
            return
        self._square_side_mm = round(aperture.diameter_mm or open_diameter_mm, 2)
        self.slider.show_aperture(
            aperture.diameter_mm,
            open_diameter_mm,
            can_open=not aperture.is_stop,
            no_size=no_size,
        )


def show_value(box: QDoubleSpinBox, value: float) -> None:
    """Show a value in a box without emitting ``valueChanged``; a box being typed in is left
    alone when it already shows the value."""
    if box.value() != round(value, box.decimals()):
        box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(False)
