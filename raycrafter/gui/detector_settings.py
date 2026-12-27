"""The context bar's controls for a detector, selected or being placed: which one it is (a maker's,
or custom), its shape and size (fixed for a maker's), and acceptance NA and half-angle."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QPushButton, QWidget

from raycrafter.core.detector import (
    MAX_ACCEPTANCE_HALF_ANGLE_DEG,
    MAX_ACCEPTANCE_NA,
    MAX_DETECTOR_SIZE_MM,
)
from raycrafter.core.detector_parts import CUSTOM, detector_parts, short_depth_note
from raycrafter.core.state import Detector, DetectorShape
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row

SMALLEST_SIZE_MM = 0.01  # the smallest size the boxes take
PART_BOX_WIDTH_PX = 118  # holds "PMT5101/M", with room for Linux's wider serif
CUSTOM_LABEL = "Custom"
PART_TOOLTIP = "Which detector"
SHAPE_TOOLTIP = "Shape of the active area"
SHAPE_BOX_WIDTH_PX = 102
SIZE_BOX_WIDTH_PX = 110  # holds "1000.00 mm", with room for Linux's wider serif
NA_BOX_WIDTH_PX = 70  # holds "1.500", with the same room
HALF_ANGLE_BOX_WIDTH_PX = 70  # holds "90.0°"
ANY_ANGLE_TEXT = "any"  # the NA and half-angle boxes at 0: light at any angle
SHAPE_LABELS = {DetectorShape.ROUND: "Round", DetectorShape.RECTANGLE: "Rectangle"}


class DetectorSettings(QWidget):
    """A drop-down of the makers' detectors and "Custom", a shape drop-down, the boxes of that
    shape's sizes (all greyed for a maker's), the acceptance NA and half-angle ("any" at 0), and
    a Remove button.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: keyword arguments for ``OpticalModel.set_detector``.
    remove_requested
        The Remove button was pressed.
    """

    settings_changed = pyqtSignal(dict)
    remove_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)

        self.part_box = drop_down(PART_BOX_WIDTH_PX)
        self.part_box.setToolTip(PART_TOOLTIP)
        self.part_box.addItem(CUSTOM_LABEL, CUSTOM)
        for part_number in detector_parts():
            self.part_box.addItem(part_number, part_number)
        self.part_box.activated.connect(
            lambda row: self.settings_changed.emit({"part_number": self.part_box.itemData(row)})
        )
        layout.addWidget(group("Detector", self.part_box))

        # No label of its own: "Round" and "Rectangle" say what it is, and the page is a wide one
        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        self.shape_box.setToolTip(SHAPE_TOOLTIP)
        for shape, label in SHAPE_LABELS.items():
            self.shape_box.addItem(label, shape)
        self.shape_box.activated.connect(
            lambda row: self.settings_changed.emit({"shape": self.shape_box.itemData(row)})
        )
        layout.addWidget(group(self.shape_box))

        # Per size: its label and box in a group, and the shape that has it.
        self.size_boxes: dict[str, QDoubleSpinBox] = {}
        self.size_tooltips: dict[str, str] = {}
        self.size_groups: list[tuple[QWidget, DetectorShape]] = []
        for key, text, shape, tooltip in (
            ("diameter_mm", "\u2300 =", DetectorShape.ROUND, "Diameter of the active area"),
            ("width_mm", "x =", DetectorShape.RECTANGLE, "Width of the active area, along x"),
            (
                "height_mm",
                "y =",
                DetectorShape.RECTANGLE,
                "Height of the active area, along y: what the side view shows",
            ),
        ):
            box = number_box(SIZE_BOX_WIDTH_PX, (SMALLEST_SIZE_MM, MAX_DETECTOR_SIZE_MM), 2, " mm")
            box.setToolTip(tooltip)
            self.size_tooltips[key] = tooltip
            box.valueChanged.connect(
                lambda value, key=key: self.settings_changed.emit({key: value})
            )
            size_group = group(text, box)
            layout.addWidget(size_group)
            self.size_boxes[key] = box
            self.size_groups.append((size_group, shape))

        self.na_box = number_box(NA_BOX_WIDTH_PX, (0.0, MAX_ACCEPTANCE_NA), 3, "")
        self.na_box.setSingleStep(0.01)
        self.na_box.setSpecialValueText(ANY_ANGLE_TEXT)
        self.na_box.setToolTip("Acceptance NA (a fibre's); any: every angle")
        self.na_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"acceptance_na": value})
        )
        layout.addWidget(group("NA =", self.na_box))

        self.half_angle_box = number_box(
            HALF_ANGLE_BOX_WIDTH_PX, (0.0, MAX_ACCEPTANCE_HALF_ANGLE_DEG), 1, "\u00b0"
        )
        self.half_angle_box.setSingleStep(1.0)
        self.half_angle_box.setSpecialValueText(ANY_ANGLE_TEXT)
        self.half_angle_box.setToolTip("Acceptance half-angle; any: every angle")
        self.half_angle_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"acceptance_half_angle_deg": value})
        )
        # A symbol, as a mirror's angle has: the page is the widest one, and its tooltip has the word
        layout.addWidget(group("θ =", self.half_angle_box))

        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Take the detector off the image plane")
        self.remove_button.clicked.connect(self.remove_requested.emit)
        layout.addWidget(self.remove_button)

    def show_detector(self, detector: Detector, on_bench: bool = True) -> None:
        """Show a detector's settings, without emitting ``settings_changed``.

        Remove is offered only for one ``on_bench``, not for one still being placed.
        """
        self.remove_button.setVisible(on_bench)
        self.part_box.setCurrentIndex(self.part_box.findData(detector.part_number or CUSTOM))
        self.part_box.setItemText(0, detector.label or CUSTOM_LABEL)
        is_custom = detector.part_number is None  # a maker's has its own shape and size
        self.part_box.setToolTip(PART_TOOLTIP + short_depth_note(detector))
        fixed = f"Fixed for the {detector.part_number}; choose {CUSTOM_LABEL} to set it"
        self.shape_box.setEnabled(is_custom)
        self.shape_box.setToolTip(SHAPE_TOOLTIP if is_custom else fixed)
        for key, box in self.size_boxes.items():
            box.setEnabled(is_custom)
            box.setToolTip(self.size_tooltips[key] if is_custom else fixed)
        self.shape_box.setCurrentIndex(self.shape_box.findData(detector.shape))
        for key, box in self.size_boxes.items():
            if box.value() != round(getattr(detector, key), box.decimals()):
                box.blockSignals(True)
                box.setValue(getattr(detector, key))
                box.blockSignals(False)
        # The other shape's boxes go first: with all three shown, even for a moment, the page is
        # laid out too wide for the bar, which then shows its ">>" menu.
        for size_group, shape in sorted(self.size_groups, key=lambda it: it[1] == detector.shape):
            size_group.setVisible(shape == detector.shape)
        na = detector.acceptance_na or 0.0
        if self.na_box.value() != round(na, self.na_box.decimals()):
            self.na_box.blockSignals(True)
            self.na_box.setValue(na)
            self.na_box.blockSignals(False)
        angle = detector.acceptance_half_angle_deg or 0.0
        if self.half_angle_box.value() != round(angle, self.half_angle_box.decimals()):
            self.half_angle_box.blockSignals(True)
            self.half_angle_box.setValue(angle)
            self.half_angle_box.blockSignals(False)
