"""The context bar's controls for a detector, selected or being placed: its shape and size."""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QHBoxLayout,
    QLabel,
    QListView,
    QPushButton,
    QWidget,
)

from raycrafter.core.detector import MAX_DETECTOR_SIZE_MM
from raycrafter.core.state import Detector, DetectorShape
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX

SMALLEST_SIZE_MM = 0.01  # the smallest size the boxes take
SHAPE_BOX_WIDTH_PX = 110
SIZE_BOX_WIDTH_PX = 100
SHAPE_LABELS = {DetectorShape.ROUND: "Round", DetectorShape.RECTANGLE: "Rectangle"}


class DetectorSettings(QWidget):
    """A shape drop-down, the boxes of that shape's sizes, and a Remove button.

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
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Detector"))

        self.shape_box = QComboBox()
        # A plain list view: the native macOS popup ignores the style sheet (see FieldEditor).
        self.shape_box.setView(QListView())
        for shape, label in SHAPE_LABELS.items():
            self.shape_box.addItem(label, shape)
        self.shape_box.setFixedSize(SHAPE_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        self.shape_box.activated.connect(
            lambda row: self.settings_changed.emit({"shape": self.shape_box.itemData(row)})
        )
        layout.addWidget(self.shape_box)

        # Per size: its label and box, and the shape that has it.
        self.size_boxes: dict[str, QDoubleSpinBox] = {}
        self.size_widgets: list[tuple[QWidget, DetectorShape]] = []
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
            label = QLabel(text)
            box = QDoubleSpinBox()
            box.setRange(SMALLEST_SIZE_MM, MAX_DETECTOR_SIZE_MM)
            box.setDecimals(2)
            box.setSuffix(" mm")
            box.setKeyboardTracking(False)  # a number being typed is applied once, when done
            box.setFixedSize(SIZE_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
            box.setToolTip(tooltip)
            box.valueChanged.connect(
                lambda value, key=key: self.settings_changed.emit({key: value})
            )
            layout.addWidget(label)
            layout.addWidget(box)
            self.size_boxes[key] = box
            self.size_widgets += [(label, shape), (box, shape)]

        self.remove_button = QPushButton("Remove")
        self.remove_button.setToolTip("Take the detector off the image plane")
        self.remove_button.clicked.connect(self.remove_requested.emit)
        layout.addWidget(self.remove_button)

    def show_detector(self, detector: Detector, on_bench: bool = True) -> None:
        """Show a detector's settings, without emitting ``settings_changed``.

        Remove is offered only for one ``on_bench``, not for one still being placed.
        """
        self.remove_button.setVisible(on_bench)
        self.shape_box.setCurrentIndex(self.shape_box.findData(detector.shape))
        for key, box in self.size_boxes.items():
            if box.value() != round(getattr(detector, key), box.decimals()):
                box.blockSignals(True)
                box.setValue(getattr(detector, key))
                box.blockSignals(False)
        for widget, shape in self.size_widgets:
            widget.setVisible(shape == detector.shape)
