"""The context bar's page for a live instrument (#377), shown while one of its elements is
selected: its name, a box per input, the results it shows, and Rebuild and Detach.

The boxes are made for the instrument's kind (``raycrafter.core.instrument_kinds``): a number
box for a number, a drop-down for a choice. Changed inputs are applied by Rebuild, which builds
the instrument again from them; Detach makes it a plain assembly. The rules are those of
``raycrafter.core.instruments``; ``gui.instrument_actions`` carries the requests out.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QWidget

from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, number_box, page_row
from raycrafter.gui.current_first_combo import CurrentFirstComboBox

NUMBER_BOX_WIDTH_PX = 106  # holds "10000.0 mm", with room for Linux's wider serif
CHOICE_BOX_WIDTH_PX = 110
RESULTS_WIDTH_PX = 170  # "M = -2, length = 600 mm"; longer results are cut, whole in the tooltip
BUTTON_WIDTH_PX = 74
TITLE_WIDTH_PX = 90


def input_box(spec: InputSpec) -> QDoubleSpinBox | CurrentFirstComboBox:
    """A box for one input: a drop-down of its choices, or a number box within its limits."""
    if spec.is_choice:
        box = drop_down(CHOICE_BOX_WIDTH_PX)
        for choice in spec.choices:
            box.addItem(choice, choice)
    else:
        suffix = f" {spec.unit}" if spec.unit else ""
        box = number_box(NUMBER_BOX_WIDTH_PX, (spec.minimum, spec.maximum), spec.decimals, suffix)
    box.setToolTip(spec.description)
    return box


def set_box_value(box: QDoubleSpinBox | CurrentFirstComboBox, value: InstrumentInput) -> None:
    """Show a value in an input's box, without emitting its change signals."""
    box.blockSignals(True)
    if isinstance(box, CurrentFirstComboBox):
        box.setCurrentIndex(box.findData(value))
    else:
        box.setValue(float(value))
    box.blockSignals(False)


def box_value(box: QDoubleSpinBox | CurrentFirstComboBox) -> InstrumentInput:
    """The value an input's box shows."""
    if isinstance(box, CurrentFirstComboBox):
        return str(box.currentData())
    return box.value()


class InstrumentSettings(QWidget):
    """The inputs of one instrument, its results, and Rebuild and Detach.

    Signals
    -------
    rebuild_requested(dict)
        Rebuild was pressed: every input by name, as the boxes show them.
    detach_requested
        Detach was pressed.
    """

    rebuild_requested = pyqtSignal(dict)
    detach_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.title_label = QLabel()
        self.title_label.setFixedWidth(TITLE_WIDTH_PX)
        layout.addWidget(self.title_label)

        # The boxes of the kind shown, in a row of their own so that they can be made again.
        self.inputs_holder = QWidget()
        self.inputs_row: QHBoxLayout = page_row(self.inputs_holder)
        layout.addWidget(self.inputs_holder)
        self.kind_shown: str | None = None
        self.boxes: dict[str, QDoubleSpinBox | CurrentFirstComboBox] = {}

        self.results_label = QLabel()
        self.results_label.setFixedWidth(RESULTS_WIDTH_PX)
        layout.addWidget(self.results_label)

        self.rebuild_button = QPushButton("Rebuild")
        self.rebuild_button.setToolTip("Build it again from these inputs")
        self.rebuild_button.clicked.connect(
            lambda _checked: self.rebuild_requested.emit(self.input_values())
        )
        self.detach_button = QPushButton("Detach")
        self.detach_button.setToolTip("Make it a plain assembly")
        self.detach_button.clicked.connect(lambda _checked: self.detach_requested.emit())
        for button in (self.rebuild_button, self.detach_button):
            button.setFixedSize(BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        layout.addWidget(group(self.rebuild_button, self.detach_button))

    def _make_boxes(self, kind: InstrumentKind) -> None:
        """Make the input boxes of ``kind``, in place of those of the kind shown before."""
        while self.inputs_row.count():
            item = self.inputs_row.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        self.boxes = {}
        for spec in kind.inputs:
            box = input_box(spec)
            self.boxes[spec.name] = box
            self.inputs_row.addWidget(group(f"{spec.label} =", box))
        self.kind_shown = kind.name

    def show_instrument(
        self,
        name: str,
        kind: InstrumentKind,
        inputs: Mapping[str, InstrumentInput],
        results: list[InstrumentResult],
    ) -> None:
        """Show an instrument's name, inputs and results, without emitting a signal."""
        if kind.name != self.kind_shown:
            self._make_boxes(kind)
        self.title_label.setText(name)
        self.title_label.setToolTip(kind.title)
        for input_name, box in self.boxes.items():
            set_box_value(box, inputs[input_name])
        text = ", ".join(result.text() for result in results)
        metrics = self.results_label.fontMetrics()
        elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, RESULTS_WIDTH_PX)
        self.results_label.setText(elided)
        self.results_label.setToolTip(text)

    def input_values(self) -> dict[str, InstrumentInput]:
        """Every input as its box shows it, by name."""
        return {name: box_value(box) for name, box in self.boxes.items()}
