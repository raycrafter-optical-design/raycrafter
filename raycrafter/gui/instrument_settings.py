"""The context bar's page for a live instrument (#377), shown while one of its elements is
selected: its name, a box per input, the results it shows (in the warning colour if one warns,
e.g. of an element that clips the beam), and Rebuild and Detach.

The boxes are made for the instrument's kind (``raycrafter.core.instrument_kinds``): a number
box for a number, a drop-down for a choice. Changed inputs are applied by Rebuild, which builds
the instrument again from them; Detach makes it a plain assembly. A kind with more inputs than
the bar has room for (``MAX_INPUTS_ON_BAR``, e.g. the Newtonian telescope) shows an "Inputs…"
pill instead, which opens them in a dialog that rebuilds on OK, and gives its results the
room. A telescope also has its eyepiece and view beside it (``EyepieceBar``, #459), which
rebuild at once. The rules are those of ``raycrafter.core.instruments``; ``gui.instrument_actions``
carries the requests out.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QPushButton, QWidget

from raycrafter import palette
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind, InstrumentResult
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, number_box, page_row
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.eyepiece_control import EyepieceBar

NUMBER_BOX_WIDTH_PX = 106  # holds "10000.0 mm", with room for Linux's wider serif
CHOICE_BOX_WIDTH_PX = 110
CHOICE_BOX_MARGIN_PX = 40  # a drop-down's arrow and margins, beside its text
RESULTS_WIDTH_PX = 170  # "M = -2, length = 600 mm"; longer results are cut, whole in the tooltip
# A kind with more inputs than this has them in a dialog, as the bar has no room for them at
# 1150 px; its results then have the room the boxes would have taken.
MAX_INPUTS_ON_BAR = 4
WIDE_TITLE_WIDTH_PX = 140  # holds "Newtonian telescope"
WIDE_RESULTS_WIDTH_PX = 330
TELESCOPE_RESULTS_WIDTH_PX = 150  # beside the eyepiece and view; the whole in the tooltip
BUTTON_WIDTH_PX = 74
TITLE_WIDTH_PX = 90


def input_box(spec: InputSpec) -> QDoubleSpinBox | CurrentFirstComboBox:
    """A box for one input: a drop-down of its choices (shown by their labels, the box wide
    enough for the longest), or a number box within its limits."""
    if spec.is_choice:
        box = drop_down(CHOICE_BOX_WIDTH_PX)
        for choice in spec.choices:
            box.addItem(spec.choice_label(choice), choice)
        # The arrow and the box's margins take about CHOICE_BOX_MARGIN_PX besides the text.
        widest_px = max(
            box.fontMetrics().horizontalAdvance(spec.choice_label(choice))
            for choice in spec.choices
        )
        box.setFixedWidth(max(CHOICE_BOX_WIDTH_PX, widest_px + CHOICE_BOX_MARGIN_PX))
    else:
        suffix = f" {spec.unit}" if spec.unit else ""
        box = number_box(NUMBER_BOX_WIDTH_PX, (spec.minimum, spec.maximum), spec.decimals, suffix)
        box.setSpecialValueText(spec.minimum_text)  # shown at the minimum; "" shows the number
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
        Rebuild was pressed: every input by name, as the boxes show them; or a telescope's
        eyepiece or view was chosen: its ``eyepiece*`` inputs.
    inputs_requested
        "Inputs…" was pressed (a kind with its inputs in a dialog).
    detach_requested
        Detach was pressed.
    """

    rebuild_requested = pyqtSignal(dict)
    inputs_requested = pyqtSignal()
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
        self.inputs_button: QPushButton | None = None
        self.eyepiece_bar: EyepieceBar | None = None
        self.inputs_in_dialog = False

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
        # Hidden for a kind whose inputs are in a dialog, its room kept (``_make_boxes``).
        layout.addWidget(group(self.rebuild_button, self.detach_button))

    def _make_boxes(self, kind: InstrumentKind) -> None:
        """Make the input boxes of ``kind``, in place of those of the kind shown before."""
        while self.inputs_row.count():
            item = self.inputs_row.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        self.boxes = {}
        self.inputs_button = None
        self.eyepiece_bar = None
        self.inputs_in_dialog = kind.inputs_in_dialog or len(kind.inputs) > MAX_INPUTS_ON_BAR
        if self.inputs_in_dialog:
            self.inputs_button = QPushButton("Inputs…")
            self.inputs_button.setToolTip("Change its inputs")
            self.inputs_button.setFixedSize(BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
            self.inputs_button.clicked.connect(lambda _checked: self.inputs_requested.emit())
            self.inputs_row.addWidget(self.inputs_button)
            if kind.telescope_optics is not None:
                self.eyepiece_bar = EyepieceBar()
                self.eyepiece_bar.changed.connect(self.rebuild_requested)
                self.inputs_row.addWidget(self.eyepiece_bar)
        else:
            for spec in kind.inputs:
                box = input_box(spec)
                self.boxes[spec.name] = box
                self.inputs_row.addWidget(group(f"{spec.label} =", box))
        self.rebuild_button.setVisible(not self.inputs_in_dialog)  # the dialog's OK rebuilds
        # A telescope's page needs the hidden button's room for its eyepiece and view.
        policy = self.rebuild_button.sizePolicy()
        policy.setRetainSizeWhenHidden(self.eyepiece_bar is None)
        self.rebuild_button.setSizePolicy(policy)
        self.title_label.setFixedWidth(
            WIDE_TITLE_WIDTH_PX if self.inputs_in_dialog else TITLE_WIDTH_PX
        )
        if self.eyepiece_bar is not None:
            results_width_px = TELESCOPE_RESULTS_WIDTH_PX
        elif self.inputs_in_dialog:
            results_width_px = WIDE_RESULTS_WIDTH_PX
        else:
            results_width_px = RESULTS_WIDTH_PX
        self.results_label.setFixedWidth(results_width_px)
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
        if self.eyepiece_bar is not None:
            assert kind.telescope_optics is not None
            try:
                focal_length_mm = kind.telescope_optics(inputs).focal_length_mm
            except ValueError:
                focal_length_mm = None  # no magnifications for a telescope that cannot be made
            self.eyepiece_bar.set_values(inputs, focal_length_mm)
        self.show_results(results)

    def show_results(self, results: list[InstrumentResult]) -> None:
        """Show the results, cut to the label's width (whole in its tooltip); in the warning
        colour if any is a warning (they come first)."""
        text = ", ".join(result.text() for result in results)
        metrics = self.results_label.fontMetrics()
        width_px = self.results_label.width()
        elided = metrics.elidedText(text, Qt.TextElideMode.ElideRight, width_px)
        self.results_label.setText(elided)
        self.results_label.setToolTip(text)
        warns = any(result.warning for result in results)
        self.results_label.setStyleSheet(f"color: {palette.WARNING_TEXT};" if warns else "")

    def input_values(self) -> dict[str, InstrumentInput]:
        """Every input as its box shows it, by name."""
        return {name: box_value(box) for name, box in self.boxes.items()}
