"""The context bar's page for a live instrument (#377), shown while one of its elements is
selected: its name, a box per input, and Rebuild and Detach. Its results are above the side
view (``side_readouts.InstrumentCaption``, #459), where they have the plot's whole width.

The boxes are made for the instrument's kind (``raycrafter.core.instrument_kinds``): a number
box for a number, a drop-down for a choice. Changed inputs are applied by Rebuild, which builds
the instrument again from them; Detach makes it single elements. A kind with more inputs than
the bar has room for (``MAX_INPUTS_ON_BAR``, e.g. the Newtonian telescope) shows an "Inputs…"
pill instead, which opens them in a dialog that rebuilds on OK. A telescope also has its
eyepiece and view beside it (``EyepieceBar``, #459), which rebuild at once. The rules are those
of ``raycrafter.core.instruments``; ``gui.instrument_actions`` carries the requests out.
"""

from __future__ import annotations

from collections.abc import Mapping

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QPushButton, QSizePolicy, QWidget

from raycrafter.core import tunable_lens
from raycrafter.core.instrument_kinds import InputSpec, InstrumentKind
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, drop_down, group, number_box, page_row
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.elided_label import ElidedLabel
from raycrafter.gui.eyepiece_control import EyepieceBar
from raycrafter.gui.focal_length_box import LONGEST_MM, FocalLengthBox

NUMBER_BOX_WIDTH_PX = 106  # holds "10000.0 mm", with room for Linux's wider serif
CHOICE_BOX_WIDTH_PX = 110
CHOICE_BOX_MARGIN_PX = 40  # a drop-down's arrow and margins, beside its text
# A kind with more inputs than this has them in a dialog, as the bar has no room for them at
# 1150 px.
MAX_INPUTS_ON_BAR = 4
BAR_INPUT_STEP = 0.01  # a click of a part's box (a focus, in mm)
BAR_POWER_STEP = 0.1  # that of a power, in dioptres
WIDE_TITLE_WIDTH_PX = 190  # holds "Schmidt-Cassegrain telescope" in Windows' wider serif
BUTTON_WIDTH_PX = 74
TITLE_WIDTH_PX = 90
PANEL_TITLE_WIDTH_PX = 230  # beside one button: "Remote focusing: try it yourself"
WIDEST_TITLE_WIDTH_PX = 175  # beside a single input there is room for "Parabolic scan engine"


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
    """The inputs of one instrument, and Rebuild and Detach.

    Signals
    -------
    rebuild_requested(dict)
        Rebuild was pressed: every input by name, as the boxes show them; or a telescope's
        eyepiece or view was chosen: its ``eyepiece*`` inputs.
    inputs_requested
        "Inputs…" was pressed (a kind with its inputs in a dialog).
    detach_requested
        Detach was pressed.
    part_adjusted(dict)
        A box of a part's page was changed (``InstrumentKind.bar_inputs``): what the boxes show.
    collimate_requested
        Collimate was pressed (a part with ``InstrumentKind.collimated_inputs``).
    systems_requested
        "Systems…" was pressed (an instrument chosen from a list, ``InstrumentKind.presets``).
    """

    rebuild_requested = pyqtSignal(dict)
    inputs_requested = pyqtSignal()
    detach_requested = pyqtSignal()
    part_adjusted = pyqtSignal(dict)
    collimate_requested = pyqtSignal()
    systems_requested = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.title_label = ElidedLabel()
        self.title_label.setFixedWidth(TITLE_WIDTH_PX)
        layout.addWidget(self.title_label)

        # The boxes of the kind shown, in a row of their own so that they can be made again.
        self.inputs_holder = QWidget()
        self.inputs_row: QHBoxLayout = page_row(self.inputs_holder)
        layout.addWidget(self.inputs_holder)
        self.kind_shown: str | None = None
        self.boxes: dict[str, QDoubleSpinBox | CurrentFirstComboBox] = {}
        self.inputs_shown: dict[str, InstrumentInput] = {}  # those of the instrument, not the boxes
        self.inputs_button: QPushButton | None = None
        self.collimate_button: QPushButton | None = None
        self.focal_length_box: FocalLengthBox | None = None
        self.eyepiece_bar: EyepieceBar | None = None
        self.inputs_in_dialog = False

        self.rebuild_button = QPushButton("Rebuild")
        self.rebuild_button.setToolTip("Build it again from these inputs")
        self.rebuild_button.clicked.connect(
            lambda _checked: self.rebuild_requested.emit(self.input_values())
        )
        self.detach_button = QPushButton("Detach")
        self.detach_button.setToolTip("Make it single elements")
        self.detach_button.clicked.connect(lambda _checked: self.detach_requested.emit())
        for button in (self.rebuild_button, self.detach_button):
            button.setFixedSize(BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        # Rebuild is hidden for a kind whose inputs are in a dialog, Detach for one that is a
        # single part (a cage cube); each keeps its place.
        for button in (self.rebuild_button, self.detach_button):
            policy = button.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            button.setSizePolicy(policy)
        layout.addWidget(group(self.rebuild_button, self.detach_button))

    def _make_boxes(self, kind: InstrumentKind) -> None:
        """Make the input boxes of ``kind``, in place of those of the kind shown before."""
        while self.inputs_row.count():
            item = self.inputs_row.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        self.boxes = {}
        self.inputs_button = None
        self.collimate_button = None
        self.focal_length_box = None
        self.eyepiece_bar = None
        self.inputs_in_dialog = kind.inputs_in_dialog or len(kind.inputs) > MAX_INPUTS_ON_BAR
        in_panel = kind.explorer is not None  # its inputs are in ``InstrumentPanel`` (#605)
        if kind.single_part:
            # Only what can be adjusted on the part, at once: a beam expander's focus. A cage cube
            # has nothing here, as it is changed in its drawer (#450).
            for spec in kind.inputs:
                if spec.name in kind.bar_inputs:
                    box = input_box(spec)
                    is_power = spec.name == kind.focal_power_input
                    box.setSingleStep(BAR_POWER_STEP if is_power else BAR_INPUT_STEP)
                    box.valueChanged.connect(
                        lambda _value: self.part_adjusted.emit(self.input_values())
                    )
                    self.boxes[spec.name] = box
                    self.inputs_row.addWidget(group(f"{spec.label} =", box))
            if kind.focal_power_input is not None:
                self._add_focal_length_box(kind.focal_power_input)
            if kind.inputs_in_dialog:
                self._add_inputs_button()
            if kind.collimated_inputs is not None:
                button = QPushButton("Collimate")
                button.setToolTip("Focus it so that the selected beam leaves parallel")
                button.setMinimumWidth(BUTTON_WIDTH_PX)  # wider where the font needs it
                button.setFixedHeight(BOX_HEIGHT_PX)
                button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
                button.clicked.connect(lambda _checked: self.collimate_requested.emit())
                self.collimate_button = button
                self.inputs_row.addWidget(button)
        elif in_panel:
            button = QPushButton("Systems…")
            button.setToolTip("Choose another one")
            button.setMinimumWidth(BUTTON_WIDTH_PX)  # wider where the font needs it
            button.setFixedHeight(BOX_HEIGHT_PX)
            button.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            button.clicked.connect(lambda _checked: self.systems_requested.emit())
            self.inputs_row.addWidget(button)
        elif self.inputs_in_dialog:
            self._add_inputs_button()
            if kind.telescope_optics is not None:
                self.eyepiece_bar = EyepieceBar()
                self.eyepiece_bar.changed.connect(self.rebuild_requested)
                self.inputs_row.addWidget(self.eyepiece_bar)
        else:
            for spec in kind.inputs:
                box = input_box(spec)
                self.boxes[spec.name] = box
                self.inputs_row.addWidget(group(f"{spec.label} =", box))
        # The dialog's OK rebuilds; a cage cube is rebuilt by each change in its drawer.
        self.rebuild_button.setVisible(not (self.inputs_in_dialog or kind.single_part or in_panel))
        if in_panel:
            title_width_px = PANEL_TITLE_WIDTH_PX
        elif self.inputs_in_dialog:
            title_width_px = WIDE_TITLE_WIDTH_PX
        else:
            title_width_px = WIDEST_TITLE_WIDTH_PX if len(self.boxes) == 1 else TITLE_WIDTH_PX
        self.title_label.setFixedWidth(title_width_px)
        self.kind_shown = kind.name

    def _add_inputs_button(self) -> None:
        """The pill that opens the inputs in a dialog."""
        self.inputs_button = QPushButton("Inputs…")
        self.inputs_button.setToolTip("Change its inputs")
        self.inputs_button.setFixedSize(BUTTON_WIDTH_PX, BOX_HEIGHT_PX)
        self.inputs_button.clicked.connect(lambda _checked: self.inputs_requested.emit())
        self.inputs_row.addWidget(self.inputs_button)

    def _add_focal_length_box(self, power_input: str) -> None:
        """A box that shows an input that is a power as the focal length, and sets it by that."""
        box = FocalLengthBox()
        number_box(NUMBER_BOX_WIDTH_PX, (-LONGEST_MM, LONGEST_MM), 1, " mm", box)
        box.valueChanged.connect(
            lambda focal_mm: self.part_adjusted.emit(
                {power_input: tunable_lens.power_for_focal_length(focal_mm, self.inputs_shown)}
            )
        )
        self.focal_length_box = box
        self.inputs_row.addWidget(group("f =", box))

    def show_instrument(
        self,
        name: str,
        kind: InstrumentKind,
        inputs: Mapping[str, InstrumentInput],
    ) -> None:
        """Show an instrument's name and inputs, without emitting a signal."""
        if kind.name != self.kind_shown:
            self._make_boxes(kind)
        self.inputs_shown = dict(inputs)
        self.title_label.set_full_text(name)
        self.title_label.setToolTip(kind.title)
        self.detach_button.setVisible(not kind.single_part)  # a cage cube is one part
        limits = {} if kind.input_limits is None else kind.input_limits(inputs)
        for input_name, box in self.boxes.items():
            if input_name in limits and isinstance(box, QDoubleSpinBox):
                low, high = (round(limit, box.decimals()) for limit in limits[input_name])
                if (box.minimum(), box.maximum()) != (low, high):
                    # Not each time: setting a range stops the repeating of an arrow held down.
                    box.blockSignals(True)
                    box.setRange(low, high)
                    box.blockSignals(False)
            set_box_value(box, inputs[input_name])
        if self.focal_length_box is not None:
            assert kind.focal_power_input is not None
            self.focal_length_box.show_power(float(inputs[kind.focal_power_input]))
        if self.eyepiece_bar is not None:
            assert kind.telescope_optics is not None
            try:
                focal_length_mm = kind.telescope_optics(inputs).focal_length_mm
            except ValueError:
                focal_length_mm = None  # no magnifications for a telescope that cannot be made
            self.eyepiece_bar.set_values(inputs, focal_length_mm)

    def input_values(self) -> dict[str, InstrumentInput]:
        """Every input as its box shows it, by name."""
        return {name: box_value(box) for name, box in self.boxes.items()}
