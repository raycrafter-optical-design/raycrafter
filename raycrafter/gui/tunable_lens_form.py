"""The form that designs a custom electrically tunable lens (ETL) and saves it as a user part.

It sits in the custom parts drawer (``custom_parts_panel``), beside the saved ETLs, while the "Add
custom ETL" tool is on. A box for each input of ``raycrafter.core.tunable_lens.KIND`` but the
power, which is set on the bench. What the lens can do is shown below the boxes as they change;
"Save part" saves it through the callback the form is given, and shows the reason if it cannot be.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QDoubleSpinBox, QLabel, QLineEdit, QPushButton, QWidget

from raycrafter.core.state import InstrumentInput
from raycrafter.core.tunable_lens import (
    KIND,
    build,
    focal_length_text,
    length_mm,
    membrane_sag_mm,
    new_part_inputs,
    part_name,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.custom_parts_panel import grid_form, save_row


class TunableLensForm(QWidget):
    """Asks for an ETL's range, size and inside, shows what it can do, and saves it.

    Parameters
    ----------
    wavelength_nm : float
        Where the powers are meant, at first (the selected field's).
    save : callable
        Called with the inputs and the name (None for the lens's own) on "Save part"; raises
        ``ValueError`` with a reason if the part cannot be saved.
    parent : QWidget or None
        The widget the form belongs to.
    """

    def __init__(
        self,
        wavelength_nm: float,
        save: Callable[[dict[str, InstrumentInput], str | None], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.save = save
        self.boxes: dict[str, QDoubleSpinBox | CurrentFirstComboBox] = {
            spec.name: _box(spec.name) for spec in KIND.inputs if spec.name != "power_dpt"
        }
        self.name_box = QLineEdit()
        self.save_button = QPushButton("Save part")
        self.save_button.setToolTip("Save as a custom ETL")
        self.save_button.clicked.connect(lambda _checked: self.save_part())
        self.name_box.returnPressed.connect(self.save_part)
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)
        self.result_label.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        # As high for one line as for two, so that the rows below stay where they are
        self.result_label.setMinimumHeight(2 * self.result_label.fontMetrics().lineSpacing())

        boxes = self.boxes
        grid_form(
            self,
            [
                [("Power from", boxes["min_power_dpt"]), ("to", boxes["max_power_dpt"])],
                [("Ø =", boxes["diameter_mm"]), ("at λ =", boxes["wavelength_nm"])],
                [("Liquid n_d", boxes["liquid_index"]), ("V_d", boxes["liquid_abbe"])],
                [("Liquid", boxes["liquid_mm"]), ("Air gap", boxes["air_mm"])],
                [("Windows", boxes["window_glass"]), ("Each", boxes["window_mm"])],
                [("Light meets", boxes["facing"])],
                [("", self.result_label)],
                [("Name", self.name_box)],
                [("", save_row(self.save_button))],
            ],
        )
        self.set_wavelength_nm(wavelength_nm)
        for box in boxes.values():
            if isinstance(box, CurrentFirstComboBox):
                box.currentIndexChanged.connect(self.update_design)
            else:
                box.valueChanged.connect(self.update_design)
        self.update_design()

    def inputs(self) -> dict[str, InstrumentInput]:
        """The lens the boxes ask for, with no power or as near as it goes
        (``tunable_lens.new_part_inputs``)."""
        return new_part_inputs(
            {
                name: box.currentData() if isinstance(box, CurrentFirstComboBox) else box.value()
                for name, box in self.boxes.items()
            }
        )

    def update_design(self) -> None:
        """Show what the lens the boxes ask for can do, or why it cannot be made."""
        inputs = self.inputs()
        try:
            build(inputs)
        except ValueError as error:
            self.result_label.setText(str(error))
            self.name_box.setPlaceholderText("")
            self.save_button.setEnabled(False)
        else:
            self.result_label.setText(design_text(inputs))
            self.name_box.setPlaceholderText(part_name(inputs))
            self.save_button.setEnabled(True)

    def set_wavelength_nm(self, wavelength_nm: float) -> None:
        """Start the next design at this wavelength (the selected field's)."""
        box = self.boxes["wavelength_nm"]
        assert isinstance(box, QDoubleSpinBox)
        box.setValue(wavelength_nm)

    def save_part(self) -> bool:
        """Save the part and clear the name; else show why not. True if it was saved."""
        # A number typed but not yet applied (on macOS a clicked button takes no focus, so the
        # box keeps it and never applies its text) is applied first.
        for box in self.findChildren(QDoubleSpinBox):
            box.interpretText()
        try:
            self.save(self.inputs(), self.name_box.text().strip() or None)
        except (ValueError, OSError) as error:  # OSError: the parts folder cannot be written to
            self.result_label.setText(f"Not saved: {error}")
            return False
        self.name_box.clear()
        self.update_design()  # in place of why an earlier try was not saved
        return True


def design_text(inputs: dict[str, InstrumentInput]) -> str:
    """What the lens can do, in a few lines."""
    low_dpt, high_dpt = float(inputs["min_power_dpt"]), float(inputs["max_power_dpt"])
    through_flat = ", through no power," if low_dpt < 0.0 < high_dpt else ""
    travel_mm = membrane_sag_mm(inputs, high_dpt) - membrane_sag_mm(inputs, low_dpt)
    return (
        f"From {focal_length_text(low_dpt)}{through_flat} to {focal_length_text(high_dpt)}\n"
        f"{length_mm(inputs):.2f} mm long; the membrane moves {travel_mm:.3f} mm"
    )


def _box(name: str) -> QDoubleSpinBox | CurrentFirstComboBox:
    """The box of one input: a drop-down, or a number that applies once typing is done."""
    spec = KIND.input_spec(name)
    if spec.is_choice:
        drop_down = CurrentFirstComboBox()
        for choice in spec.choices:
            drop_down.addItem(spec.choice_label(choice), choice)
        drop_down.setCurrentIndex(drop_down.findData(spec.default))
        drop_down.setToolTip(spec.description)
        return drop_down
    box = QDoubleSpinBox()
    box.setRange(spec.minimum, spec.maximum)
    box.setDecimals(spec.decimals)
    box.setValue(float(spec.default))
    box.setSuffix(f" {spec.unit}" if spec.unit else "")
    box.setKeyboardTracking(False)
    box.setToolTip(spec.description)
    return box
