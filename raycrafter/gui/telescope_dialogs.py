"""Telescope dialogs (#419–422): the refractor's inputs, and previews of the SCT and Hubble.

The refractor (#420) is a live instrument: the dialog asks for its inputs
(``raycrafter.core.refractor``), shows the objective designed from them (its prescription,
focal length and back focus) and, on OK, the Instruments menu puts it on the bench
(``gui.instrument_actions``). The SCT and the Hubble are previews only, and change nothing.

The viewing controls are a preview in every dialog (#419): the magnification, true field and
exit pupil use nominal eyepieces, and nothing is put on the bench for them.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core import refractor
from raycrafter.core.objective_design import OBJECTIVE_TYPES, ObjectiveDesign
from raycrafter.core.objective_design import TRIPLET as TRIPLET_OBJECTIVE
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import section_label
from raycrafter.gui.telescope_sketch import (
    ASPHERE,
    CONVEX,
    EYE,
    EYEPIECE,
    FLAT,
    FOCAL_PLANE,
    HUBBLE,
    ORIGINAL,
    REDESIGNED,
    REFRACTOR,
    SCT,
    SketchOptions,
    TelescopeSketch,
)

# Example apparent fields for the UI. These are not traced eyepieces.
EXAMPLE_FIELDS = {
    "Plössl": 50,
    "Huygenian": 30,
    "Ramsden": 35,
    "Kellner": 45,
    "Orthoscopic": 42,
    "Erfle": 65,
    "Modified Erfle": 68,
}
FOCAL_LENGTHS = (4, 6, 10, 15, 25, 32, 40)
NONE = "None"
CUSTOM = "Custom"
WIDTH = 233


class TelescopeDialog(QDialog):
    """The refractor's inputs, with the objective designed from them; or a preview of the SCT
    or the Hubble, which changes nothing.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    kind : str
        ``REFRACTOR``, ``SCT`` or ``HUBBLE``.
    inputs : mapping, optional
        For the refractor, the inputs to start from (``refractor.KIND``'s defaults if None).
    """

    def __init__(
        self,
        parent: QWidget | None,
        kind: str,
        inputs: Mapping[str, InstrumentInput] | None = None,
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        self.design: ObjectiveDesign | None = None
        self._start_inputs = dict(refractor.KIND.default_inputs() if inputs is None else inputs)
        self.setWindowTitle(kind if kind == REFRACTOR else f"{kind} — preview")
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.form.setVerticalSpacing(9)
        self.form.setHorizontalSpacing(10)
        self._instrument_inputs()
        self.form.addRow(section_label("Viewing"))
        self.view = self._choice("View", (FOCAL_PLANE, EYEPIECE, EYE))
        self.barrel = self._choice("Barrel", ("1.25 inch", "2 inch"))
        self.eyepiece_type = self._choice("Eyepiece type", tuple(EXAMPLE_FIELDS))
        self.eyepiece = drop_down(WIDTH)
        self.eyepiece.addItem(NONE, NONE)
        for length in FOCAL_LENGTHS:
            self.eyepiece.addItem(str(length), length)
        self.eyepiece.addItem(CUSTOM, CUSTOM)
        self.form.addRow("Eyepiece", self.eyepiece)
        self.custom = self._number("Custom length", 25, (1, 100), " mm", 1)
        self.view.currentIndexChanged.connect(self._change_view)
        self.eyepiece.currentIndexChanged.connect(self._change_eyepiece)
        self.last_length: int | str = 25

        if kind == REFRACTOR:
            self._prescription_table()
        self.heading = section_label("", 21)
        self.sketch = TelescopeSketch()
        self.detail = QLabel()
        self.detail.setWordWrap(True)
        self.detail.setFixedSize(560, 47)
        self.detail.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        right = QVBoxLayout()
        right.setSpacing(7)
        right.addWidget(self.heading)
        right.addWidget(self.sketch)
        right.addWidget(self.detail)
        self.values: dict[str, QLabel] = {}
        grid = QGridLayout()
        grid.setHorizontalSpacing(10)
        grid.setColumnMinimumWidth(2, 18)
        for column, title, names in (
            (0, "Telescope", ("Aperture", "Focal length", "Focal ratio")),
            (3, "View", ("Magnification", "True field", "Exit pupil")),
        ):
            grid.addWidget(section_label(title), 0, column, 1, 2)
            for row, name in enumerate(names, 1):
                value = QLabel()
                value.setStyleSheet(f"font-weight: 600; color: {palette.ACCENT_DARK};")
                value.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
                self.values[name] = value
                grid.addWidget(QLabel(name), row, column)
                grid.addWidget(value, row, column + 1)
        right.addLayout(grid)
        self.notice = QLabel()
        self.notice.setFixedSize(560, 38)
        self.notice.setWordWrap(True)
        self.notice.setStyleSheet(f"color: {palette.WARNING_TEXT};")
        right.addWidget(self.notice)
        right.addStretch()
        columns = QHBoxLayout()
        columns.setSpacing(24)
        columns.addLayout(self.form)
        columns.addLayout(right)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.addLayout(columns)
        footer = QHBoxLayout()
        hint = QLabel(
            "The drawing is schematic. Eyepieces are a preview: none is put on the bench."
            if kind == REFRACTOR
            else "UI preview only. The drawing is schematic and the bench stays unchanged."
        )
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        footer.addWidget(hint)
        footer.addStretch()
        if kind == REFRACTOR:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Reset
                | QDialogButtonBox.StandardButton.Cancel
                | QDialogButtonBox.StandardButton.Ok
            )
            buttons.accepted.connect(self.accept)
            self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        else:
            buttons = QDialogButtonBox(
                QDialogButtonBox.StandardButton.Reset | QDialogButtonBox.StandardButton.Close
            )
            self.ok_button = None
        buttons.button(QDialogButtonBox.StandardButton.Reset).setAutoDefault(False)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self._reset)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        self._defaults = [
            (box, box.currentData()) for box in self.findChildren(CurrentFirstComboBox)
        ]
        self._numbers = [(box, box.value()) for box in self.findChildren(QDoubleSpinBox)]
        for box, _ in self._numbers:
            box.valueChanged.connect(self.refresh)
        for choice, _ in self._defaults:
            if choice not in (self.eyepiece, self.view):
                choice.currentIndexChanged.connect(self.refresh)
        self.refresh()

    def _choice(self, label: str, choices: tuple[str, ...]) -> CurrentFirstComboBox:
        box = drop_down(WIDTH)
        for name in choices:
            box.addItem(name, name)
        self.form.addRow(label, box)
        return box

    def _number(
        self,
        label: str,
        default: float,
        limits: tuple[float, float],
        unit: str = "",
        step: float = 0.1,
    ) -> QDoubleSpinBox:
        box = number_box(126, limits, 2, unit)
        box.setSingleStep(step)
        box.setValue(default)
        box.setKeyboardTracking(True)
        self.form.addRow(label, box)
        return box

    def _instrument_inputs(self) -> None:
        if self.kind == REFRACTOR:
            # The refractor's inputs, as ``refractor.KIND`` defines them.
            kind = refractor.KIND
            self.form.addRow(section_label("Objective"))
            self.objective = drop_down(WIDTH)
            for name, objective in OBJECTIVE_TYPES.items():
                self.objective.addItem(objective.label, name)
            self.objective.setToolTip(kind.input_spec("objective").description)
            self.form.addRow("Lens type", self.objective)
            aperture = kind.input_spec("aperture_in")
            self.aperture = self._number(
                "Aperture",
                float(aperture.default),
                (aperture.minimum, aperture.maximum),
                " in",
                0.25,
            )
            ratio = kind.input_spec("focal_ratio")
            self.ratio = self._number(
                "Focal ratio", float(ratio.default), (ratio.minimum, ratio.maximum), "", 0.5
            )
            self.ratio.setDecimals(ratio.decimals)
            self._set_refractor_inputs(self._start_inputs)
            self.objective.currentIndexChanged.connect(self._suggest_ratio)
        elif self.kind == SCT:
            self.form.addRow(section_label("Mirrors and corrector"))
            self.aperture = self._number("Aperture", 8, (5, 18), " in", 0.25)
            self.primary = self._number("Primary f-ratio", 2, (1, 5))
            self.ratio = self._number("System f-ratio", 10, (4, 30))
            self.back = self._number("Back focus", 100, (0, 300), " mm", 5)
            self.corrector = self._choice("Corrector", (ASPHERE, "Flat plate"))
            self.secondary = self._choice("Secondary", (CONVEX, FLAT, REDESIGNED))
        elif self.kind == HUBBLE:
            self.form.addRow(section_label("Ritchey–Chrétien"))
            self.mirror = self._choice("Primary mirror", (ORIGINAL, "Corrected"))
            self.form.addRow("Aperture", QLabel("2.4 m"))
            self.form.addRow("Focal ratio", QLabel("f/24"))
            self.form.addRow("Atmosphere", QLabel("None"))
            self.form.addRow(section_label("Double star"))
            self.target = self._choice(
                "Target", ("Close pair", "Faint companion", "Albireo", "Double Double")
            )
            self.target.setToolTip("Target selection only")
        else:
            raise ValueError(self.kind)

    def _set_refractor_inputs(self, inputs: Mapping[str, InstrumentInput]) -> None:
        """Show these inputs in the refractor's boxes."""
        self.objective.setCurrentIndex(self.objective.findData(inputs["objective"]))
        self.aperture.setValue(float(inputs["aperture_in"]))
        self.ratio.setValue(float(inputs["focal_ratio"]))
        self._suggested = OBJECTIVE_TYPES[str(inputs["objective"])].default_focal_ratio

    def input_values(self) -> dict[str, InstrumentInput]:
        """The refractor's inputs as the boxes show them, by name."""
        return {
            "objective": self.objective.currentData(),
            "aperture_in": self.aperture.value(),
            "focal_ratio": self.ratio.value(),
        }

    def _prescription_table(self) -> None:
        """Lay out the objective's glass and surface data, filled by ``_show_prescription``."""
        self.form.addRow(section_label("Objective prescription"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        headings = ("Lens", "Glass", "R₁ (mm)", "R₂ (mm)", "Thick. (mm)", "Air (mm)")
        for column, text in enumerate(headings):
            label = QLabel(text)
            label.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            grid.addWidget(label, 0, column)
        self.elements = []
        for row in range(1, 4):
            labels = [QLabel(str(row))] + [QLabel("—") for _ in range(len(headings) - 1)]
            for column, label in enumerate(labels):
                grid.addWidget(label, row, column, Qt.AlignmentFlag.AlignCenter)
            self.elements.append(labels)
        self.form.addRow(grid)

    def _show_prescription(self, design: ObjectiveDesign | None) -> None:
        """Fill the prescription table from the design: a row per element, the air behind it to
        the next; dashes for no design. The third row is shown only for a triplet."""
        rows = [] if design is None else refractor.prescription_rows(design)
        for number, labels in enumerate(self.elements):
            if design is not None and number < len(rows):
                _, glass, front_mm, back_mm, thickness_mm = rows[number]
                air = design.air_gaps_mm[number] if number < len(design.air_gaps_mm) else None
                texts = [glass, _radius_text(front_mm), _radius_text(back_mm)]
                texts += [f"{thickness_mm:.2f}", "—" if air is None else f"{air:.2f}"]
            else:
                texts = ["—"] * (len(labels) - 1)
            for label, text in zip(labels[1:], texts, strict=True):
                label.setText(text)
        for label in self.elements[-1]:
            label.setVisible(self.objective.currentData() == TRIPLET_OBJECTIVE)

    def _suggest_ratio(self) -> None:
        """Move the focal ratio to the new type's usual one, if it was at the old type's."""
        suggested = OBJECTIVE_TYPES[self.objective.currentData()].default_focal_ratio
        if self.ratio.value() == self._suggested:
            self.ratio.setValue(suggested)
        self._suggested = suggested

    def _reset(self) -> None:
        for box, value in self._defaults:
            box.blockSignals(True)
            box.setCurrentIndex(box.findData(value))
            box.blockSignals(False)
        for number, default in self._numbers:
            number.setValue(default)
        self.last_length = 25
        if self.kind == REFRACTOR:
            self._set_refractor_inputs(self._start_inputs)
        self.refresh()

    def _change_view(self) -> None:
        length = self.eyepiece.currentData()
        if self.view.currentData() == FOCAL_PLANE:
            length = NONE
        elif length == NONE:
            length = self.last_length
        self.eyepiece.setCurrentIndex(self.eyepiece.findData(length))
        self.refresh()

    def _change_eyepiece(self) -> None:
        length = self.eyepiece.currentData()
        if length == NONE:
            self.view.setCurrentIndex(self.view.findData(FOCAL_PLANE))
        else:
            self.last_length = length
            if self.view.currentData() == FOCAL_PLANE:
                self.view.setCurrentIndex(self.view.findData(EYEPIECE))
        self.refresh()

    def _options(self) -> SketchOptions:
        view = self.view.currentData()
        if self.kind == HUBBLE:
            return SketchOptions(self.kind, view, 2400 / 25.4, 24, mirror=self.mirror.currentData())
        diameter = self.aperture.value()
        if self.kind == REFRACTOR:
            return SketchOptions(
                self.kind,
                view,
                diameter,
                self.ratio.value(),
                objective=self.objective.currentText(),  # the sketch knows the types by label
            )
        return SketchOptions(
            self.kind,
            view,
            diameter,
            self.ratio.value(),
            primary_ratio=self.primary.value(),
            secondary=self.secondary.currentData(),
            corrector=self.corrector.currentData(),
            back_focus=self.back.value(),
        )

    def _describe(self, options: SketchOptions) -> str:
        if self.kind == REFRACTOR:
            self.heading.setText(f"Refractor · {options.objective}")
            self._show_prescription(self.design)
            design = self.design
            if design is None:
                return ""
            return (
                f"Back focus {design.back_focus_mm:.1f} mm (d line). Secondary spectrum "
                f"{refractor.secondary_spectrum_text(design)}; RMS spot {design.rms_spot_um:.1f} µm "
                "on the axis in C, d and F."
            )
        if self.kind == HUBBLE:
            self.heading.setText("Hubble Space Telescope")
            mirror = (
                "The original primary has spherical aberration."
                if options.mirror == ORIGINAL
                else "The primary has its intended figure. No COSTAR optics."
            )
            return f"{mirror}  Target: {self.target.currentData()} (selection only)."
        self.heading.setText(f"Schmidt-Cassegrain · {options.secondary}")
        self.primary.setEnabled(options.secondary != REDESIGNED)
        self.ratio.setEnabled(options.secondary == CONVEX)
        self.back.setEnabled(options.secondary != FLAT)
        if options.secondary == FLAT:
            return "Focus inside the tube. This example keeps the original primary, so the eyepiece cannot reach focus."
        if options.secondary == REDESIGNED:
            return "A slower primary brings the focus behind the mirror. Its new focal ratio requires a design."
        if options.corrector != ASPHERE:
            return "A flat plate leaves the primary’s spherical aberration uncorrected."
        return "The convex secondary returns the light through the central opening in the primary."

    def _design_refractor(self) -> str:
        """Design the objective from the inputs (``self.design``, None if it cannot be made);
        the reason it cannot, or ""."""
        try:
            self.design = refractor.objective(self.input_values())
        except ValueError as error:
            self.design = None
            return str(error)
        return ""

    def refresh(self) -> None:
        """Update the artwork and readouts: for the refractor from its designed objective, for
        the previews from the dialog's settings."""
        problem = self._design_refractor() if self.kind == REFRACTOR else ""
        if self.ok_button is not None:
            self.ok_button.setEnabled(self.design is not None)
        options = self._options()
        self.sketch.options = options
        self.sketch.update()
        self.detail.setText(self._describe(options))
        diameter = options.aperture_inches * 25.4
        ratio = options.primary_ratio if options.secondary == FLAT else options.ratio
        focal = diameter * ratio if options.secondary != REDESIGNED else None
        if self.kind == REFRACTOR:
            focal = None if self.design is None else self.design.focal_length_mm
        self.values["Aperture"].setText(f"{diameter:g} mm")
        self.values["Focal ratio"].setText(f"f/{ratio:g}" if focal else "—")
        self.values["Focal length"].setText(f"{focal:g} mm" if focal else "—")
        for length in FOCAL_LENGTHS:
            suffix = f"  ·  {focal / length:.0f}×" if focal else ""
            label = f"{length} mm {self.eyepiece_type.currentData()}{suffix}"
            self.eyepiece.setItemText(self.eyepiece.findData(length), label)
        selected = self.eyepiece.currentData()
        self.custom.setEnabled(selected == CUSTOM)
        for name in ("Magnification", "True field", "Exit pupil"):
            self.values[name].setText("—")
        self.notice.setText(problem)
        self.values["True field"].setToolTip("")
        if selected == NONE or not focal:
            return
        if options.secondary == FLAT:
            self.notice.setText("No external focus for this eyepiece.")
            return
        eyepiece_mm = self.custom.value() if selected == CUSTOM else float(selected)
        power = focal / eyepiece_mm
        pupil = diameter / power
        apparent = EXAMPLE_FIELDS[self.eyepiece_type.currentData()]
        limit = 27 if self.barrel.currentData() == "1.25 inch" else 46
        field = min(apparent / power, 57.3 * limit / focal)
        self.values["Magnification"].setText(f"{power:.1f}×")
        self.values["Exit pupil"].setText(f"{pupil:.2f} mm")
        self.values["True field"].setText(f"≈ {field:.3g}°")
        notes = []
        if pupil > 7:
            notes.append("Exit pupil exceeds 7 mm. Light may be lost.")
        if field < apparent / power:
            notes.append("Field limited by the barrel.")
        self.notice.setText(" ".join(notes))
        self.values["True field"].setToolTip(
            f"Illustrative estimate using a {apparent}° apparent field"
        )


def _radius_text(radius_mm: float) -> str:
    """A radius for the table: "∞" for a flat surface."""
    return "∞" if math.isinf(radius_mm) else f"{radius_mm:.1f}"
