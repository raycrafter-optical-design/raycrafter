"""Telescope dialogs (#419–422): the refractor's and the SCT's inputs, and a preview of the Hubble.

The refractor (#420) and the Schmidt-Cassegrain (SCT, #421) are live instruments: the dialog
asks for their inputs (``raycrafter.core.refractor``, ``raycrafter.core.sct``), shows the
telescope designed from them (its prescription, focal length and focus) and, on OK, the
Instruments menu puts it on the bench (``gui.instrument_actions``). The Hubble is a preview
only, and changes nothing.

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
from raycrafter.core import refractor, sct
from raycrafter.core.instrument_kinds import InstrumentKind
from raycrafter.core.objective_design import OBJECTIVE_TYPES, ObjectiveDesign
from raycrafter.core.objective_design import TRIPLET as TRIPLET_OBJECTIVE
from raycrafter.core.sct_design import CORRECTORS, SECONDARIES, SctDesign
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.style import section_label
from raycrafter.gui.telescope_sketch import (
    ASPHERE,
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
# The telescopes the dialog puts on the bench, by the sketch's name for them.
LIVE_KINDS: dict[str, InstrumentKind] = {REFRACTOR: refractor.KIND, SCT: sct.KIND}
NONE = "None"
CUSTOM = "Custom"
WIDTH = 233


class TelescopeDialog(QDialog):
    """The refractor's or the SCT's inputs, with the telescope designed from them; or a preview
    of the Hubble, which changes nothing.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    kind : str
        ``REFRACTOR``, ``SCT`` or ``HUBBLE``.
    inputs : mapping, optional
        For the refractor or the SCT, the inputs to start from (its kind's defaults if None).
    """

    def __init__(
        self,
        parent: QWidget | None,
        kind: str,
        inputs: Mapping[str, InstrumentInput] | None = None,
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        self.live_kind = LIVE_KINDS.get(kind)
        self.design: ObjectiveDesign | SctDesign | None = None
        self._start_inputs: dict[str, InstrumentInput] = {}
        if self.live_kind is not None:
            self._start_inputs = dict(self.live_kind.default_inputs() if inputs is None else inputs)
        self.setWindowTitle(kind if self.live_kind is not None else f"{kind} — preview")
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
        elif kind == SCT:
            self._sct_prescription_table()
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
            if self.live_kind is not None
            else "UI preview only. The drawing is schematic and the bench stays unchanged."
        )
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        footer.addWidget(hint)
        footer.addStretch()
        if self.live_kind is not None:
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
            # The SCT's inputs, as ``sct.KIND`` defines them.
            self.form.addRow(section_label("Mirrors and corrector"))
            self.aperture = self._spec_number("aperture_in", " in", 0.25)
            self.primary = self._spec_number("primary_ratio", "", 0.1)
            self.ratio = self._spec_number("focal_ratio", "", 0.5)
            self.back = self._spec_number("back_focus_mm", " mm", 5)
            self.field = self._spec_number("field_mm", " mm", 1)
            self.corrector = self._spec_choice("corrector", CORRECTORS)
            self.secondary = self._spec_choice("secondary", SECONDARIES)
            self._set_sct_inputs(self._start_inputs)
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

    def _spec_number(self, name: str, unit: str, step: float) -> QDoubleSpinBox:
        """A number box for the SCT's input ``name``, with its kind's label, limits and
        default."""
        spec = sct.KIND.input_spec(name)
        box = self._number(
            spec.label, float(spec.default), (spec.minimum, spec.maximum), unit, step
        )
        box.setDecimals(spec.decimals)
        box.setToolTip(spec.description)
        return box

    def _spec_choice(self, name: str, labels: Mapping[str, str]) -> CurrentFirstComboBox:
        """A drop-down for the SCT's choice ``name``: each choice's label, its name as data."""
        spec = sct.KIND.input_spec(name)
        box = drop_down(WIDTH)
        for choice in spec.choices:
            box.addItem(labels[choice], choice)
        box.setToolTip(spec.description)
        self.form.addRow(spec.label, box)
        return box

    def _set_sct_inputs(self, inputs: Mapping[str, InstrumentInput]) -> None:
        """Show these inputs in the SCT's boxes."""
        for name, box in self._sct_numbers().items():
            box.setValue(float(inputs[name]))
        self.corrector.setCurrentIndex(self.corrector.findData(inputs["corrector"]))
        self.secondary.setCurrentIndex(self.secondary.findData(inputs["secondary"]))

    def _sct_numbers(self) -> dict[str, QDoubleSpinBox]:
        """The SCT's number boxes, by input name."""
        return {
            "aperture_in": self.aperture,
            "primary_ratio": self.primary,
            "focal_ratio": self.ratio,
            "back_focus_mm": self.back,
            "field_mm": self.field,
        }

    def _set_refractor_inputs(self, inputs: Mapping[str, InstrumentInput]) -> None:
        """Show these inputs in the refractor's boxes."""
        self.objective.setCurrentIndex(self.objective.findData(inputs["objective"]))
        self.aperture.setValue(float(inputs["aperture_in"]))
        self.ratio.setValue(float(inputs["focal_ratio"]))
        self._suggested = OBJECTIVE_TYPES[str(inputs["objective"])].default_focal_ratio

    def input_values(self) -> dict[str, InstrumentInput]:
        """The refractor's or the SCT's inputs as the boxes show them, by name."""
        if self.kind == SCT:
            values: dict[str, InstrumentInput] = {
                name: box.value() for name, box in self._sct_numbers().items()
            }
            values["corrector"] = self.corrector.currentData()
            values["secondary"] = self.secondary.currentData()
            return values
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

    def _sct_prescription_table(self) -> None:
        """Lay out the SCT's parts, filled by ``_show_sct_prescription``."""
        self.form.addRow(section_label("Prescription"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        headings = ("Part", "Shape", "R (mm)", "⌀ (mm)", "Gap (mm)")
        for column, text in enumerate(headings):
            label = QLabel(text)
            label.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            grid.addWidget(label, 0, column)
        self.elements = []
        for row in range(1, 4):
            labels = [QLabel("—") for _ in headings]
            for column, label in enumerate(labels):
                grid.addWidget(label, row, column, Qt.AlignmentFlag.AlignCenter)
            self.elements.append(labels)
        self.form.addRow(grid)
        self.asphere = QLabel()
        self.asphere.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        self.form.addRow(self.asphere)

    def _show_sct_prescription(self, design: SctDesign | None) -> None:
        """Fill the SCT's table from the design (dashes for no design)."""
        rows = [] if design is None else sct.prescription_rows(design)
        for number, labels in enumerate(self.elements):
            if number < len(rows):
                part, shape, radius_mm, diameter_mm, gap_mm = rows[number]
                texts = [
                    part,
                    shape,
                    _radius_text(radius_mm),
                    f"{diameter_mm:.1f}",
                    f"{gap_mm:.1f}",
                ]
            else:
                texts = ["—"] * len(labels)
            for label, text in zip(labels, texts, strict=True):
                label.setText(text)
        self.asphere.setText("" if design is None else sct.asphere_text(design))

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
        elif self.kind == SCT:
            self._set_sct_inputs(self._start_inputs)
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
        design = self.design
        assert design is None or isinstance(design, SctDesign)
        return SketchOptions(
            self.kind,
            view,
            diameter,
            self.ratio.value() if design is None else design.focal_ratio,
            # The sketch knows the choices by their labels, and draws the designed primary.
            primary_ratio=self.primary.value() if design is None else design.primary_focal_ratio,
            secondary=self.secondary.currentText(),
            corrector=self.corrector.currentText(),
            back_focus=self.back.value() if design is None else design.back_focus_mm,
        )

    def _describe(self, options: SketchOptions) -> str:
        if self.kind == REFRACTOR:
            self.heading.setText(f"Refractor · {options.objective}")
            objective = self.design if isinstance(self.design, ObjectiveDesign) else None
            self._show_prescription(objective)
            if objective is None:
                return ""
            design = objective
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
        telescope = self.design if isinstance(self.design, SctDesign) else None
        self._show_sct_prescription(telescope)
        if telescope is None:
            return ""
        if options.secondary == FLAT:
            why = "The flat secondary keeps the primary's focal length and focus."
        elif options.secondary == REDESIGNED:
            why = (
                f"An f/{telescope.primary_focal_ratio:.2f} primary brings the focus behind it, "
                "with the convex design's tube."
            )
        elif options.corrector != ASPHERE:
            why = "A flat plate leaves the spheres' spherical aberration uncorrected."
        else:
            why = "The corrector corrects both spheres' spherical aberration."
        return (
            f"{why} Focus {sct.focus_text(telescope)}; {100 * telescope.obstruction_share:.0f} % "
            f"obstruction; RMS spot {telescope.rms_spot_um:.1f} µm on the axis in C, d and F."
        )

    def _design(self) -> str:
        """Design the telescope from the inputs (``self.design``, None if it cannot be made, or
        for a preview); the reason it cannot, or ""."""
        self.design = None
        if self.live_kind is None:
            return ""
        try:
            inputs = self.live_kind.checked_inputs(self.input_values())
            if self.kind == REFRACTOR:
                self.design = refractor.objective(inputs)
            else:
                self.design = sct.design(inputs)
        except ValueError as error:
            return str(error)
        return ""

    def refresh(self) -> None:
        """Update the artwork and readouts: for the refractor and the SCT from the telescope
        designed, for the preview from the dialog's settings."""
        problem = self._design()
        if self.ok_button is not None:
            self.ok_button.setEnabled(self.design is not None)
        options = self._options()
        self.sketch.options = options
        self.sketch.update()
        self.detail.setText(self._describe(options))
        diameter = options.aperture_inches * 25.4
        ratio = options.ratio
        focal: float | None = diameter * ratio
        if self.live_kind is not None:
            focal = None if self.design is None else self.design.focal_length_mm
            ratio = 0.0 if self.design is None else self.design.focal_ratio
        self.values["Aperture"].setText(f"{diameter:g} mm")
        self.values["Focal ratio"].setText(f"f/{ratio:.3g}" if focal else "—")
        self.values["Focal length"].setText(f"{focal:.5g} mm" if focal else "—")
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
        if isinstance(self.design, SctDesign) and self.design.focus_inside_tube:
            self.notice.setText(
                f"The focus is {sct.focus_text(self.design)}: no eyepiece can reach it."
            )
            return
        if selected == NONE or not focal:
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
