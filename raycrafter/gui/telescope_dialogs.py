"""Telescope dialogs (#419–422): the inputs of the refractor, the SCT and the Hubble.

The refractor (#420), the Schmidt-Cassegrain (SCT, #421) and the Hubble Space Telescope (#422)
are live instruments: the dialog asks for their inputs (``raycrafter.core.refractor``,
``raycrafter.core.sct``, ``raycrafter.core.hubble``), shows the telescope designed from them (its
prescription, focal length and focus) and, on OK, the Instruments menu puts it on the bench
(``gui.instrument_actions``).

The viewing controls are the ``EyepieceControl`` every telescope shares (#419): the eyepiece, its
view and size are inputs of the instrument, put on the bench with it.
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
from raycrafter.core import eyepieces, hubble, refractor, sct
from raycrafter.core.hubble_design import MIRRORS, HubbleDesign
from raycrafter.core.instrument_kinds import InstrumentKind, TelescopeOptics
from raycrafter.core.objective_design import OBJECTIVE_TYPES, ObjectiveDesign
from raycrafter.core.objective_design import TRIPLET as TRIPLET_OBJECTIVE
from raycrafter.core.sct_design import CORRECTORS, SECONDARIES, SctDesign
from raycrafter.core.state import InstrumentInput
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.eyepiece_control import EyepieceControl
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

# The telescopes the dialog puts on the bench, by the sketch's name for them.
LIVE_KINDS: dict[str, InstrumentKind] = {
    REFRACTOR: refractor.KIND,
    SCT: sct.KIND,
    HUBBLE: hubble.KIND,
}
WIDTH = 233
# The sketch's names for the views, by the eyepiece inputs' view.
SKETCH_VIEWS = {
    eyepieces.FOCAL_PLANE: FOCAL_PLANE,
    eyepieces.EYEPIECE_VIEW: EYEPIECE,
    eyepieces.EYE_VIEW: EYE,
}


class TelescopeDialog(QDialog):
    """The refractor's, the SCT's or the Hubble's inputs, with the telescope designed from them.

    Parameters
    ----------
    parent : QWidget or None
        The window it belongs to.
    kind : str
        ``REFRACTOR``, ``SCT`` or ``HUBBLE``.
    inputs : mapping, optional
        The inputs to start from (its kind's defaults if None).
    """

    def __init__(
        self,
        parent: QWidget | None,
        kind: str,
        inputs: Mapping[str, InstrumentInput] | None = None,
    ) -> None:
        super().__init__(parent)
        self.kind = kind
        if kind not in LIVE_KINDS:
            raise ValueError(kind)
        self.live_kind = LIVE_KINDS[kind]
        self.design: ObjectiveDesign | SctDesign | HubbleDesign | None = None
        self._start_inputs = dict(self.live_kind.default_inputs() if inputs is None else inputs)
        self.setWindowTitle(kind)
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.form.setVerticalSpacing(9)
        self.form.setHorizontalSpacing(10)
        self._instrument_inputs()
        self.form.addRow(section_label("Viewing"))
        # None of the telescopes has a barrel input of its own.
        self.eyepiece_control = EyepieceControl(with_barrel=True)
        self.eyepiece_control.set_values(self._start_inputs)
        self.form.addRow(self.eyepiece_control)

        if kind == REFRACTOR:
            self._prescription_table()
        elif kind == SCT:
            self._parts_table(("Part", "Shape", "R (mm)", "⌀ (mm)", "Gap (mm)"), 3)
        else:
            self._parts_table(("Part", "R (mm)", "Conic", "⌀ (mm)", "Gap (mm)"), 2)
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
        hint = QLabel("The drawing is schematic.")
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        footer.addWidget(hint)
        footer.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Reset
            | QDialogButtonBox.StandardButton.Cancel
            | QDialogButtonBox.StandardButton.Ok
        )
        buttons.accepted.connect(self.accept)
        self.ok_button = buttons.button(QDialogButtonBox.StandardButton.Ok)
        buttons.button(QDialogButtonBox.StandardButton.Reset).setAutoDefault(False)
        buttons.rejected.connect(self.reject)
        buttons.button(QDialogButtonBox.StandardButton.Reset).clicked.connect(self._reset)
        footer.addWidget(buttons)
        layout.addLayout(footer)
        own_boxes = self.eyepiece_control.findChildren(QWidget)
        self._defaults = [
            (box, box.currentData())
            for box in self.findChildren(CurrentFirstComboBox)
            if box not in own_boxes
        ]
        self._numbers = [
            (box, box.value()) for box in self.findChildren(QDoubleSpinBox) if box not in own_boxes
        ]
        for box, _ in self._numbers:
            box.valueChanged.connect(self.refresh)
        for choice, _ in self._defaults:
            choice.currentIndexChanged.connect(self.refresh)
        self.eyepiece_control.changed.connect(self.refresh)
        self.refresh()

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
        else:
            # The Hubble's one input, as ``hubble.KIND`` defines it; no COSTAR, no atmosphere.
            self.form.addRow(section_label("Ritchey–Chrétien"))
            self.mirror = self._spec_choice("mirror", MIRRORS)
            self.form.addRow("Atmosphere", QLabel("None"))
            self._set_hubble_inputs(self._start_inputs)

    def _spec_number(self, name: str, unit: str, step: float) -> QDoubleSpinBox:
        """A number box for the input ``name`` of this dialog's kind, with its label, limits and
        default."""
        spec = self.live_kind.input_spec(name)
        box = self._number(
            spec.label, float(spec.default), (spec.minimum, spec.maximum), unit, step
        )
        box.setDecimals(spec.decimals)
        box.setToolTip(spec.description)
        return box

    def _spec_choice(self, name: str, labels: Mapping[str, str]) -> CurrentFirstComboBox:
        """A drop-down for this kind's choice ``name``: each choice's label, its name as data."""
        spec = self.live_kind.input_spec(name)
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

    def _set_hubble_inputs(self, inputs: Mapping[str, InstrumentInput]) -> None:
        """Show these inputs in the Hubble's box."""
        self.mirror.setCurrentIndex(self.mirror.findData(inputs["mirror"]))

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
        """The telescope's inputs as the boxes show them, by name."""
        if self.kind == HUBBLE:
            values: dict[str, InstrumentInput] = {"mirror": self.mirror.currentData()}
        elif self.kind == SCT:
            values = {name: box.value() for name, box in self._sct_numbers().items()}
            values["corrector"] = self.corrector.currentData()
            values["secondary"] = self.secondary.currentData()
        else:
            values = {
                "objective": self.objective.currentData(),
                "aperture_in": self.aperture.value(),
                "focal_ratio": self.ratio.value(),
            }
        return {**values, **self.eyepiece_control.values()}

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
        # Room for the widest content of any objective type, so that changing the type moves
        # nothing: the glasses of every type, a long radius and long thicknesses; a fifth more
        # than a Mac needs, for Linux's wider serif.
        glasses = [glass for kind in OBJECTIVE_TYPES.values() for glass in kind.glasses]
        widest_texts = (["3"], glasses, ["−12345.6"], ["−12345.6"], ["0000.00"], ["0000.00"])
        metrics = self.fontMetrics()
        for column, (heading, texts) in enumerate(zip(headings, widest_texts, strict=True)):
            widest = max(metrics.horizontalAdvance(text) for text in [heading, *texts])
            grid.setColumnMinimumWidth(column, round(1.2 * widest))
        for label in self.elements[-1]:
            policy = label.sizePolicy()
            policy.setRetainSizeWhenHidden(True)
            label.setSizePolicy(policy)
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

    def _parts_table(self, headings: tuple[str, ...], row_count: int) -> None:
        """Lay out a mirror telescope's parts, filled by its ``_show_..._prescription``; below
        it a line of notes."""
        self.form.addRow(section_label("Prescription"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        for column, text in enumerate(headings):
            label = QLabel(text)
            label.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            grid.addWidget(label, 0, column)
        self.elements = []
        for row in range(1, row_count + 1):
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

    def _show_hubble_prescription(self, design: HubbleDesign | None) -> None:
        """Fill the Hubble's table from the design (dashes for no design)."""
        rows = [] if design is None else hubble.prescription_rows(design)
        for number, labels in enumerate(self.elements):
            if number < len(rows):
                part, radius_mm, conic, diameter_mm, gap_mm = rows[number]
                texts = [
                    part,
                    _radius_text(radius_mm),
                    f"{conic:.7f}",
                    f"{diameter_mm:.0f}",
                    f"{gap_mm:.1f}",
                ]
            else:
                texts = ["—"] * len(labels)
            for label, text in zip(labels, texts, strict=True):
                label.setText(text)
        self.asphere.setText("" if design is None else hubble.source_text())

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
        self.eyepiece_control.set_values(self._start_inputs)
        if self.kind == REFRACTOR:
            self._set_refractor_inputs(self._start_inputs)
        elif self.kind == SCT:
            self._set_sct_inputs(self._start_inputs)
        else:
            self._set_hubble_inputs(self._start_inputs)
        self.refresh()

    def _options(self) -> SketchOptions:
        view = SKETCH_VIEWS[eyepieces.view_of(self.eyepiece_control.values())]
        if self.kind == HUBBLE:
            ratio = 24.0 if self.design is None else self.design.focal_ratio
            return SketchOptions(
                self.kind,
                view,
                hubble.APERTURE_MM / 25.4,
                ratio,
                mirror=self.mirror.currentText(),  # the sketch knows the choices by label
            )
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
            telescope_design = self.design if isinstance(self.design, HubbleDesign) else None
            self._show_hubble_prescription(telescope_design)
            if telescope_design is None:
                return ""
            if options.mirror == ORIGINAL:
                mirror = "The original primary has spherical aberration."
            else:
                mirror = "The primary has its intended figure."
            return (
                f"{mirror} No COSTAR optics, no atmosphere. Focus "
                f"{telescope_design.back_focus_mm:.0f} mm behind the primary; "
                f"RMS wavefront {telescope_design.rms_wavefront_nm:.0f} nm on the axis."
            )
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
        """Design the telescope from the inputs (``self.design``, None if it cannot be made); the
        reason it cannot, or ""."""
        self.design = None
        try:
            inputs = self.live_kind.checked_inputs(self.input_values())
            if self.kind == REFRACTOR:
                self.design = refractor.objective(inputs)
            elif self.kind == HUBBLE:
                self.design = hubble.design(inputs)
            else:
                self.design = sct.design(inputs)
        except ValueError as error:
            return str(error)
        return ""

    def refresh(self) -> None:
        """Update the artwork and readouts from the telescope designed from the inputs."""
        problem = self._design()
        self.ok_button.setEnabled(self.design is not None)
        options = self._options()
        self.sketch.options = options
        self.sketch.update()
        self.detail.setText(self._describe(options))
        diameter = options.aperture_inches * 25.4
        focal: float | None = None if self.design is None else self.design.focal_length_mm
        ratio = 0.0 if self.design is None else self.design.focal_ratio
        self.values["Aperture"].setText(f"{diameter:g} mm")
        self.values["Focal ratio"].setText(f"f/{ratio:.3g}" if focal else "—")
        self.values["Focal length"].setText(f"{focal:.5g} mm" if focal else "—")
        self.eyepiece_control.set_telescope_focal_length(focal)
        for name in ("Magnification", "True field", "Exit pupil"):
            self.values[name].setText("—")
        self.notice.setText(problem)
        if isinstance(self.design, SctDesign) and self.design.focus_inside_tube:
            self.eyepiece_control.readout([])
            self.notice.setText(
                f"The focus is {sct.focus_text(self.design)}: no eyepiece can reach it."
            )
            return
        if not focal:
            self.eyepiece_control.readout([])
            return
        lit_mm = self.design.field_diameter_mm if isinstance(self.design, SctDesign) else None
        scope = TelescopeOptics(focal_length_mm=focal, aperture_mm=diameter, lit_field_mm=lit_mm)
        results = eyepieces.readout(scope, self.eyepiece_control.values())
        self.eyepiece_control.readout(results)
        figures = {result.name: result for result in results}
        for name, key in (
            ("Magnification", "magnification"),
            ("True field", "true_field_deg"),
            ("Exit pupil", "exit_pupil_mm"),
        ):
            if key in figures:
                result = figures[key]
                if key == "magnification":
                    text = f"{eyepieces.power_text(result.value)}×"
                else:
                    text = f"{result.value:.3g}{'' if result.unit == '°' else ' '}{result.unit}"
                self.values[name].setText(text)


def _radius_text(radius_mm: float) -> str:
    """A radius for the table: "∞" for a flat surface."""
    return "∞" if math.isinf(radius_mm) else f"{radius_mm:.1f}"
