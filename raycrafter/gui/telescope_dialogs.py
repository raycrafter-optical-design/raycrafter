"""Interactive telescope previews (#419–422). No optical model or instrument builder.

The readouts use nominal settings to preview the layout. No glass prescription,
optimisation, ray trace, eyepiece design or image simulation is performed.
"""

from __future__ import annotations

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
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.newtonian_preview import section_label
from raycrafter.gui.telescope_sketch import (
    ACHROMAT,
    ASPHERE,
    CONVEX,
    DOUBLET,
    EYE,
    EYEPIECE,
    FLAT,
    FOCAL_PLANE,
    HUBBLE,
    ORIGINAL,
    REDESIGNED,
    REFRACTOR,
    SCT,
    TRIPLET,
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
    """Try telescope and eyepiece controls without changing the open design."""

    def __init__(self, parent: QWidget | None, kind: str) -> None:
        super().__init__(parent)
        self.kind = kind
        self.setWindowTitle(f"{kind} — preview")
        self.form = QFormLayout()
        self.form.setLabelAlignment(Qt.AlignmentFlag.AlignLeft)
        self.form.setVerticalSpacing(9)
        self.form.setHorizontalSpacing(10)
        self._instrument_inputs()
        self.form.addRow(section_label("Viewing"))
        self.view = self._choice("View", (FOCAL_PLANE, EYEPIECE, EYE))
        self.barrel = self._choice("Barrel", ("1.25 inch", "2 inch"))
        self.design = self._choice("Eyepiece type", tuple(EXAMPLE_FIELDS))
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
        hint = QLabel("UI preview only. The drawing is schematic and the bench stays unchanged.")
        hint.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
        footer.addWidget(hint)
        footer.addStretch()
        buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Reset | QDialogButtonBox.StandardButton.Close
        )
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
            self.form.addRow(section_label("Objective"))
            self.objective = self._choice("Lens type", (ACHROMAT, DOUBLET, TRIPLET))
            self.aperture = self._number("Aperture", 4, (2, 12), " in", 0.25)
            self.ratio = self._number("Focal ratio", 10, (4, 10))
            self.objective.currentIndexChanged.connect(self._suggest_ratio)
            self._suggested = 10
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

    def _prescription_table(self) -> None:
        """Lay out the glass and surface data awaiting a future prescription."""
        self.form.addRow(section_label("Objective prescription"))
        grid = QGridLayout()
        grid.setHorizontalSpacing(12)
        for column, text in enumerate(("Lens", "Glass", "R₁ (mm)", "R₂ (mm)", "Thick. (mm)")):
            label = QLabel(text)
            label.setStyleSheet(f"color: {palette.TEXT_SECONDARY};")
            grid.addWidget(label, 0, column)
        self.elements = []
        for row in range(1, 4):
            labels = [QLabel(str(row))] + [QLabel("—") for _ in range(4)]
            for column, label in enumerate(labels):
                grid.addWidget(label, row, column, Qt.AlignmentFlag.AlignCenter)
            self.elements.append(labels)
        self.form.addRow(grid)

    def _suggest_ratio(self) -> None:
        suggested = 10 if self.objective.currentData() == ACHROMAT else 7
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
            self._suggested = 10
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
                objective=self.objective.currentData(),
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
            for label in self.elements[-1]:
                label.setVisible(options.objective == TRIPLET)
            return "Lens shapes are illustrative. Glass and surface data need a prescription."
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

    def refresh(self) -> None:
        """Update the artwork and illustrative readouts using only dialog state."""
        options = self._options()
        self.sketch.options = options
        self.sketch.update()
        self.detail.setText(self._describe(options))
        diameter = options.aperture_inches * 25.4
        ratio = options.primary_ratio if options.secondary == FLAT else options.ratio
        focal = diameter * ratio if options.secondary != REDESIGNED else None
        self.values["Aperture"].setText(f"{diameter:g} mm")
        self.values["Focal ratio"].setText(f"f/{ratio:g}" if focal else "—")
        self.values["Focal length"].setText(f"{focal:g} mm" if focal else "—")
        for length in FOCAL_LENGTHS:
            suffix = f"  ·  {focal / length:.0f}×" if focal else ""
            label = f"{length} mm {self.design.currentData()}{suffix}"
            self.eyepiece.setItemText(self.eyepiece.findData(length), label)
        selected = self.eyepiece.currentData()
        self.custom.setEnabled(selected == CUSTOM)
        for name in ("Magnification", "True field", "Exit pupil"):
            self.values[name].setText("—")
        self.notice.clear()
        self.values["True field"].setToolTip("")
        if selected == NONE or not focal:
            return
        if options.secondary == FLAT:
            self.notice.setText("No external focus for this eyepiece.")
            return
        eyepiece_mm = self.custom.value() if selected == CUSTOM else float(selected)
        power = focal / eyepiece_mm
        pupil = diameter / power
        apparent = EXAMPLE_FIELDS[self.design.currentData()]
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
