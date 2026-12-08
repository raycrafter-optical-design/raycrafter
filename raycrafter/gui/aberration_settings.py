"""The aberrations of a paraxial lens (#323), in a panel that drops down from the context bar.

The paraxial lens's page of the context bar has an "Aberrations" button. It opens this panel:
a check box that makes the lens a paraxial lens with aberrations, its full field, and a slider
for each of the five Seidel terms, in waves at the selected field's wavelength. Beside field
curvature (W220, sagittal) it shows the Petzval part, W220 - W222 / 2, and below the sliders
the lens's own Seidel sums S1 to S5 in mm, as Zemax gives them. The physics is
``raycrafter.core.aberrated_lens``; the panel only shows and sets a ``LensAberrations``.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QCheckBox, QGridLayout, QLabel, QVBoxLayout, QWidget

from raycrafter.core.aberrated_lens import (
    TERM_NAMES,
    TERM_TITLES,
    from_waves,
    petzval_um,
    seidel_sums_mm,
    waves,
)
from raycrafter.core.state import DEFAULT_WAVELENGTH_NM, LensAberrations
from raycrafter.gui.bar_controls import BOX_HEIGHT_PX, RIGHT_ALIGNED, group, number_box
from raycrafter.gui.scaled_slider import CentredSlider

SLIDER_MAXIMUM_WAVES = 5.0  # each slider's ends; the box takes more
BOX_LIMIT_WAVES = 1000.0
FULL_FIELD_LIMITS_DEG = (0.1, 89.9)
PANEL_MARGIN_PX = 10

TOOLTIP = (
    "A perfect thin lens plus the five Seidel terms, for teaching: W = W040 ρ⁴ + W131 H ρ³ cos θ "
    "+ W222 H² ρ² cos² θ + W220 H² ρ² + W311 H³ ρ cos θ, in waves at the lens's rim (ρ = 1) and "
    "full field (H = 1). H is the tangent of the light's field angle over the full field's, "
    "seen from the lens's centre: a collimated beam's own angle, or the angle of the point the "
    "light comes from or converges on, so the axial beam has H = 0 even behind another lens. θ "
    "is measured from the field's direction. Each ray is bent by the gradient of W.\n\n"
    "The Seidel analysis reads the terms back when this lens is the stop, the light fills it "
    "and the largest field is the full field. Otherwise they mix (the stop shift). Two such "
    "lenses in contact with opposite terms cancel.\n\n"
    "The terms add; spot size, RMS wavefront and Strehl ratio do not. The terms are kept as "
    "lengths, so they are fewer waves at longer wavelengths."
)
TERM_TOOLTIPS = {
    "W040": "Spherical aberration (waves at the rim). Positive: the rim focuses short, as for "
    "a simple positive lens.",
    "W131": "Coma (waves at the rim and the full field).",
    "W222": "Astigmatism (waves at the rim and the full field).",
    "W220": "Field curvature, sagittal (waves at the rim and the full field). Its Petzval part "
    "is W220 - W222 / 2.",
    "W311": "Distortion (waves at the rim and the full field).",
}


class AberrationSettings(QWidget):
    """Whether a paraxial lens has aberrations, and if so its full field and five terms.

    Signals
    -------
    aberrations_changed(object)
        The user changed a setting: the new ``LensAberrations``, or None for a plain paraxial
        lens.
    drag_finished
        A slider's handle was released.
    """

    aberrations_changed = pyqtSignal(object)
    drag_finished = pyqtSignal()

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("aberrationSettings")
        self.wavelength_nm = DEFAULT_WAVELENGTH_NM  # the waves shown are of this wavelength

        self.enabled_box = QCheckBox("Add Seidel aberrations")
        self.enabled_box.setToolTip(TOOLTIP)
        self.full_field = number_box(82, FULL_FIELD_LIMITS_DEG, 1, " °")
        self.full_field.setToolTip("The field angle at which H = 1 (the full field)")
        self.wavelength_label = QLabel()

        self.sliders: dict[str, CentredSlider] = {}
        grid = QGridLayout()
        grid.setContentsMargins(0, 0, 0, 0)
        grid.setHorizontalSpacing(6)
        for row, name in enumerate(TERM_NAMES):
            slider = CentredSlider(
                SLIDER_MAXIMUM_WAVES,
                (-BOX_LIMIT_WAVES, BOX_LIMIT_WAVES),
                suffix=" λ",
                decimals=2,
            )
            slider.box.setFixedHeight(BOX_HEIGHT_PX)
            slider.box.setAlignment(RIGHT_ALIGNED)
            slider.setToolTip(TERM_TOOLTIPS[name])
            slider.value_changed.connect(lambda _value: self._emit_change())
            slider.drag_finished.connect(self.drag_finished.emit)
            self.sliders[name] = slider
            label = QLabel(f"{name} {TERM_TITLES[name]} =")
            label.setToolTip(TERM_TOOLTIPS[name])
            grid.addWidget(label, row, 0)
            grid.addWidget(slider, row, 1)
        self.petzval_label = QLabel()
        self.petzval_label.setToolTip("The Petzval part of the field curvature: W220 - W222 / 2")
        grid.addWidget(self.petzval_label, TERM_NAMES.index("W220"), 2)
        self.sums_label = QLabel()
        self.sums_label.setToolTip("The lens's own Seidel sums, as Zemax gives them (mm)")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(*[PANEL_MARGIN_PX] * 4)
        layout.addWidget(self.enabled_box)
        layout.addWidget(group(group("full field =", self.full_field), self.wavelength_label))
        layout.addLayout(grid)
        layout.addWidget(self.sums_label)

        self.enabled_box.toggled.connect(lambda _checked: self._emit_change())
        self.full_field.valueChanged.connect(lambda _value: self._emit_change())
        self.show_aberrations(None, DEFAULT_WAVELENGTH_NM)

    def aberrations(self) -> LensAberrations | None:
        """What the panel shows: None while the box is not ticked."""
        if not self.enabled_box.isChecked():
            return None
        coefficients = {name: slider.value() for name, slider in self.sliders.items()}
        return from_waves(coefficients, self.full_field.value(), self.wavelength_nm)

    def show_aberrations(self, aberrations: LensAberrations | None, wavelength_nm: float) -> None:
        """Show a lens's aberrations (None: a plain paraxial lens), in waves of
        ``wavelength_nm``, without emitting ``aberrations_changed``."""
        self.wavelength_nm = wavelength_nm
        shown = LensAberrations() if aberrations is None else aberrations
        widgets = [self.enabled_box, self.full_field]
        for widget in widgets:
            widget.blockSignals(True)
        self.enabled_box.setChecked(aberrations is not None)
        self.full_field.setValue(shown.full_field_deg)
        for widget in widgets:
            widget.blockSignals(False)
        for name, length in zip(TERM_NAMES, shown.coefficients_um()):
            self.sliders[name].set_value(waves(length, wavelength_nm))
        self.wavelength_label.setText(f"terms in waves (λ) at {wavelength_nm:g} nm")
        self._show_derived(aberrations)

    def is_dragging(self) -> bool:
        """True while the mouse holds one of the sliders."""
        return any(slider.is_dragging() for slider in self.sliders.values())

    def _emit_change(self) -> None:
        aberrations = self.aberrations()
        self._show_derived(aberrations)
        self.aberrations_changed.emit(aberrations)

    def _show_derived(self, aberrations: LensAberrations | None) -> None:
        """Enable the settings with the box ticked, and show the Petzval term and the sums."""
        for widget in (self.full_field, *self.sliders.values()):
            widget.setEnabled(aberrations is not None)
        if aberrations is None:
            self.petzval_label.setText("")
            self.sums_label.setText("A plain paraxial lens: no aberrations")
            return
        petzval = waves(petzval_um(aberrations), self.wavelength_nm)
        self.petzval_label.setText(f"Petzval {petzval:+.2f} λ")
        sums = [
            f"S{numeral} {value:+.2e}"
            for numeral, value in zip(("I", "II", "III", "IV", "V"), seidel_sums_mm(aberrations))
        ]
        # Two lines: on one the label is wider than the sliders and the panel cuts it off.
        self.sums_label.setText(f"Seidel sums (mm): {'  '.join(sums[:3])}\n{'  '.join(sums[3:])}")
