"""The form that designs a glass singlet and saves it as a user part (#368): round or
rectangular, spherical or cylindrical (#365).

It sits in the custom parts drawer (``custom_parts_panel``), below the saved parts, while the
"Add custom lens" tool is on. Every value is read into a ``SingletSpec``
(``raycrafter.core.singlet_design``) and the design shown below the boxes as it changes; "Save
part" saves it through the callback the form is given, and shows the reason if the part cannot
be saved (a name already taken, say).
"""

from __future__ import annotations

import math
from collections.abc import Callable

from PyQt6.QtWidgets import (
    QDoubleSpinBox,
    QLabel,
    QLineEdit,
    QPushButton,
    QWidget,
)

from raycrafter.core.materials import material_label
from raycrafter.core.singlet_design import (
    ASPHERE_LABELS,
    BEST_FORM,
    DEFAULT_MENISCUS_SHAPE_FACTOR,
    MENISCUS,
    NO_ASPHERE,
    SHAPE_LABELS,
    SINGLET_GLASSES,
    SingletDesign,
    SingletSpec,
    design_singlet,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.custom_parts_panel import grid_form, save_row
from raycrafter.gui.style import check_box

AUTO = "Auto"  # what a thickness box shows at 0: set by the rule
ROUND = "Round"  # what the width box shows at 0: a round lens
DROP_DOWN_MIN_CHARACTERS = 8
DEFAULT_FOCAL_LENGTH_MM = 100.0
DEFAULT_DIAMETER_MM = 25.4


class SingletForm(QWidget):
    """Asks for a singlet's focal length, size, glass, shape and asphere, shows the design,
    and saves it.

    Parameters
    ----------
    wavelength_nm : float
        The design wavelength to start with (the selected field's).
    save : callable
        Called with the spec and the name (None for the design's own) on "Save part"; raises
        ``ValueError`` with a reason if the part cannot be saved.
    parent : QWidget or None
        The widget the form belongs to.
    """

    def __init__(
        self,
        wavelength_nm: float,
        save: Callable[[SingletSpec, str | None], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.save = save
        self.design: SingletDesign | None = None

        self.name_box = QLineEdit()
        self.focal_length_box = _number_box(-1e5, 1e5, DEFAULT_FOCAL_LENGTH_MM, " mm")
        self.focal_length_box.setToolTip("Focal length (negative: diverging)")
        self.diameter_box = _number_box(0.1, 1000.0, DEFAULT_DIAMETER_MM, " mm")
        self.diameter_box.setToolTip("Diameter (of a rectangle: height)")
        self.width_box = _number_box(0.0, 1000.0, 0.0, " mm")
        self.width_box.setSpecialValueText(ROUND)
        self.width_box.setToolTip("Width of a rectangular lens, along its x")
        self.cylinder_box = check_box("Power in y only")
        self.cylinder_box.setToolTip("Cylindrical lens")
        self.glass_box = CurrentFirstComboBox()
        for glass in SINGLET_GLASSES:
            self.glass_box.addItem(material_label(glass), glass)
        self.wavelength_box = _number_box(100.0, 20000.0, wavelength_nm, " nm", decimals=1)
        self.wavelength_box.setToolTip("Design wavelength")
        self.shape_box = CurrentFirstComboBox()
        for shape, label in SHAPE_LABELS.items():
            self.shape_box.addItem(label, shape)
        self.shape_box.setCurrentIndex(self.shape_box.findData(BEST_FORM))
        self.shape_factor_box = _number_box(-100.0, 100.0, DEFAULT_MENISCUS_SHAPE_FACTOR, "")
        self.shape_factor_box.setToolTip("Coddington shape factor q, |q| > 1")
        self.asphere_box = CurrentFirstComboBox()
        for asphere, label in ASPHERE_LABELS.items():
            self.asphere_box.addItem(label, asphere)
        self.asphere_box.setToolTip("Aspheric front face")
        self.min_thickness_box = _thickness_box()
        self.min_thickness_box.setToolTip("Minimum thickness anywhere")
        self.centre_thickness_box = _thickness_box()
        self.centre_thickness_box.setToolTip("Centre thickness")
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)

        self.save_button = QPushButton("Save part")
        self.save_button.setToolTip("Save as a custom lens")
        self.save_button.clicked.connect(lambda _checked: self.save_part())
        self.name_box.returnPressed.connect(self.save_part)

        grid_form(
            self,
            [
                [("f =", self.focal_length_box), ("⌀ =", self.diameter_box)],
                [("Width", self.width_box), ("", self.cylinder_box)],
                [("Glass", self.glass_box), ("λ =", self.wavelength_box)],
                [("Shape", self.shape_box), ("q =", self.shape_factor_box)],
                [("Asphere", self.asphere_box)],
                [("Min. t", self.min_thickness_box), ("Centre t", self.centre_thickness_box)],
                [("", self.result_label)],
                [("Name", self.name_box)],
                [("", save_row(self.save_button))],
            ],
        )

        for box in (
            self.focal_length_box,
            self.diameter_box,
            self.width_box,
            self.wavelength_box,
            self.shape_factor_box,
            self.min_thickness_box,
            self.centre_thickness_box,
        ):
            box.valueChanged.connect(self.update_design)
        for drop_down in (self.glass_box, self.shape_box, self.asphere_box):
            drop_down.currentIndexChanged.connect(self.update_design)
        self.cylinder_box.toggled.connect(self.update_design)
        # The glass and asphere drop-downs are no wider than their box, not their longest
        # entry, so the form fits the drawer of a small window; the shape's shows its whole
        # text ("Best form (object at infinity)"), which the drawer has room for.
        for drop_down in (self.glass_box, self.asphere_box):
            drop_down.setSizeAdjustPolicy(
                CurrentFirstComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            drop_down.setMinimumContentsLength(DROP_DOWN_MIN_CHARACTERS)
        self.shape_box.setSizeAdjustPolicy(CurrentFirstComboBox.SizeAdjustPolicy.AdjustToContents)
        self.update_design()

    def spec(self) -> SingletSpec:
        """The singlet the boxes ask for."""
        shape = self.shape_box.currentData()
        return SingletSpec(
            focal_length_mm=self.focal_length_box.value(),
            diameter_mm=self.diameter_box.value(),
            glass=self.glass_box.currentData(),
            wavelength_nm=self.wavelength_box.value(),
            shape=shape,
            shape_factor=self.shape_factor_box.value() if shape == MENISCUS else None,
            asphere=self.asphere_box.currentData() or NO_ASPHERE,
            min_thickness_mm=self.min_thickness_box.value() or None,  # 0 is "Auto"
            centre_thickness_mm=self.centre_thickness_box.value() or None,
            cylinder=self.cylinder_box.isChecked(),
            width_mm=self.width_box.value() or None,  # 0 is a round lens
        )

    def update_design(self) -> None:
        """Design the singlet the boxes ask for, and show it, or why it cannot be made."""
        # Enabled, not shown or hidden, so that nothing else moves (CLAUDE.md).
        self.shape_factor_box.setEnabled(self.shape_box.currentData() == MENISCUS)
        try:
            self.design = design_singlet(self.spec())
        except ValueError as error:
            self.design = None
            self.result_label.setText(str(error))
            self.name_box.setPlaceholderText("")
        else:
            self.result_label.setText(design_text(self.design))
            self.name_box.setPlaceholderText(self.design.name)
        self.save_button.setEnabled(self.design is not None)

    def set_wavelength_nm(self, wavelength_nm: float) -> None:
        """Start the next design at this wavelength (the selected field's)."""
        self.wavelength_box.setValue(wavelength_nm)

    def save_part(self) -> bool:
        """Save the part and clear the name; else show why not. True if it was saved."""
        # A number typed but not yet applied (on macOS a clicked button takes no focus, so the
        # box keeps it and never applies its text) is applied first.
        for box in self.findChildren(QDoubleSpinBox):
            box.interpretText()
        try:
            self.save(self.spec(), self.name_box.text().strip() or None)
        except ValueError as error:
            self.result_label.setText(f"Not saved: {error}")
            return False
        self.name_box.clear()
        return True


def design_text(design: SingletDesign) -> str:
    """The design's numbers, in a few lines."""
    front, back = design.surfaces
    lines = [
        f"R1 = {_radius_text(front.radius)}, R2 = {_radius_text(back.radius)}, "
        f"n = {design.refractive_index:.4f}, q = {design.shape_factor:.3f}",
        f"Centre {design.centre_thickness_mm:.2f} mm, edge {design.edge_thickness_mm:.2f} mm, "
        f"back focal length {design.back_focal_length_mm:.2f} mm",
    ]
    if not front.is_spherical:
        lines.append(f"Front conic k = {front.conic:.4f}")
    if design.spec.cylinder:
        lines.append("A cylinder: these are of its y-z section; it has no power in x")
    if math.isfinite(design.rms_spot_um):
        spot = "< 0.001" if design.rms_spot_um < 0.001 else f"{design.rms_spot_um:.3g}"
        lines.append(f"On-axis RMS spot at the paraxial focus: {spot} µm")
    else:
        lines.append("Rays near the rim are lost: the lens is too strong for its diameter")
    return "\n".join(lines)


def _radius_text(radius_mm: float) -> str:
    """A radius in mm, or "flat"."""
    return "flat" if math.isinf(radius_mm) else f"{radius_mm:.2f} mm"


def _number_box(
    minimum: float, maximum: float, value: float, suffix: str, decimals: int = 2
) -> QDoubleSpinBox:
    """A number box that applies its value once typing is done."""
    box = QDoubleSpinBox()
    box.setRange(minimum, maximum)
    box.setDecimals(decimals)
    box.setValue(value)
    box.setSuffix(suffix)
    box.setKeyboardTracking(False)
    return box


def _thickness_box() -> QDoubleSpinBox:
    """A thickness box that shows "Auto" at 0: set by the rule."""
    box = _number_box(0.0, 500.0, 0.0, " mm")
    box.setSpecialValueText(AUTO)
    return box
