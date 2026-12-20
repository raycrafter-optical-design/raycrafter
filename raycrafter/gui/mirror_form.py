"""The form that designs a curved mirror and saves it as a user part (#368).

It sits in the custom parts drawer (``custom_parts_panel``), below the saved mirrors, while the
"Add custom mirror" tool is on. Every value is read into a ``MirrorSpec``
(``raycrafter.core.mirror_design``) and the mirror's numbers shown below the boxes as they
change; "Save part" saves it through the callback the form is given, and shows the reason if
the part cannot be saved.
"""

from __future__ import annotations

from collections.abc import Callable

from PyQt6.QtWidgets import QCheckBox, QDoubleSpinBox, QLabel, QLineEdit, QPushButton, QWidget

from raycrafter.core.fold_mirrors import CONIC_RANGE
from raycrafter.core.mirror_design import (
    CONIC,
    DEFAULT_OFF_AXIS_DEG,
    FACE_LABELS,
    OFF_AXIS,
    SPHERE,
    MirrorSpec,
    design_mirror,
    parent_focal_length_mm,
    rim_sag_mm,
)
from raycrafter.core.off_axis_parabola import OFF_AXIS_RANGE_DEG
from raycrafter.core.state import PlacedMirror
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.custom_parts_panel import grid_form, save_row

DEFAULT_FOCAL_LENGTH_MM = 100.0
DEFAULT_DIAMETER_MM = 25.4
FOCAL_LENGTH_LABEL = {False: "f =", True: "RFL ="}  # by whether it is an off-axis parabola


class MirrorForm(QWidget):
    """Asks for a mirror's focal length, diameter and face, shows the mirror, and saves it.

    Parameters
    ----------
    save : callable
        Called with the spec and the name (None for the mirror's own) on "Save part"; raises
        ``ValueError`` with a reason if the part cannot be saved.
    parent : QWidget or None
        The widget the form belongs to.
    """

    def __init__(
        self,
        save: Callable[[MirrorSpec, str | None], object],
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.save = save
        self.mirror: PlacedMirror | None = None

        self.name_box = QLineEdit()
        self.save_button = QPushButton("Save part")
        self.save_button.setToolTip("Save as a custom mirror")
        self.save_button.clicked.connect(lambda _checked: self.save_part())
        self.name_box.returnPressed.connect(self.save_part)
        self.focal_length_box = _number_box(-1e5, 1e5, DEFAULT_FOCAL_LENGTH_MM, " mm")
        self.focal_length_box.setToolTip("Focal length (negative: convex)")
        self.focal_length_label = QLabel(FOCAL_LENGTH_LABEL[False])  # RFL for an OAP
        self.diameter_box = _number_box(0.1, 3000.0, DEFAULT_DIAMETER_MM, " mm")
        self.diameter_box.setToolTip("Diameter")
        self.face_box = CurrentFirstComboBox()
        for face, label in FACE_LABELS.items():
            self.face_box.addItem(label, face)
        # A sphere, as for scripts and agents (``MirrorSpec``) and the mirror tool.
        self.face_box.setCurrentIndex(self.face_box.findData(SPHERE))
        self.face_box.setToolTip("Shape of the face")
        self.conic_box = _number_box(*CONIC_RANGE, 0.0, "", decimals=4)
        self.conic_box.setToolTip("Conic constant K")
        self.angle_box = _number_box(*OFF_AXIS_RANGE_DEG, DEFAULT_OFF_AXIS_DEG, "°", decimals=1)
        self.angle_box.setToolTip("Off-axis angle")
        self.collimates_box = QCheckBox("Collimates")
        self.collimates_box.setToolTip("Focus to parallel beam")
        self.result_label = QLabel()
        self.result_label.setWordWrap(True)

        grid_form(
            self,
            [
                [(self.focal_length_label, self.focal_length_box), ("⌀ =", self.diameter_box)],
                [("Face", self.face_box), ("K =", self.conic_box)],
                [("Angle", self.angle_box), ("", self.collimates_box)],
                [("", self.result_label)],
                [("Name", self.name_box)],
                [("", save_row(self.save_button))],
            ],
        )
        for box in (self.focal_length_box, self.diameter_box, self.conic_box, self.angle_box):
            box.valueChanged.connect(self.update_design)
        self.face_box.currentIndexChanged.connect(self.update_design)
        self.collimates_box.toggled.connect(self.update_design)
        self.update_design()

    def spec(self) -> MirrorSpec:
        """The mirror the boxes ask for."""
        return MirrorSpec(
            focal_length_mm=self.focal_length_box.value(),
            diameter_mm=self.diameter_box.value(),
            face=self.face_box.currentData(),
            conic=self.conic_box.value(),
            off_axis_deg=self.angle_box.value(),
            collimates=self.collimates_box.isChecked(),
        )

    def update_design(self) -> None:
        """Design the mirror the boxes ask for, and show it, or why it cannot be made."""
        face = self.face_box.currentData()
        # Enabled, not shown or hidden, so that nothing else moves (CLAUDE.md).
        self.conic_box.setEnabled(face == CONIC)
        for widget in (self.angle_box, self.collimates_box):
            widget.setEnabled(face == OFF_AXIS)
        self.focal_length_label.setText(FOCAL_LENGTH_LABEL[face == OFF_AXIS])
        try:
            self.mirror = design_mirror(self.spec())
        except ValueError as error:
            self.mirror = None
            self.result_label.setText(str(error))
            self.name_box.setPlaceholderText("")
        else:
            self.result_label.setText(mirror_text(self.mirror))
            self.name_box.setPlaceholderText(self.mirror.label)
        self.save_button.setEnabled(self.mirror is not None)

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


def mirror_text(mirror: PlacedMirror) -> str:
    """The mirror's numbers, in a line or two."""
    focal_ratio = abs(mirror.focal_length_mm) / mirror.diameter_mm
    if mirror.is_off_axis:
        return (
            f"Parent focal length {parent_focal_length_mm(mirror):.2f} mm, conic -1; "
            f"turns the light by {mirror.off_axis_deg:g}°, f/{focal_ratio:.2f}"
        )
    radius_mm = mirror.radius_mm or 0.0  # a designed mirror is always curved
    return (
        f"R = {radius_mm:.2f} mm, K = {mirror.conic:g}, f/{focal_ratio:.2f}\n"
        f"Rim {abs(rim_sag_mm(mirror)):.3f} mm deep"
    )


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
