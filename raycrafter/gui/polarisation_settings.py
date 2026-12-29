"""The context bar's controls for a wave plate or polariser (#592), selected or being placed.

What it is, the angle of its axis, its design wavelength or extinction ratio (which take turns in one
slot, so that changing the kind moves nothing else), its size, glass and coating. A plate the light
meets again on the way back shows the same settings: it is one part. What can be made is decided by
``raycrafter.core.polarisation_plates``; ``gui.polarisation_actions`` acts on the changes.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QStackedWidget, QWidget

from raycrafter.core.materials import PLATE_MATERIALS
from raycrafter.core.polarisation_parts import part_of
from raycrafter.core.polarisation_plates import KIND_NAMES, WAVELENGTH_RANGE_NM, is_wave_plate
from raycrafter.core.state import PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.aperture_settings import show_value
from raycrafter.gui.bar_controls import (
    HALF_TURN_DEG,
    DirectionBox,
    drop_down,
    group,
    number_box,
    page_row,
    show_coating,
)
from raycrafter.gui.cube_settings import NARROW_COATING_BOX_WIDTH_PX
from raycrafter.gui.material_choice import MaterialChoice
from raycrafter.gui.window_settings import SIZE_RANGE_MM, THICKNESS_RANGE_MM
from raycrafter.lenscatalog.catalog import UNCOATED

KIND_BOX_WIDTH_PX = 146  # holds "Quarter-wave plate", with room for Linux's wider serif
AXIS_BOX_WIDTH_PX = 78  # holds "179.9°"
MADE_FOR_BOX_WIDTH_PX = 92  # holds "20000 nm"
SIZE_BOX_WIDTH_PX = 84
MATERIAL_BOX_WIDTH_PX = 130
COATING_BOX_WIDTH_PX = 118  # the list and the tooltip show the names whole
AXIS_STEP_DEG = 5.0
EXTINCTION_RANGE = (2.0, 1e7)
WAVE_PLATE_PAGE, POLARISER_PAGE = 0, 1


class PolarisationPlateSettings(QWidget):
    """The settings of one wave plate or polariser.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: one of the keyword arguments of
        ``OpticalModel.make_polarisation_plate``.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.kind_box = drop_down(KIND_BOX_WIDTH_PX)
        self.kind_box.setToolTip("What the plate does to the polarisation")
        for kind, name in KIND_NAMES.items():
            self.kind_box.addItem(name, kind)
        self.kind_box.activated.connect(
            lambda row: self.settings_changed.emit({"kind": self.kind_box.itemData(row)})
        )
        layout.addWidget(self.kind_box)

        self.axis_box = number_box(AXIS_BOX_WIDTH_PX, (0.0, HALF_TURN_DEG), 1, "°", DirectionBox())
        self.axis_box.setSingleStep(AXIS_STEP_DEG)
        self._report(self.axis_box, "axis_deg")
        layout.addWidget(group("axis", self.axis_box))

        self.wavelength_box = number_box(MADE_FOR_BOX_WIDTH_PX, WAVELENGTH_RANGE_NM, 0, " nm")
        self._report(self.wavelength_box, "design_wavelength_nm")
        self.extinction_box = number_box(MADE_FOR_BOX_WIDTH_PX, EXTINCTION_RANGE, 0, ":1")
        self.extinction_box.setToolTip("Extinction ratio: passed along the axis over across it")
        self._report(self.extinction_box, "extinction_ratio")
        self.made_for_slot = QStackedWidget()
        for text, box in (("for", self.wavelength_box), ("ER", self.extinction_box)):
            page = QWidget()
            row = page_row(page)
            row.addWidget(group(text, box))
            row.addStretch(1)
            self.made_for_slot.addWidget(page)
        layout.addWidget(self.made_for_slot)

        self.diameter_box = number_box(SIZE_BOX_WIDTH_PX, SIZE_RANGE_MM, 2, " mm")
        self.diameter_box.setToolTip("Diameter of the plate")
        self._report(self.diameter_box, "diameter_mm")
        layout.addWidget(group("Ø", self.diameter_box))
        self.thickness_box = number_box(SIZE_BOX_WIDTH_PX, THICKNESS_RANGE_MM, 2, " mm")
        self.thickness_box.setToolTip("Thickness of the plate, face to face")
        self._report(self.thickness_box, "thickness_mm")
        layout.addWidget(group("t", self.thickness_box))

        self.material_choice = MaterialChoice(PLATE_MATERIALS, "The plate's glass", compact=True)
        self.material_choice.set_box_width(MATERIAL_BOX_WIDTH_PX)
        self.material_choice.material_changed.connect(
            lambda material: self.settings_changed.emit({"material": material})
        )
        layout.addWidget(self.material_choice)

        self.coating_box = drop_down(COATING_BOX_WIDTH_PX)
        self.coating_box.setToolTip("Anti-reflection coating on both faces")
        self.coating_box.list_shows_whole_entries = True
        self.coating_box.addItem("Uncoated", UNCOATED)
        for coating in WINDOW_COATINGS.values():
            self.coating_box.addItem(coating.coating, coating.key)
        self.coating_box.activated.connect(
            lambda row: self.settings_changed.emit({"coating": self.coating_box.itemData(row)})
        )
        layout.addWidget(self.coating_box)

    def _report(self, box: QDoubleSpinBox, setting: str) -> None:
        """Report a number typed or stepped to as ``setting``."""
        box.valueChanged.connect(lambda value: self.settings_changed.emit({setting: value}))

    def _lock(self, lens: PlacedLens, placing: bool) -> None:
        """Of a catalogue part only the axis is the user's. While one is being placed the kind can be
        chosen too: it starts another plate."""
        is_custom = part_of(lens) is None
        for control in (
            self.wavelength_box,
            self.extinction_box,
            self.diameter_box,
            self.thickness_box,
            self.material_choice,
            self.coating_box,
        ):
            control.setEnabled(is_custom)
        self.kind_box.setEnabled(is_custom or placing)

    def show_plate(self, lens: PlacedLens, placing: bool = False) -> None:
        """Show a plate's settings, without emitting ``settings_changed``."""
        plate, spec = lens.polarisation, lens.window
        self._lock(lens, placing)
        assert plate is not None and spec is not None, "only a polarisation plate has these"
        self.kind_box.setCurrentIndex(self.kind_box.findData(plate.kind))
        show_value(self.axis_box, plate.axis_deg)
        self.axis_box.setToolTip(
            ("Fast axis" if is_wave_plate(plate) else "Direction passed")
            + ", from +x (away from you in the side view)\ntowards +y (up). "
            "The same angle on the way back"
        )
        self.made_for_slot.setCurrentIndex(
            WAVE_PLATE_PAGE if is_wave_plate(plate) else POLARISER_PAGE
        )
        show_value(self.wavelength_box, plate.design_wavelength_nm)
        self.wavelength_box.setToolTip(
            "Design wavelength of the wave plate"
            if plate.crystal or plate.achromatic_nm is not None
            else "Design wavelength of the wave plate, taken as zero-order:\n"
            "at another wavelength its retardance goes as 1/wavelength"
        )
        show_value(self.extinction_box, plate.extinction_ratio)
        show_value(self.diameter_box, 2.0 * lens.semi_aperture)
        show_value(self.thickness_box, spec.thickness_mm)
        self.material_choice.show_material(spec.material)
        self.coating_box.setFixedWidth(
            NARROW_COATING_BOX_WIDTH_PX if self.material_choice.is_custom else COATING_BOX_WIDTH_PX
        )
        show_coating(self.coating_box, spec.coating, len(WINDOW_COATINGS) + 1)
        self.coating_box.setToolTip(
            f"Anti-reflection coating on both faces\n{self.coating_box.currentText()}"
        )
