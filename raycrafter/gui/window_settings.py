"""The context bar's controls for a window (#185), selected or being placed.

Its diameter, thickness, material (``MaterialChoice``) and coating. The limits on what can be
made are those of ``raycrafter.core.windows``; a refused value is explained by the tool
actions, which then show the window as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QHBoxLayout, QLabel, QWidget

from raycrafter.core.materials import WINDOW_MATERIALS
from raycrafter.core.state import PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.material_choice import MaterialChoice
from raycrafter.gui.style import CONTEXT_BAR_BOX_HEIGHT_PX
from raycrafter.lenscatalog.catalog import UNCOATED

SIZE_BOX_WIDTH_PX = 82
COATING_BOX_WIDTH_PX = 190
DIAMETER_RANGE_MM = (0.1, 500.0)
THICKNESS_RANGE_MM = (0.01, 200.0)


class WindowSettings(QWidget):
    """The settings of one window.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: one of the keyword arguments of
        ``OpticalModel.make_window`` (``diameter_mm``, ``thickness_mm``, ``material``,
        ``coating``).
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(6)
        layout.addWidget(QLabel("Window"))

        self.diameter_box = self._size_box("diameter_mm", DIAMETER_RANGE_MM, layout, "⌀ =")
        self.diameter_box.setToolTip("Diameter of the window")
        self.thickness_box = self._size_box("thickness_mm", THICKNESS_RANGE_MM, layout, "t =")
        self.thickness_box.setToolTip("Thickness of the window, face to face")

        self.material_choice = MaterialChoice(WINDOW_MATERIALS, "The window's glass")
        self.material_choice.material_changed.connect(
            lambda material: self.settings_changed.emit({"material": material})
        )
        layout.addWidget(self.material_choice)

        self.coating_box = CurrentFirstComboBox()
        self.coating_box.addItem("Uncoated", UNCOATED)
        for coating in WINDOW_COATINGS.values():
            self.coating_box.addItem(coating.coating, coating.key)
        self.coating_box.setFixedSize(COATING_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        self.coating_box.setToolTip(
            "The anti-reflection coating on both faces: the broadband coatings Thorlabs and "
            "Edmund Optics put on their windows, with the reflectance they publish"
        )
        self.coating_box.activated.connect(
            lambda row: self.settings_changed.emit({"coating": self.coating_box.itemData(row)})
        )
        layout.addWidget(self.coating_box)

    def _size_box(
        self, key: str, limits: tuple[float, float], layout: QHBoxLayout, label: str
    ) -> QDoubleSpinBox:
        """A box in mm for the setting ``key``, with its label before it."""
        box = QDoubleSpinBox()
        box.setRange(*limits)
        box.setDecimals(2)
        box.setSuffix(" mm")
        box.setKeyboardTracking(False)  # a number being typed is applied once, when done
        box.setFixedSize(SIZE_BOX_WIDTH_PX, CONTEXT_BAR_BOX_HEIGHT_PX)
        box.valueChanged.connect(lambda value, key=key: self.settings_changed.emit({key: value}))
        layout.addWidget(QLabel(label))
        layout.addWidget(box)
        return box

    def show_window(self, window: PlacedLens) -> None:
        """Show a window's settings, without emitting ``settings_changed``."""
        spec = window.window
        assert spec is not None, "only a window has window settings"
        for box, value in (
            (self.diameter_box, 2.0 * window.semi_aperture),
            (self.thickness_box, spec.thickness_mm),
        ):
            if box.value() != round(value, box.decimals()):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
        self.material_choice.show_material(spec.material)
        self.coating_box.setCurrentIndex(max(self.coating_box.findData(spec.coating), 0))


def window_settings_of(window: PlacedLens) -> dict:
    """A window's settings, as keyword arguments of ``OpticalModel.make_window``."""
    spec = window.window
    assert spec is not None, "only a window has window settings"
    return {
        "diameter_mm": 2.0 * window.semi_aperture,
        "thickness_mm": spec.thickness_mm,
        "material": spec.material,
        "coating": spec.coating,
    }
