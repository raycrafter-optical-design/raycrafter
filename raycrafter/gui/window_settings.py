"""The context bar's controls for a window (#185), selected or being placed.

Its shape and size (a diameter, or a width and height, #23, which take turns in one slot, so
changing the shape moves nothing else), thickness, material (``MaterialChoice``) and coating,
and a selected window's tilt (``PlateTiltSettings``, #425). The limits on what can be
made are those of ``raycrafter.core.windows``; a refused value is explained by the tool
actions, which then show the window as it really is.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QStackedWidget, QWidget

from raycrafter.core.materials import WINDOW_MATERIALS
from raycrafter.core.state import PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.aperture_settings import (
    RECTANGLE,
    ROUND,
    SHAPE_LABELS,
    SHAPE_PAGES,
    show_value,
)
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row
from raycrafter.gui.material_choice import MaterialChoice
from raycrafter.gui.plate_tilt_settings import PlateTiltSettings
from raycrafter.lenscatalog.catalog import UNCOATED

# The page is the bar's widest with everything a window has, and has to fit a window of 1150 px:
# so it has no caption, its shapes are signs (that of the diameter stands for "⌀ =" too), and its
# boxes are no wider than they need.
SHAPE_BOX_WIDTH_PX = 52  # holds a sign and the drop-down's arrow
SHAPE_SIGNS = {ROUND: "⌀", RECTANGLE: "▭"}
SIZE_BOX_WIDTH_PX = 90  # holds "500.00 mm", with room for Linux's wider serif
MATERIAL_BOX_WIDTH_PX = 140  # holds "Calcium fluoride", with the same room
COATING_BOX_WIDTH_PX = 160  # holds "Thorlabs A: 350-700 nm"; the list shows all of them whole
SIZE_RANGE_MM = (0.1, 500.0)  # of a diameter or a side
THICKNESS_RANGE_MM = (0.01, 200.0)
RECTANGLE_KEYS = ("width_mm", "height_mm")


class WindowSettings(QWidget):
    """The settings of one window.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: one of the keyword arguments of
        ``OpticalModel.make_window`` (``diameter_mm``, ``thickness_mm``, ``material``,
        ``coating``), or ``width_mm`` and ``height_mm`` together. Add it to the window's other
        settings with ``changed_window_settings``.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.shape_box = drop_down(SHAPE_BOX_WIDTH_PX)
        for row, (shape, sign) in enumerate(SHAPE_SIGNS.items()):
            self.shape_box.addItem(sign, shape)
            self.shape_box.setItemData(row, SHAPE_LABELS[shape], Qt.ItemDataRole.ToolTipRole)
        self.shape_box.setToolTip("Shape of the window: round or rectangular")
        self.shape_box.activated.connect(self._on_shape_chosen)

        self.size_slot = QStackedWidget()
        round_page, rectangle_page = QWidget(), QWidget()
        round_row, rectangle_row = page_row(round_page), page_row(rectangle_page)
        self.size_slot.addWidget(round_page)
        self.size_slot.addWidget(rectangle_page)
        layout.addWidget(group(self.shape_box, self.size_slot))
        self.diameter_box = self._size_box("Diameter of the window", SIZE_RANGE_MM)
        self.diameter_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"diameter_mm": value})
        )
        round_row.addWidget(self.diameter_box)
        round_row.addStretch(1)
        self.width_box = self._size_box("Width of the window, along x", SIZE_RANGE_MM)
        self.height_box = self._size_box("Height of the window, along y", SIZE_RANGE_MM)
        for box in (self.width_box, self.height_box):
            box.valueChanged.connect(lambda _value: self._emit_rectangle())
        rectangle_row.addWidget(group(self.width_box, "×", self.height_box))

        self.thickness_box = self._size_box(
            "Thickness of the window, face to face", THICKNESS_RANGE_MM
        )
        self.thickness_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"thickness_mm": value})
        )
        layout.addWidget(group("t =", self.thickness_box))

        self.material_choice = MaterialChoice(WINDOW_MATERIALS, "The window's glass", compact=True)
        self.material_choice.set_box_width(MATERIAL_BOX_WIDTH_PX)
        self.material_choice.material_changed.connect(
            lambda material: self.settings_changed.emit({"material": material})
        )
        layout.addWidget(self.material_choice)

        self.coating_box = drop_down(COATING_BOX_WIDTH_PX)
        self.coating_box.list_shows_whole_entries = True
        self.coating_box.addItem("Uncoated", UNCOATED)
        for coating in WINDOW_COATINGS.values():
            self.coating_box.addItem(coating.coating, coating.key)
        self.coating_box.setToolTip(
            "The anti-reflection coating on both faces: the broadband coatings Thorlabs and "
            "Edmund Optics put on their windows, with the reflectance they publish"
        )
        self.coating_box.activated.connect(
            lambda row: self.settings_changed.emit({"coating": self.coating_box.itemData(row)})
        )
        layout.addWidget(self.coating_box)

        # A selected window's tilt (#425); hidden, keeping its room, while one is placed.
        self.tilt = PlateTiltSettings()
        policy = self.tilt.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.tilt.setSizePolicy(policy)
        layout.addWidget(self.tilt)

    @staticmethod
    def _size_box(tooltip: str, limits: tuple[float, float]) -> QDoubleSpinBox:
        """A box in mm."""
        box = number_box(SIZE_BOX_WIDTH_PX, limits, 2, " mm")
        box.setToolTip(tooltip)
        return box

    def _emit_rectangle(self) -> None:
        self._emit_sides(self.width_box.value(), self.height_box.value())

    def _emit_sides(self, width_mm: float, height_mm: float) -> None:
        self.settings_changed.emit({"width_mm": width_mm, "height_mm": height_mm})

    def _on_shape_chosen(self, _row: int) -> None:
        """A round window becomes the square as wide as it is, a rectangular one the circle
        inside it. The shape it already has changes nothing: the boxes of the other shape hold
        an old size."""
        if self.size_slot.currentIndex() == SHAPE_PAGES[self.shape_box.currentData()]:
            return
        if self.shape_box.currentData() == RECTANGLE:
            self._emit_sides(self.diameter_box.value(), self.diameter_box.value())
        else:
            diameter_mm = min(self.width_box.value(), self.height_box.value())
            self.settings_changed.emit({"diameter_mm": diameter_mm})

    def show_window(self, window: PlacedLens) -> None:
        """Show a window's settings, without emitting ``settings_changed``."""
        spec = window.window
        assert spec is not None, "only a window has window settings"
        is_round = window.rectangle_mm is None
        self.shape_box.setCurrentIndex(self.shape_box.findData(ROUND if is_round else RECTANGLE))
        self.size_slot.setCurrentIndex(SHAPE_PAGES[ROUND if is_round else RECTANGLE])
        if window.rectangle_mm is None:
            show_value(self.diameter_box, 2.0 * window.semi_aperture)
        else:
            show_value(self.width_box, window.rectangle_mm[0])
            show_value(self.height_box, window.rectangle_mm[1])
        show_value(self.thickness_box, spec.thickness_mm)
        self.material_choice.show_material(spec.material)
        self.coating_box.setCurrentIndex(max(self.coating_box.findData(spec.coating), 0))


def window_settings_of(window: PlacedLens) -> dict:
    """A window's settings, as keyword arguments of ``OpticalModel.make_window``."""
    spec = window.window
    assert spec is not None, "only a window has window settings"
    size = {"diameter_mm": 2.0 * window.semi_aperture}
    if window.rectangle_mm is not None:
        size = dict(zip(RECTANGLE_KEYS, window.rectangle_mm))
    return {
        **size,
        "thickness_mm": spec.thickness_mm,
        "material": spec.material,
        "coating": spec.coating,
    }


def changed_window_settings(settings: dict, changed: dict) -> dict:
    """A window's settings with some of them changed: a new diameter takes the place of a width
    and height, and the other way about."""
    kept = dict(settings)
    if "diameter_mm" in changed:
        for key in RECTANGLE_KEYS:
            kept.pop(key, None)
    elif any(key in changed for key in RECTANGLE_KEYS):
        kept.pop("diameter_mm", None)
    return {**kept, **changed}
