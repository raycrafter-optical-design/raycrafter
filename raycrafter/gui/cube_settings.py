"""The context bar's controls for a beam splitter cube (#592), selected or being placed.

Its size, which way the light goes in it (going in, and coming back from a mirror), the side the turned
light leaves by, its glass (``MaterialChoice``) and coating. A cube of a return pass shows the
settings of the light's first way through it, whichever of the two is selected. What can be made is
decided by ``raycrafter.core.beam_splitter_cube``; ``gui.cube_actions`` acts on the changes.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QWidget

from raycrafter.core.beam_splitter_cube import side_deg
from raycrafter.core.materials import CUBE_MATERIALS
from raycrafter.core.state import PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.aperture_settings import show_value
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.material_choice import MaterialChoice
from raycrafter.lenscatalog.catalog import UNCOATED

SIZE_BOX_WIDTH_PX = 90  # holds "500.00 mm", with room for Linux's wider serif
MATERIAL_BOX_WIDTH_PX = 130
COATING_BOX_WIDTH_PX = 150  # the list shows all of them whole
SIDE_BOX_WIDTH_PX = 62
WAY_BOX_WIDTH_PX = 92  # holds "straight on", with the same room
SIZE_RANGE_MM = (0.1, 200.0)
SIDES = (
    (90.0, "+y", "Up in the side view"),
    (270.0, "-y", "Down in the side view"),
    (0.0, "+x", "Away from you in the side view"),
    (180.0, "-x", "Towards you in the side view"),
)
WAYS = ((False, "straight on"), (True, "turned"))


class CubeSettings(QWidget):
    """The settings of one cube.

    Signals
    -------
    settings_changed(dict)
        The user changed a setting: one of the keyword arguments of ``OpticalModel.make_cube``.
    """

    settings_changed = pyqtSignal(dict)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.size_box = number_box(SIZE_BOX_WIDTH_PX, SIZE_RANGE_MM, 2, " mm")
        self.size_box.setToolTip("Length of the cube's edges")
        self.size_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"size_mm": value})
        )
        layout.addWidget(group("size =", self.size_box))

        self.going_in_box = self._way_box("What the diagonal does to the light going in")
        self._send(self.going_in_box, "turns")
        layout.addWidget(group("light in:", self.going_in_box))
        self.coming_back_box = self._way_box(
            "What the diagonal does to light a mirror sends back through the cube"
        )
        self._send(self.coming_back_box, "turns_back")
        layout.addWidget(group("back:", self.coming_back_box))

        self.side_box = self._choice(SIDE_BOX_WIDTH_PX, "Side the turned light leaves by")
        for row, (degrees, text, tip) in enumerate(SIDES):
            self.side_box.addItem(text, degrees)
            self.side_box.setItemData(row, tip, Qt.ItemDataRole.ToolTipRole)
        self._send(self.side_box, "side_deg")
        layout.addWidget(group("to side:", self.side_box))

        self.material_choice = MaterialChoice(CUBE_MATERIALS, "The cube's glass")
        self.material_choice.material_box.setFixedWidth(MATERIAL_BOX_WIDTH_PX)
        self.material_choice.material_changed.connect(
            lambda material: self.settings_changed.emit({"material": material})
        )
        layout.addWidget(self.material_choice)

        self.coating_box = self._choice(
            COATING_BOX_WIDTH_PX, "Anti-reflection coating of the outer faces"
        )
        self.coating_box.list_shows_whole_entries = True
        self.coating_box.addItem("Uncoated", UNCOATED)
        for coating in WINDOW_COATINGS.values():
            self.coating_box.addItem(coating.coating, coating.key)
        self._send(self.coating_box, "coating")
        layout.addWidget(self.coating_box)

    @staticmethod
    def _choice(width_px: int, tooltip: str) -> CurrentFirstComboBox:
        box = drop_down(width_px)
        box.setToolTip(tooltip)
        return box

    def _way_box(self, tooltip: str) -> CurrentFirstComboBox:
        box = self._choice(WAY_BOX_WIDTH_PX, tooltip)
        for turns, text in WAYS:
            box.addItem(text, turns)
        return box

    def _send(self, box: CurrentFirstComboBox, setting: str) -> None:
        """Report a choice from a drop-down as ``setting``."""
        box.activated.connect(lambda row: self.settings_changed.emit({setting: box.itemData(row)}))

    def show_cube(self, cube: PlacedLens) -> None:
        """Show a cube's settings, without emitting ``settings_changed``."""
        assert cube.cube is not None and cube.window is not None, "only a cube has cube settings"
        show_value(self.size_box, cube.thickness)
        self.side_box.setCurrentIndex(self.side_box.findData(side_deg(cube.cube)))
        self.going_in_box.setCurrentIndex(self.going_in_box.findData(cube.cube.turns))
        self.coming_back_box.setCurrentIndex(self.coming_back_box.findData(cube.cube.turns_back))
        # Light that goes straight on both times leaves by no side
        self.side_box.setEnabled(cube.cube.turns or cube.cube.turns_back)
        self.material_choice.show_material(cube.window.material)
        self.coating_box.setCurrentIndex(max(self.coating_box.findData(cube.window.coating), 0))


def cube_settings_of(cube: PlacedLens) -> dict:
    """A cube's settings, as keyword arguments of ``OpticalModel.make_cube``."""
    assert cube.cube is not None and cube.window is not None, "only a cube has cube settings"
    return {
        "size_mm": cube.thickness,
        "material": cube.window.material,
        "coating": cube.window.coating,
        "side_deg": side_deg(cube.cube),
        "turns": cube.cube.turns,
        "turns_back": cube.cube.turns_back,
    }
