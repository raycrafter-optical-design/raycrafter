"""The context bar's controls for a beam splitter cube (#592), selected or being placed.

Its size, how its diagonal shares the light, which way the light goes in it (going in, and coming
back from a mirror), the side the turned light leaves by, its glass (``MaterialChoice``) and coating.
A cube of a return pass shows the settings of the light's first way through it, whichever of the two
is selected. What can be made is decided by ``raycrafter.core.beam_splitter_cube``;
``gui.cube_actions`` acts on the changes.
"""

from __future__ import annotations

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QStackedWidget, QWidget

from raycrafter.core.beam_splitter_cube import side_deg
from raycrafter.core.materials import CUBE_MATERIALS
from raycrafter.core.polarisation_parts import part_of
from raycrafter.core.state import CubeKind, PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.aperture_settings import show_value
from raycrafter.gui.bar_controls import (
    CONTROL_GAP_PX,
    drop_down,
    group,
    number_box,
    page_row,
    show_coating,
)
from raycrafter.gui.current_first_combo import CurrentFirstComboBox
from raycrafter.gui.material_choice import MaterialChoice
from raycrafter.lenscatalog.catalog import UNCOATED

# With everything a cube has, the page is as wide as a window of 1150 px allows: its boxes are no
# wider than they need, and their labels short.
SIZE_BOX_WIDTH_PX = 82  # holds "200.00 mm", with room for Linux's wider serif
MATERIAL_BOX_WIDTH_PX = 112
COATING_BOX_WIDTH_PX = 118  # the list and the tooltip show the names whole
NARROW_COATING_BOX_WIDTH_PX = 84  # beside a custom glass's numbers: holds "Uncoated"
KIND_BOX_WIDTH_PX = 98  # holds "polarising", with room for Windows' and Linux's wider serif
SHARE_BOX_WIDTH_PX = 62  # holds "99.50%"
SIDE_BOX_WIDTH_PX = 50
WAY_BOX_WIDTH_PX = 74  # holds "straight", with the same room
TIGHT_GROUP_GAP_PX = 7  # less than other pages have (``bar_controls.GROUP_GAP_PX``)
SIZE_RANGE_MM = (0.1, 200.0)
SIDES = (
    (90.0, "+y", "Up in the side view"),
    (270.0, "-y", "Down in the side view"),
    (0.0, "+x", "Away from you in the side view"),
    (180.0, "-x", "Towards you in the side view"),
)
KINDS = (
    (CubeKind.SPLIT, "split", "Turns the same share of the light whatever its polarisation"),
    (CubeKind.POLARISING, "polarising", "Lets p straight on and turns s"),
)
SPLIT_PAGE, POLARISING_PAGE = 0, 1
WAYS = ((False, "straight", "Straight on"), (True, "turned", "Turned out of a side"))

P_TOOLTIP = "Tp: share of p that goes straight on (p: along the turn, in the plane of the turn)"
S_TOOLTIP = "Rs: share of s that is turned (s: across the plane of the turn)"
# Added for a custom cube
TYPICAL_P = "\n95% is typical, not a maker's value"
TYPICAL_S = "\n99.5% is typical, not a maker's value"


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
        layout.setSpacing(TIGHT_GROUP_GAP_PX)
        self.size_box = number_box(SIZE_BOX_WIDTH_PX, SIZE_RANGE_MM, 2, " mm")
        self.size_box.setToolTip("Length of the cube's edges")
        self.size_box.valueChanged.connect(
            lambda value: self.settings_changed.emit({"size_mm": value})
        )
        layout.addWidget(self.size_box)

        self.kind_box = self._choice(KIND_BOX_WIDTH_PX, "How the diagonal shares the light")
        for row, (kind, text, tip) in enumerate(KINDS):
            self.kind_box.addItem(text, kind)
            self.kind_box.setItemData(row, tip, Qt.ItemDataRole.ToolTipRole)
        self._send(self.kind_box, "kind")
        # The share of a split and the two of a polarising cube take turns in one slot, so that
        # changing the kind moves nothing else.
        self.turned_box = self._share_box("turned_share", "Share of the light that is turned")
        self.p_box = self._share_box(
            "p_transmitted",
            P_TOOLTIP + TYPICAL_P,
        )
        self.s_box = self._share_box(
            "s_turned",
            S_TOOLTIP + TYPICAL_S,
        )
        self.share_slot = QStackedWidget()
        for groups in (
            (group("turns", self.turned_box),),
            (group("Tp", self.p_box), group("Rs", self.s_box)),
        ):
            page = QWidget()
            row_layout = page_row(page)
            row_layout.setSpacing(CONTROL_GAP_PX)
            for each in groups:
                row_layout.addWidget(each)
            row_layout.addStretch(1)
            self.share_slot.addWidget(page)
        layout.addWidget(group(self.kind_box, self.share_slot))

        self.going_in_box = self._way_box("What the diagonal does to the light going in")
        self._send(self.going_in_box, "turns")
        layout.addWidget(group("in:", self.going_in_box))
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
        layout.addWidget(group("to", self.side_box))

        self.material_choice = MaterialChoice(CUBE_MATERIALS, "The cube's glass", compact=True)
        self.material_choice.set_box_width(MATERIAL_BOX_WIDTH_PX)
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
        self.material_choice.custom_shown.connect(self._fit_coating_box)

    def _fit_coating_box(self, is_custom: bool) -> None:
        """Narrow the coating drop-down beside a custom glass's numbers."""
        self.coating_box.setFixedWidth(
            NARROW_COATING_BOX_WIDTH_PX if is_custom else COATING_BOX_WIDTH_PX
        )

    def _share_box(self, setting: str, tooltip: str) -> QDoubleSpinBox:
        """A box for a share of the light in percent, reported as ``setting`` from 0 to 1."""
        box = number_box(SHARE_BOX_WIDTH_PX, (0.0, 100.0), 2, "%")
        box.setToolTip(tooltip)
        box.valueChanged.connect(lambda value: self.settings_changed.emit({setting: value / 100.0}))
        return box

    @staticmethod
    def _choice(width_px: int, tooltip: str) -> CurrentFirstComboBox:
        box = drop_down(width_px)
        box.setToolTip(tooltip)
        return box

    def _way_box(self, tooltip: str) -> CurrentFirstComboBox:
        box = self._choice(WAY_BOX_WIDTH_PX, tooltip)
        for row, (turns, text, tip) in enumerate(WAYS):
            box.addItem(text, turns)
            box.setItemData(row, tip, Qt.ItemDataRole.ToolTipRole)
        return box

    def _send(self, box: CurrentFirstComboBox, setting: str) -> None:
        """Report a choice from a drop-down as ``setting``."""
        box.activated.connect(lambda row: self.settings_changed.emit({setting: box.itemData(row)}))

    def show_cube(self, cube: PlacedLens) -> None:
        """Show a cube's settings, without emitting ``settings_changed``."""
        assert cube.cube is not None and cube.window is not None, "only a cube has cube settings"
        is_custom = part_of(cube) is None  # of a catalogue part only the ways are the user's
        for control in (
            self.size_box,
            self.kind_box,
            self.share_slot,
            self.material_choice,
            self.coating_box,
        ):
            control.setEnabled(is_custom)
        self.p_box.setToolTip(P_TOOLTIP + (TYPICAL_P if is_custom else ""))
        self.s_box.setToolTip(S_TOOLTIP + (TYPICAL_S if is_custom else ""))
        show_value(self.size_box, cube.thickness)
        self.kind_box.setCurrentIndex(self.kind_box.findData(cube.cube.kind))
        self.share_slot.setCurrentIndex(
            POLARISING_PAGE if cube.cube.kind == CubeKind.POLARISING else SPLIT_PAGE
        )
        show_value(self.turned_box, 100.0 * cube.cube.turned_share)
        show_value(self.p_box, 100.0 * cube.cube.p_transmitted)
        show_value(self.s_box, 100.0 * cube.cube.s_turned)
        self.side_box.setCurrentIndex(self.side_box.findData(side_deg(cube.cube)))
        self.going_in_box.setCurrentIndex(self.going_in_box.findData(cube.cube.turns))
        self.coming_back_box.setCurrentIndex(self.coming_back_box.findData(cube.cube.turns_back))
        # Light that goes straight on both times leaves by no side
        self.side_box.setEnabled(cube.cube.turns or cube.cube.turns_back)
        self.material_choice.show_material(cube.window.material)
        show_coating(self.coating_box, cube.window.coating, len(WINDOW_COATINGS) + 1)
        self.coating_box.setToolTip(
            f"Anti-reflection coating of the outer faces\n{self.coating_box.currentText()}"
        )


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
        "kind": cube.cube.kind,
        "turned_share": cube.cube.turned_share,
        "p_transmitted": cube.cube.p_transmitted,
        "s_turned": cube.cube.s_turned,
    }
