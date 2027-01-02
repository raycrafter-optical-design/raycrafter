"""A material drop-down for the context bar, with boxes for a custom material (#185, #186).

The drop-down offers a list of named materials (``materials.WINDOW_MATERIALS`` for a window,
``materials.IMMERSION_MEDIA`` for a gap) and "Custom". A custom material is given by its
refractive index and Abbe number at the d or e line, typed into the boxes that appear beside
the drop-down; it becomes a model glass (``prescription.model_glass_name``). A material
that is not offered (a gap of an imported design may hold any catalogue glass, #200) is
added to the list, in front of "Custom", when it is shown, and stays there until another
such material takes its place. Whatever the
material's data source says the user should know (``materials.material_note``) is its
tooltip.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QDoubleSpinBox, QWidget

from raycrafter.core.materials import NamedMaterial, material_label, material_note
from raycrafter.core.prescription import (
    D_LINE,
    E_LINE,
    model_glass_line,
    model_glass_name,
    model_glass_numbers,
)
from raycrafter.gui.bar_controls import CONTROL_GAP_PX, drop_down, group, number_box, page_row

CUSTOM = "custom"  # the drop-down's data for "Custom"
MATERIAL_BOX_WIDTH_PX = 170
CUSTOM_BOX_WIDTH_PX = 84  # of a compact choice; the list still shows its entries whole
INDEX_BOX_WIDTH_PX = 70
ABBE_BOX_WIDTH_PX = 58
LINE_BOX_WIDTH_PX = 74
COMPACT_LINE_BOX_WIDTH_PX = 40  # says "d" or "e"; its tooltip has the rest
COMPACT_LESS_PX = 8  # what each of them is narrower by in a compact choice
INDEX_RANGE = (1.0001, 4.0)  # a model glass needs an index above 1
ABBE_RANGE = (5.0, 120.0)
DEFAULT_CUSTOM_INDEX = 1.5
DEFAULT_CUSTOM_ABBE = 50.0
LINE_LABELS = {D_LINE: "d line", E_LINE: "e line"}


class MaterialChoice(QWidget):
    """A drop-down of materials, and the index, Abbe number and line of a custom one.

    Parameters
    ----------
    materials : tuple of NamedMaterial
        The materials offered by name, in order.
    tooltip : str
        Said of the drop-down, before the chosen material's note.
    compact : bool
        For a page with little room (#592): a custom material's numbers closer together, and a
        narrower drop-down beside them.

    Signals
    -------
    material_changed(str)
        The user chose a material, or changed a custom one: its name.
    custom_shown(bool)
        The custom material's boxes are about to appear (True) or have gone (False): for the
        page to make room in the first case and take it back in the second.
    """

    material_changed = pyqtSignal(str)
    custom_shown = pyqtSignal(bool)

    def __init__(
        self, materials: tuple[NamedMaterial, ...], tooltip: str, compact: bool = False
    ) -> None:
        super().__init__()
        self.tooltip = tooltip
        self.compact = compact
        self.box_width_px = MATERIAL_BOX_WIDTH_PX
        layout = page_row(self)
        if compact:
            layout.setSpacing(CONTROL_GAP_PX)

        self.material_box = drop_down(MATERIAL_BOX_WIDTH_PX)
        for material in materials:
            self.material_box.addItem(material.label, material.name)
        self.offered_count = len(materials)
        self.material_box.addItem("Custom" if compact else "Custom (n, V)", CUSTOM)
        self.material_box.activated.connect(lambda _row: self._chosen())
        layout.addWidget(self.material_box)

        # The custom material's numbers, shown only while "Custom" is chosen.
        self.index_box = self._number_box(INDEX_RANGE, 4, INDEX_BOX_WIDTH_PX, DEFAULT_CUSTOM_INDEX)
        self.index_box.setToolTip("Refractive index at the chosen line")
        self.abbe_box = self._number_box(ABBE_RANGE, 1, ABBE_BOX_WIDTH_PX, DEFAULT_CUSTOM_ABBE)
        self.abbe_box.setToolTip(
            "Abbe number at the chosen line: V_d = (n_d - 1) / (n_F - n_C), "
            "V_e = (n_e - 1) / (n_F' - n_C'). The dispersion is estimated from it."
        )
        self.line_box = drop_down(LINE_BOX_WIDTH_PX)
        for line, text in LINE_LABELS.items():
            self.line_box.addItem(text.removesuffix(" line") if compact else text, line)
        self.line_box.setToolTip(
            "The line the numbers are given at: d (587.6 nm, helium) as most glass catalogues "
            "give them, or e (546.1 nm, mercury) as microscope immersion oils are specified"
        )
        self.line_box.activated.connect(lambda _row: self._emit_custom())
        self.custom_widgets = [
            group("n" if compact else "n =", self.index_box),
            group("V" if compact else "V =", self.abbe_box),
            self.line_box,
        ]
        for widget in self.custom_widgets:
            layout.addWidget(widget)
        if compact:
            self.material_box.list_shows_whole_entries = True
            for box in (self.index_box, self.abbe_box):
                box.setFixedWidth(box.width() - COMPACT_LESS_PX)
            self.line_box.setFixedWidth(COMPACT_LINE_BOX_WIDTH_PX)
        self._show_custom_boxes(False)
        self._show_note()

    def _number_box(
        self, limits: tuple[float, float], decimals: int, width_px: int, value: float
    ) -> QDoubleSpinBox:
        box = number_box(width_px, limits, decimals)
        box.setValue(value)
        box.valueChanged.connect(lambda _value: self._emit_custom())
        return box

    def _chosen(self) -> None:
        """A named material is sent at once; "Custom" sends the numbers in its boxes."""
        is_custom = self.material_box.currentData() == CUSTOM
        self._show_custom_boxes(is_custom)
        self._show_note()
        if is_custom:
            self._emit_custom()
        else:
            self.material_changed.emit(self.material_box.currentData())

    def _emit_custom(self) -> None:
        if self.material_box.currentData() == CUSTOM:
            self.material_changed.emit(self.custom_material())

    def custom_material(self) -> str:
        """The model glass of the custom boxes' numbers."""
        return model_glass_name(
            self.index_box.value(), self.abbe_box.value(), self.line_box.currentData()
        )

    def material(self) -> str:
        """The material shown: a name, or the custom model glass."""
        if self.material_box.currentData() == CUSTOM:
            return self.custom_material()
        return self.material_box.currentData()

    def show_material(self, name: str) -> None:
        """Show a material, without emitting ``material_changed``. A model glass that is not
        one of the named materials is shown as a custom one; any other material that is not
        in the list is added to it."""
        row = self.material_box.findData(name)
        numbers = model_glass_numbers(name)
        if row < 0 and numbers is not None:
            row = self.material_box.findData(CUSTOM)
            index, abbe = numbers
            for box, value in ((self.index_box, index), (self.abbe_box, abbe)):
                box.blockSignals(True)
                box.setValue(value)
                box.blockSignals(False)
            self.line_box.setCurrentIndex(self.line_box.findData(model_glass_line(name)))
        elif row < 0:
            row = self._add_guest(name)
        self.material_box.setCurrentIndex(row)
        self._show_custom_boxes(self.material_box.currentData() == CUSTOM)
        self._show_note()

    def _add_guest(self, name: str) -> int:
        """Put a material that is not offered behind the offered ones, in place of the one
        added before; its row."""
        row = self.offered_count
        if self.material_box.itemData(row) != CUSTOM:
            self.material_box.removeItem(row)
        self.material_box.insertItem(row, material_label(name), name)
        return row

    @property
    def is_custom(self) -> bool:
        """True while a custom material's numbers are shown."""
        return self.material_box.currentData() == CUSTOM

    def set_box_width(self, width_px: int) -> None:
        """Set the drop-down's width; in a compact one it is narrower beside a custom material's
        numbers, where it needs to say no more than "Custom"."""
        self.box_width_px = width_px
        self._show_custom_boxes(self.material_box.currentData() == CUSTOM)

    def _show_custom_boxes(self, shown: bool) -> None:
        # Showing a box lays the whole bar out at once. So make room first and take it back
        # last: a page too wide even for a moment goes behind the bar's >> button and back,
        # which takes the keyboard from the drop-down just used (#640).
        if shown:
            self._make_room(True)
        for widget in self.custom_widgets:
            widget.setVisible(shown)
        if not shown:
            self._make_room(False)

    def _make_room(self, for_custom: bool) -> None:
        """Narrow or widen what makes room for the custom material's boxes."""
        if self.compact:
            width_px = CUSTOM_BOX_WIDTH_PX if for_custom else self.box_width_px
            self.material_box.setFixedWidth(width_px)
        self.custom_shown.emit(for_custom)

    def _show_note(self) -> None:
        note = material_note(self.material())
        self.material_box.setToolTip(f"{self.tooltip}\n{note}" if note else self.tooltip)
