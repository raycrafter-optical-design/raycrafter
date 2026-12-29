"""The drawer of catalogue wave plates, polarisers and beam splitter cubes (#592).

It slides over Analysis with the Wave plate / polariser and the Beam splitter cube tools, as the
scanner drawer does. On the left are the parts of the tool's kind, family by family, below "Custom": what
the context bar's settings make, as without a part. On the right is what the maker states of the
chosen part.

A choice emits ``part_chosen``; the tool's ghost is then that part (``polarisation_actions``,
``cube_actions``).
"""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QLineEdit

from raycrafter.core.beam_splitter_cube import CUBE_NAME_PREFIX
from raycrafter.core.materials import material_label
from raycrafter.core.polarisation_plates import KIND_NAMES
from raycrafter.core.state_elements import PolarisationPlateKind
from raycrafter.gui.drawer_page import DrawerPage
from raycrafter.gui.specs_table import SpecsTable
from raycrafter.gui.style import check_box
from raycrafter.lenscatalog.polarisation_parts import (
    CUBE,
    CubeData,
    PlateData,
    PolarisationPart,
    find_polarisation_part,
    search_polarisation_parts,
)

DRAWER_SHARE = 0.6  # of the analysis width: the list and the specifications
LIST_WIDTH_PX = 250  # holds the longest heading, "Zero-order quarter-wave plates"
SPECS_WIDTH_PX = 240
CUSTOM = "Custom"  # what the row of no part names
CUSTOM_ROWS = [("Custom", "Its size, glass and what it does are set in the bar above.")]


def light_text(part: PolarisationPart) -> str:
    """The wavelengths a part is made for, e.g. "633 nm" or "620 to 1000 nm"."""
    low_nm, high_nm = part.wavelengths_nm
    return f"{low_nm:g} nm" if low_nm == high_nm else f"{low_nm:g} to {high_nm:g} nm"


def percent(share: float) -> str:
    """A share in percent, e.g. "99.5%"."""
    return f"{100.0 * share:.3g}%"


def spec_rows(part: PolarisationPart) -> list[tuple[str, str]]:
    """What the drawer says of a part: (name, text) rows, the text in HTML."""
    rows = [
        ("Part", escape(f"{part.vendor} {part.order_text}")),
        ("What", escape(part.description)),
        ("Made for", light_text(part)),
    ]
    if part.plate is not None:
        rows += _plate_rows(part.plate)
    if part.cube is not None:
        rows += _cube_rows(part.cube)
    return rows


def _plate_rows(plate: PlateData) -> list[tuple[str, str]]:
    rows = []
    if plate.extinction_ratio is not None:
        rows.append(("Extinction", f"{plate.extinction_ratio:,.0f}:1"))
    elif plate.achromatic:
        rows.append(("Retardance", "the same at all its wavelengths"))
    elif plate.waves is not None:
        rows.append(("Retardance", f"{plate.waves:g} waves at {plate.design_wavelength_nm:g} nm"))
    clear = f"{plate.clear_mm:g} \u00d7 {plate.clear_mm:g} mm"
    rows += [
        ("Clear", clear if plate.is_square else f"\u00d8{plate.clear_mm:g} mm"),
        ("Length" if plate.extinction_ratio else "Thickness", f"{plate.thickness_mm:g} mm"),
        ("Made of", material_label(plate.material)),
        ("Coating", escape(plate.coating)),
    ]
    return rows


def _cube_rows(cube: CubeData) -> list[tuple[str, str]]:
    rows = [("Cube", f"{cube.size_mm:g} mm, {material_label(cube.material)}")]
    if cube.clear_mm is not None:
        sizes = " \u00d7 ".join(f"{size:g}" for size in cube.clear_mm)
        rows.append(("Clear", f"{'\u00d8' if len(cube.clear_mm) == 1 else ''}{sizes} mm"))
    if cube.is_split:
        return [
            *rows,
            ("Straight on", percent(cube.p_transmitted)),
            ("Turned", percent(cube.s_turned)),
            ("Coating", escape(cube.coating)),
        ]
    rows.append(("Straight on", f"p: Tp {percent(cube.p_transmitted)}"))
    if cube.s_transmitted is not None:
        ratio = cube.p_transmitted / cube.s_transmitted
        rows.append(("Extinction", f"Tp:Ts {ratio:,.0f}:1"))
    rows.append(("Turned", f"s: Rs {percent(cube.s_turned)}"))
    if cube.p_turned:
        rows.append(("Turned", f"Rs:Rp {cube.s_turned / cube.p_turned:,.0f}:1"))
    rows += [("Coating", escape(cube.coating))]
    return rows


class PolarisationPartsBrowser(DrawerPage):
    """Choose a catalogue wave plate, polariser or cube to place, or a custom one.

    Signals
    -------
    part_chosen()
        The user chose another row (``chosen_part``).
    """

    part_chosen = pyqtSignal()

    def __init__(self) -> None:
        super().__init__("Catalogue", "Part", LIST_WIDTH_PX)
        self.kind = ""  # of the parts listed
        self.wavelengths_nm: tuple[float, ...] = ()
        self.quiet = False  # True while the list is filled
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search")
        self.search_box.setClearButtonEnabled(True)
        self.suits_box = check_box("Suits the beams")
        self.suits_box.setToolTip("Only parts made for the beams' wavelengths")
        self.suits_box.setChecked(True)
        self.list_column.insertWidget(0, self.search_box)
        self.list_column.addWidget(self.suits_box)
        self.specs = SpecsTable(SPECS_WIDTH_PX)
        self.content.addWidget(self.specs, stretch=1)

        self.search_box.textChanged.connect(lambda _text: self._fill_list())
        self.suits_box.toggled.connect(lambda _on: self._fill_list())
        self.part_list.itemSelectionChanged.connect(self._on_choice_changed)

    def show_kind(self, kind: str, wavelengths_nm: list[float]) -> None:
        """List the parts of this kind (``lenscatalog.polarisation_parts.kind_of``). The chosen one
        stays chosen if it is among them; else it is the custom one. Nothing is emitted."""
        wavelengths = tuple(sorted(set(wavelengths_nm)))
        if (kind, wavelengths) == (self.kind, self.wavelengths_nm):
            return
        self.kind, self.wavelengths_nm = kind, wavelengths
        is_cube = kind == CUBE
        self.title_label.setText(
            CUBE_NAME_PREFIX if is_cube else KIND_NAMES[PolarisationPlateKind(kind)]
        )
        self._fill_list(announce=False)

    def chosen_part(self) -> str | None:
        """The part number chosen; None for a custom one."""
        chosen = self.chosen_item()
        return None if chosen in (None, CUSTOM) else chosen

    def choose_custom(self) -> None:
        """Choose no part, without emitting ``part_chosen``."""
        self.quiet = True
        try:
            self.choose(CUSTOM)
        finally:
            self.quiet = False
        self._show_chosen()

    def _fill_list(self, announce: bool = True) -> None:
        """List what the search and the beams leave, with the choice as it was, if it is there."""
        before = self.chosen_part()
        wavelengths_nm = self.wavelengths_nm if self.suits_box.isChecked() else ()
        parts = search_polarisation_parts(self.search_box.text(), wavelengths_nm, self.kind)
        self.quiet = True
        try:
            self.clear_list()
            self.add_row("Custom", CUSTOM, "What the bar's settings make")
            family = None
            for part in parts:
                if part.family != family:
                    family = part.family
                    self.add_heading(family)
                self.add_row(part.order_text, part.part_number, part.description)
            if not parts:
                self.add_note("No part fits")
            if before is None or not self.choose(before):
                self.choose(CUSTOM)
        finally:
            self.quiet = False
        self._show_chosen()
        if announce and self.chosen_part() != before:
            self.part_chosen.emit()

    def _on_choice_changed(self) -> None:
        if self.quiet or self.chosen_item() is None:
            return
        self._show_chosen()
        self.part_chosen.emit()

    def _show_chosen(self) -> None:
        number = self.chosen_part()
        part = None if number is None else find_polarisation_part(number)
        self.note_label.setText("custom" if part is None else part.order_text)
        self.specs.show_rows(CUSTOM_ROWS if part is None else spec_rows(part))
