"""The context bar's control for the coating of a lens the catalogue does not know (#316).

A drop-down of the coatings ``raycrafter.core.lens_coating`` offers, and beside it the box its
choice needs: the design wavelength of a single MgF2 layer, or a fixed reflectance. The boxes
share one place, whose room is kept while neither is shown.
"""

from __future__ import annotations

from PyQt6.QtCore import pyqtSignal
from PyQt6.QtWidgets import QSizePolicy, QStackedWidget, QWidget

from raycrafter.core.lens_coating import (
    DEFAULT_DESIGN_WAVELENGTH_NM,
    FIXED_REFLECTANCE,
    MGF2,
    MGF2_RANGE_NM,
    UNKNOWN,
)
from raycrafter.core.state import LensCoating, PlacedLens
from raycrafter.core.windows import WINDOW_COATINGS
from raycrafter.gui.bar_controls import drop_down, group, number_box, page_row
from raycrafter.lenscatalog.catalog import UNCOATED

COATING_BOX_WIDTH_PX = 190  # as a window's
WAVELENGTH_BOX_WIDTH_PX = 92  # holds "1550 nm", with room for Linux's wider serif
REFLECTANCE_BOX_WIDTH_PX = 92
DEFAULT_REFLECTANCE_PERCENT = 0.5  # about what a broadband coating reflects


class LensCoatingSettings(QWidget):
    """How the selected lens is coated.

    Signals
    -------
    coating_changed(object)
        The user chose a coating or changed its number: a ``LensCoating``, or None for
        unknown.
    """

    coating_changed = pyqtSignal(object)

    def __init__(self) -> None:
        super().__init__()
        layout = page_row(self)
        self.coating_box = drop_down(COATING_BOX_WIDTH_PX)
        self.coating_box.addItem(UNKNOWN, UNKNOWN)
        self.coating_box.addItem(UNCOATED, UNCOATED)
        for coating in WINDOW_COATINGS.values():
            self.coating_box.addItem(coating.coating, coating.key)
        self.coating_box.addItem("Single-layer MgF2", MGF2)
        self.coating_box.addItem(FIXED_REFLECTANCE, FIXED_REFLECTANCE)
        self.coating_box.setToolTip("Coating of every face against air")
        self.coating_box.activated.connect(self._on_edited)
        layout.addWidget(group("coating =", self.coating_box))

        self.wavelength_box = number_box(WAVELENGTH_BOX_WIDTH_PX, MGF2_RANGE_NM, 0, " nm")
        self.wavelength_box.setSingleStep(10.0)
        self.wavelength_box.setValue(DEFAULT_DESIGN_WAVELENGTH_NM)
        self.wavelength_box.setToolTip("Wavelength it is a quarter wave thick at")
        self.reflectance_box = number_box(REFLECTANCE_BOX_WIDTH_PX, (0.0, 100.0), 2, " %")
        self.reflectance_box.setSingleStep(0.1)
        self.reflectance_box.setValue(DEFAULT_REFLECTANCE_PERCENT)
        self.reflectance_box.setToolTip("Light reflected by each face")
        for box in (self.wavelength_box, self.reflectance_box):
            box.valueChanged.connect(self._on_edited)

        # One place for either box, as wide as the wider of them whichever is shown.
        self.number_place = QStackedWidget()
        self.number_place.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self.no_number = QWidget()
        self.wavelength_group = group("for", self.wavelength_box)
        self.reflectance_group = group("R =", self.reflectance_box)
        for page in (self.no_number, self.wavelength_group, self.reflectance_group):
            self.number_place.addWidget(page)
        layout.addWidget(self.number_place)

        keep_room = self.sizePolicy()
        keep_room.setRetainSizeWhenHidden(True)
        self.setSizePolicy(keep_room)

    def coating(self) -> LensCoating | None:
        """The coating the controls show; None for unknown."""
        kind = str(self.coating_box.currentData())
        if kind == UNKNOWN:
            return None
        if kind == MGF2:
            return LensCoating(kind, design_wavelength_nm=self.wavelength_box.value())
        if kind == FIXED_REFLECTANCE:
            return LensCoating(kind, reflectance_percent=self.reflectance_box.value())
        return LensCoating(kind)

    def _on_edited(self) -> None:
        """Show the box the choice needs, and tell of the coating."""
        self._show_number_box()
        self.coating_changed.emit(self.coating())

    def _show_number_box(self) -> None:
        """Show the box that goes with the coating chosen, if any does."""
        group_of_kind = {MGF2: self.wavelength_group, FIXED_REFLECTANCE: self.reflectance_group}
        kind = self.coating_box.currentData()
        self.number_place.setCurrentWidget(group_of_kind.get(kind, self.no_number))

    def show_lens(self, lens: PlacedLens) -> None:
        """Show a lens's coating, without emitting ``coating_changed``. The numbers of the
        choices it does not have keep their last values."""
        coating = lens.coating
        controls = (self.coating_box, self.wavelength_box, self.reflectance_box)
        for control in controls:
            control.blockSignals(True)
        self.coating_box.setCurrentIndex(
            self.coating_box.findData(UNKNOWN if coating is None else coating.kind)
        )
        if coating is not None and coating.design_wavelength_nm is not None:
            self.wavelength_box.setValue(coating.design_wavelength_nm)
        if coating is not None and coating.reflectance_percent is not None:
            self.reflectance_box.setValue(coating.reflectance_percent)
        for control in controls:
            control.blockSignals(False)
        self._show_number_box()
