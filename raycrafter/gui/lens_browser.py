"""The lens browser: find a catalogue lens and pick it, inside the main window.

The browser slides over the left half of Analysis. Its filters sit above the tree,
leaving the bench and context controls available during placement.

The tree is category -> diameter -> lenses, positive lenses before negative ones and
shortest focal length first. A category of complete designs (objectives, eyepieces, camera
lenses) has no diameter level. A group gets its lens rows only when it is first opened:
building thousands of rows on every filter change would be too slow. By default only lenses
whose coating suits the wavelengths of the beams are shown. Black boxes are few, so all of them
are shown, and those with no data at the beams' wavelengths are faded and cannot be chosen. The
filtering itself is done by ``raycrafter.lenscatalog.selection``; this module only displays it.

Choosing a lens emits ``lens_selected``, and the tool makes its ghost follow the pointer.
The browser is also used to replace a lens on the bench (``start_replacement``): it then
shows Replace and Cancel buttons, and puts the user's filters back afterwards.
"""

from __future__ import annotations

import math
import textwrap
from dataclasses import dataclass

from PyQt6.QtCore import QEvent, QObject, QPoint, QRect, Qt, QVariantAnimation, pyqtSignal
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.replacement import SAME_FOCAL_LENGTH_TOLERANCE
from raycrafter.gui.bar_controls import drop_down, group
from raycrafter.gui.palette_frame import SHADOW_SPREAD_PX, shadow_picture
from raycrafter.gui.range_slider import RangeSlider
from raycrafter.gui.side_readouts import analysis_top
from raycrafter.gui.style import section_label
from raycrafter.gui.tool_icons import ITALIC_F
from raycrafter.lenscatalog import whitebox
from raycrafter.lenscatalog.catalog import (
    DESIGN_CATEGORIES,
    DISCONTINUED,
    CatalogEntry,
    LensCatalog,
)
from raycrafter.lenscatalog.selection import (
    LensFilter,
    SizeKey,
    available_coatings,
    available_vendors,
    diameter_span_mm,
    focal_length_span_mm,
    group_for_tree,
    is_usable,
    size_key,
    size_label,
)

ALL_COATINGS = "All coatings"  # the coating drop-down's "no filter" option
SUITS_BEAMS = "suits beams"  # data of the drop-down's default: coatings that suit the beams
ALL_VENDORS = "All vendors"  # the vendor drop-down's "no filter" option
EXPAND_ALL_BELOW = 40  # with fewer lenses shown than this, every group is opened
# While searching or replacing, every group is opened if no more lenses than this are shown;
# with more, only the categories are, as building so many rows would be slow.
AUTO_OPEN_AT_MOST = 500
SLIDER_STEPS = 1000  # resolution of the range sliders
RANGE_SLIDER_WIDTH_PX = 115  # two ranges share a row on laptops
RANGE_SLIDER_HANDLE_PX = 6  # small handles, like the context bar's other sliders
RANGE_TEXT_WIDTH_PX = 96  # room for "4.0-2500 mm", with room for Linux's wider serif
COATING_COMBO_WIDTH_PX = (
    278  # room for "Suits the beams (555 nm)", with room for Linux's wider serif
)
VENDOR_COMBO_WIDTH_PX = 130  # room for "Edmund Optics"
SEARCH_TO_TREE_PX = 6
TREE_TO_COUNT_PX = 11
# Said of every complete design: its file may size surfaces by its own rays (#146).
DESIGN_APERTURES_NOTE = (
    "Surface sizes are the design file's; some may be only what its own fields need."
)
DERIVED_APERTURES_NOTE = "Surface sizes were derived from ray traces, not given by the source."
TOOLTIP_NOTES_WIDTH = 90  # characters: a design's notes are a paragraph, wrapped in the tooltip
LENS_ROLE = Qt.ItemDataRole.UserRole  # where a lens row keeps its CatalogEntry
GROUP_KEY_ROLE = Qt.ItemDataRole.UserRole + 1  # where a group row keeps its key (see below)
LENS_COLUMN, FOCAL_LENGTH_COLUMN, VENDOR_COLUMN, TYPE_COLUMN = range(4)
# The drawer's share of the analysis width: the "Type" column needs no more (#454).
DRAWER_SHARE = 0.44
OVERHANG_PX = 5  # the drawer reaches this far above and below the analysis row


def stated_values_line(entry: CatalogEntry) -> str:
    """What a design's source states about its object side, for the tooltip, e.g. "NA 0.94,
    working distance 2.05 mm"; empty if it states nothing. An immersion design's medium follows
    on its own line (``immersion_line``)."""
    parts = []
    if entry.numerical_aperture is not None:
        parts.append(f"NA {entry.numerical_aperture:g}")
    if entry.working_distance_mm is not None:
        parts.append(f"working distance {entry.working_distance_mm:g} mm")
    return ", ".join(parts)


def immersion_line(entry: CatalogEntry) -> str:
    """Where an immersion design's medium goes on the bench, for the tooltip; empty for a
    design in air. Placing it fills nothing; the status line warns until it is (``c.immersion``)."""
    if not entry.immersion:
        return ""
    return (
        f"Its front needs {entry.immersion}: fill the gap in front of it, or after it if "
        "turned round (focusing into a sample), with the Immersion tool (its Water will do "
        "for water)."
    )


def provenance_line(entry: CatalogEntry) -> str:
    """How far a design can be trusted, for the tooltip, e.g. "Provenance: patent-pre-2010. A
    prescription transcribed from ..."; empty if it has no provenance."""
    if not entry.provenance:
        return ""
    return f"Provenance: {entry.provenance}. {entry.provenance_meaning}"


# ---------------------------------------------------------------------- range sliders


def value_at_step(step: int, span: tuple[float, float]) -> float:
    """The value at a step of a range slider whose ends are at ``span``.

    The scale is logarithmic: 5 to 50 mm gets the same width as 50 to 500 mm, which suits
    focal lengths from a few mm to a metre and diameters from a few mm to a few inches.
    """
    log_low, log_high = math.log10(span[0]), math.log10(span[1])
    return 10 ** (log_low + (log_high - log_low) * step / SLIDER_STEPS)


def step_of_value(value: float, span: tuple[float, float]) -> int:
    """The slider step nearest a value (the inverse of ``value_at_step``)."""
    log_low, log_high = math.log10(span[0]), math.log10(span[1])
    if log_high == log_low:
        return 0
    fraction = (math.log10(value) - log_low) / (log_high - log_low)
    return round(min(max(fraction, 0.0), 1.0) * SLIDER_STEPS)


def format_mm(value_mm: float) -> str:
    """A length with sensible precision for a range label: 4.0, 35, 1000."""
    return f"{value_mm:.1f}" if value_mm < 10 else f"{value_mm:.0f}"


# What the "Type" column shows where a supplier's family name is not used as it is (#454).
# Only the text shown: categories go by the family itself.
TYPE_NAMES = {
    "Molded glass aspheres, mounted (C series)": "Molded glass aspheres, mounted",
    "Molded glass aspheres (numbered, e.g. 354xxx)": "Molded glass aspheres",
    "Positive meniscus lenses": "Meniscus",
    "Meniscus lenses": "Meniscus",
    "Molded glass aspheres (N series)": "Molded glass aspheres",
    "Air-spaced doublets (high power)": "Air-spaced doublets",
    "Negative meniscus lenses": "Meniscus",
    "Molded glass aspheres, unmounted (A series)": "Molded glass aspheres",
    'Achromatic doublets, Ø2" long focal length': "Achromatic doublets",
}


@dataclass
class ChosenRange:
    """The ends of a range the user chose on a slider, in mm.

    An end of None is at the end of the slider: it follows the shortest (or longest) lens
    on the list, so that changing another filter never leaves the range narrower than the
    list. ``span`` is the values at the slider's two ends, set from the lenses that pass the
    other filters (None when there are none).
    """

    low: float | None = None
    high: float | None = None
    span: tuple[float, float] | None = None

    def range_mm(self) -> tuple[float, float] | None:
        """The range to filter on: the user's choice, with free ends at the slider's ends."""
        if self.span is None:
            return None
        return (
            self.span[0] if self.low is None else max(self.low, self.span[0]),
            self.span[1] if self.high is None else min(self.high, self.span[1]),
        )

    def chosen_limits_mm(self) -> tuple[float, float]:
        """Only what the user chose: a free end sets no limit."""
        return (
            0.0 if self.low is None else self.low,
            math.inf if self.high is None else self.high,
        )

    def set_from_steps(self, low_step: int, high_step: int) -> None:
        """Take a slider position; an end at the slider's end becomes free."""
        if self.span is None:
            return
        self.low = None if low_step == 0 else value_at_step(low_step, self.span)
        self.high = None if high_step == SLIDER_STEPS else value_at_step(high_step, self.span)

    def steps(self) -> tuple[int, int]:
        """Where the slider's handles go for the chosen range."""
        if self.span is None:
            return 0, SLIDER_STEPS
        low_step = 0 if self.low is None else step_of_value(self.low, self.span)
        high_step = SLIDER_STEPS if self.high is None else step_of_value(self.high, self.span)
        return low_step, high_step

    def text(self) -> str:
        """The range for the label beside the slider, e.g. "4-1000 mm"."""
        chosen = self.range_mm()
        if chosen is None:
            return "none"
        return f"{format_mm(chosen[0])}–{format_mm(chosen[1])} mm"


# ---------------------------------------------------------------------- the filters


class LensFilterControls(QWidget):
    """The lens filters, laid out in two rows above the results.

    Parameters
    ----------
    vendors : list of str
        The vendors to choose from; with only one, the vendor drop-down is greyed out.

    Signals
    -------
    changed
        The user changed a filter. The vendor drop-down is not included: the browser listens
        to it itself, as it changes the coatings on offer first (``set_coatings``).
    """

    changed = pyqtSignal()

    def __init__(self, vendors: list[str]) -> None:
        super().__init__()
        self.focal_length_slider = RangeSlider(0, SLIDER_STEPS, RANGE_SLIDER_HANDLE_PX)
        self.focal_length_text = QLabel()
        self.diameter_slider = RangeSlider(0, SLIDER_STEPS, RANGE_SLIDER_HANDLE_PX)
        self.diameter_text = QLabel()
        for slider in (self.focal_length_slider, self.diameter_slider):
            slider.setFixedWidth(RANGE_SLIDER_WIDTH_PX)
        for text in (self.focal_length_text, self.diameter_text):
            text.setFixedWidth(RANGE_TEXT_WIDTH_PX)
        self.focal_length_slider.setToolTip(
            "Range of focal length shown (its size: positive and negative lenses alike)"
        )
        self.diameter_slider.setToolTip("Range of lens diameter shown")

        self.coating_combo = drop_down(COATING_COMBO_WIDTH_PX)
        self.coating_combo.addItem("Suits the beams", SUITS_BEAMS)  # see set_design_wavelengths
        self.coating_combo.addItem(ALL_COATINGS, None)
        self.coating_combo.setToolTip("Coating")

        self.vendor_combo = drop_down(VENDOR_COMBO_WIDTH_PX)
        if len(vendors) > 1:
            self.vendor_combo.addItem(ALL_VENDORS, None)
        for vendor in vendors:
            self.vendor_combo.addItem(vendor, vendor)
        self.vendor_combo.setEnabled(len(vendors) > 1)
        self.vendor_combo.setToolTip("Vendor")

        focal_length_label = QLabel(ITALIC_F)
        focal_length_label.setObjectName("italicF")
        diameter_label_widget = QLabel("Ø")
        diameter_label_widget.setObjectName("diameterSign")

        rows = QVBoxLayout(self)
        rows.setContentsMargins(0, 0, 0, 0)
        layout = QHBoxLayout()
        rows.addLayout(layout)
        layout.addWidget(
            group(focal_length_label, self.focal_length_slider, self.focal_length_text)
        )
        layout.addWidget(group(diameter_label_widget, self.diameter_slider, self.diameter_text))
        layout.addStretch()
        layout = QHBoxLayout()
        rows.addLayout(layout)
        layout.addWidget(self.vendor_combo)
        layout.addWidget(self.coating_combo)
        layout.addStretch(1)

        self.coating_combo.currentIndexChanged.connect(self.changed.emit)

    def set_coatings(self, coatings: list[str]) -> None:
        """Offer these coatings, after "Suits the beams" and "All coatings".

        The choice is kept if it is still on offer; otherwise it goes back to "Suits the
        beams". Neither counts as the user changing a filter.
        """
        combo = self.coating_combo
        chosen = combo.currentData()
        combo.blockSignals(True)
        for row in reversed(range(combo.count())):  # rows move about, so go by their data
            if combo.itemData(row) not in (SUITS_BEAMS, None):
                combo.removeItem(row)
        for coating in coatings:
            combo.addItem(coating, coating)
        kept = chosen is None or chosen == SUITS_BEAMS or chosen in coatings
        combo.setCurrentIndex(combo.findData(chosen if kept else SUITS_BEAMS))
        combo.blockSignals(False)


# ---------------------------------------------------------------------- the browser


class LensBrowser(QWidget):
    """A search box over a tree of catalogue lenses, filtered by ``filter_controls``.

    Parameters
    ----------
    catalog : LensCatalog or dict
        The lenses to choose from.

    Attributes
    ----------
    filter_controls : LensFilterControls
        The range, vendor and coating controls.

    Signals
    -------
    lens_selected(object)
        Outside replacing: the user chose a lens (its CatalogEntry), or None.
    replace_confirmed(object)
        Replacing: the user pressed Replace (or double-clicked a lens): its CatalogEntry.
    replace_cancelled
        Replacing: the user pressed Cancel.
    """

    lens_selected = pyqtSignal(object)
    replace_confirmed = pyqtSignal(object)
    replace_cancelled = pyqtSignal()

    def __init__(self, catalog: LensCatalog | dict[str, CatalogEntry]) -> None:
        super().__init__()
        self.entries = list(catalog.values())
        self.vendors = available_vendors(self.entries)
        self.shown_entries: list[CatalogEntry] = []  # those that pass the filters
        # The group rows of the tree, by key and in the order shown, and the lenses of the
        # groups that have no lens rows yet (see _fill_group).
        self.group_rows: dict[str, QTreeWidgetItem] = {}
        self.unfilled_groups: dict[str, list[CatalogEntry]] = {}
        self.lens_filter = LensFilter(keep_black_boxes=True)
        self.design_wavelengths_nm: tuple[float, ...] = ()  # the beams' (set_design_wavelengths)
        self.focal_length_range = ChosenRange()
        self.diameter_range = ChosenRange()
        # Which groups are open, as "category" or "category|diameter" keys. Kept across
        # rebuilds of the tree, so filtering does not collapse what the user opened.
        self.expanded_group_keys: set[str] = set()
        # True while choosing a lens of the same focal length: the list is short, so every
        # group is opened and the user only has to scroll (see start_replacement).
        self.open_every_group = False
        self.replacing = False
        self.filters_before_replacing: tuple | None = None  # put back by end_replacement

        self.filter_controls = LensFilterControls(self.vendors)
        self.filter_controls.set_coatings(available_coatings(self.entries))
        self._build_widgets()
        self._connect_signals()
        self.refresh()

    # ------------------------------------------------------------------ setup

    def _build_widgets(self) -> None:
        """Search box, tree, then the lens count with (while replacing) the buttons."""
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search part number or description")
        self.search_box.setClearButtonEnabled(True)
        self.expand_button = QPushButton("Expand all")
        self.expand_button.setToolTip("Open or close every group of the list")
        search_row = QHBoxLayout()
        search_row.setSpacing(8)
        search_row.addWidget(self.search_box, stretch=1)
        search_row.addWidget(self.expand_button)

        self.tree = QTreeWidget()
        self.tree.setObjectName("lensTree")
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels(["Lens", "f (mm)", "Vendor", "Type"])
        # The coating and description are in each row's tooltip.
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.tree.setUniformRowHeights(True)  # much faster with many rows
        header = self.tree.header()
        for column in (LENS_COLUMN, FOCAL_LENGTH_COLUMN, VENDOR_COLUMN):  # as wide as the text
            header.setSectionResizeMode(column, QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)  # the product family takes the remaining width

        self.count_label = QLabel()
        self.count_label.setObjectName("panelValue")
        heading = QHBoxLayout()
        heading.setContentsMargins(8, 0, 10, 0)
        heading.addWidget(section_label("Lenses"))
        heading.addStretch()
        heading.addWidget(self.count_label)
        self.replace_button = QPushButton("Replace")
        self.cancel_button = QPushButton("Cancel")
        bottom_row = QHBoxLayout()
        bottom_row.addStretch(1)
        bottom_row.addWidget(self.cancel_button)
        bottom_row.addWidget(self.replace_button)
        self._show_replace_buttons(False)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(10, 8, 10, 0)
        layout.setSpacing(0)  # the gaps are set one by one
        layout.addLayout(heading)
        layout.addSpacing(6)
        layout.addLayout(search_row)
        layout.addWidget(self.filter_controls)
        layout.addSpacing(SEARCH_TO_TREE_PX)
        layout.addWidget(self.tree, stretch=1)
        layout.addSpacing(TREE_TO_COUNT_PX)
        layout.addLayout(bottom_row)

    def _connect_signals(self) -> None:
        """Every filter change rebuilds the tree; choosing a lens is reported."""
        controls = self.filter_controls
        self.search_box.textChanged.connect(self.refresh)
        controls.changed.connect(self.refresh)
        controls.vendor_combo.currentIndexChanged.connect(self.on_vendor_changed)
        controls.focal_length_slider.values_changed.connect(
            lambda low, high: self._on_range_moved(self.focal_length_range, low, high)
        )
        controls.diameter_slider.values_changed.connect(
            lambda low, high: self._on_range_moved(self.diameter_range, low, high)
        )

        self.tree.itemSelectionChanged.connect(self.on_selection_changed)
        self.tree.itemDoubleClicked.connect(self.on_item_double_clicked)
        self.tree.itemExpanded.connect(lambda item: self.on_group_toggled(item, True))
        self.tree.itemCollapsed.connect(lambda item: self.on_group_toggled(item, False))
        self.expand_button.clicked.connect(self.toggle_expand_all)
        self.replace_button.clicked.connect(self.confirm_replacement)
        self.cancel_button.clicked.connect(self.replace_cancelled.emit)

    # ------------------------------------------------------------------ setting up a use

    def set_design_wavelengths(self, wavelengths_nm: list[float]) -> None:
        """Tell the browser the wavelengths of the beams, for its "suits the beams" filter and
        for which black boxes can be chosen."""
        wavelengths = tuple(sorted(set(wavelengths_nm)))
        if wavelengths == self.design_wavelengths_nm:
            return
        self.design_wavelengths_nm = wavelengths
        listed = ", ".join(f"{wavelength:g}" for wavelength in self.design_wavelengths_nm)
        coatings = self.filter_controls.coating_combo
        suits_row = coatings.findData(SUITS_BEAMS)
        coatings.setItemText(suits_row, f"Suits the beams ({listed} nm)")
        self.refresh()

    def start_replacement(self, part_number: str, focal_length_mm: float | None) -> None:
        """Show the lenses that could replace ``part_number``, with Replace and Cancel.

        With a focal length, only lenses of the same sign within
        ``replacement.SAME_FOCAL_LENGTH_TOLERANCE`` of it are shown ("Replace with same f"),
        and the tree's groups are opened (see ``rebuild_tree``), so the user only has to
        scroll. With None
        ("Swap lens"), the focal length and sign filters are cleared. The search text is
        cleared too, and the vendor and coating filters left as the user set them. ``end_replacement``
        puts the filters back as they were.
        """
        self.filters_before_replacing = (
            self.search_box.text(),
            self.lens_filter.hide_positive,
            self.lens_filter.hide_negative,
            (self.focal_length_range.low, self.focal_length_range.high),
        )
        self.replacing = True
        self.lens_filter.lenses_only = True  # a lens cannot be replaced by a mirror
        self.expanded_group_keys.clear()
        if focal_length_mm is None:
            self._set_filters("", False, False, (None, None))
        else:
            magnitude_mm = abs(focal_length_mm)
            self._set_filters(
                "",
                focal_length_mm < 0,
                focal_length_mm > 0,
                (
                    magnitude_mm * (1.0 - SAME_FOCAL_LENGTH_TOLERANCE),
                    magnitude_mm * (1.0 + SAME_FOCAL_LENGTH_TOLERANCE),
                ),
            )
        self.open_every_group = focal_length_mm is not None
        self.replace_button.setText(f"Replace {part_number}")
        self._show_replace_buttons(True)
        self.tree.clearSelection()
        self.refresh()

    def end_replacement(self) -> None:
        """Leave replacing: hide the buttons and put the user's filters back."""
        if not self.replacing:
            return
        self.replacing = False
        self.lens_filter.lenses_only = False
        self.open_every_group = False
        self._show_replace_buttons(False)
        if self.filters_before_replacing is not None:
            self._set_filters(*self.filters_before_replacing)
        self.filters_before_replacing = None
        self.tree.clearSelection()
        self.refresh()

    def _set_filters(
        self,
        search_text: str,
        hide_positive: bool,
        hide_negative: bool,
        focal_length_ends: tuple[float | None, float | None],
    ) -> None:
        """Set the search and sign filters and the |f| range, without a refresh for each."""
        self.search_box.blockSignals(True)
        self.search_box.setText(search_text)
        self.search_box.blockSignals(False)
        # Same-focal-length replacement still matches the original lens sign.
        self.lens_filter.hide_positive = hide_positive
        self.lens_filter.hide_negative = hide_negative
        self.focal_length_range.low, self.focal_length_range.high = focal_length_ends

    def _show_replace_buttons(self, shown: bool) -> None:
        self.replace_button.setVisible(shown)
        self.cancel_button.setVisible(shown)
        self.update_replace_button()

    # ------------------------------------------------------------------ results

    def selected_lens(self) -> CatalogEntry | None:
        """The selected lens, or None if no lens row is selected."""
        selected = self.tree.selectedItems()
        if not selected:
            return None
        return selected[0].data(LENS_COLUMN, LENS_ROLE)

    def select_lens(self, entry: CatalogEntry) -> bool:
        """Select (and scroll to) a lens's row, opening its groups. False if it is not shown, or
        is faded (``is_usable``)."""
        if not is_usable(entry, self.design_wavelengths_nm):
            return False
        key = _group_key(entry)
        group = self.group_rows.get(key)
        if group is None:
            return False
        self._fill_group(group)
        for row in _children(group):
            if row.data(LENS_COLUMN, LENS_ROLE) is entry:
                parent = row.parent()
                while parent is not None:
                    parent.setExpanded(True)
                    parent = parent.parent()
                self.tree.setCurrentItem(row)
                self.tree.scrollToItem(row)
                return True
        return False

    def select_part_number(self, part_number: str, vendor: str | None = None) -> bool:
        """Select the first shown lens with this part number (of this vendor, if given).

        False if no such lens is shown.
        """
        for entry in self.shown_entries:
            if entry.part_number == part_number and vendor in (None, entry.vendor):
                return self.select_lens(entry)
        return False

    def on_selection_changed(self) -> None:
        """Report the chosen lens; while replacing, only enable Replace."""
        self.update_replace_button()
        if not self.replacing:
            self.lens_selected.emit(self.selected_lens())

    def update_replace_button(self) -> None:
        """Replace is available only while a lens (not a group) is selected."""
        self.replace_button.setEnabled(self.selected_lens() is not None)

    def confirm_replacement(self) -> None:
        """Replace (or a double-click while replacing): report the chosen lens."""
        entry = self.selected_lens()
        if self.replacing and entry is not None:
            self.replace_confirmed.emit(entry)

    def on_item_double_clicked(self, item: QTreeWidgetItem, _column: int) -> None:
        """While replacing, double-clicking a lens is the same as choosing it and Replace."""
        if item.data(LENS_COLUMN, LENS_ROLE) is not None:
            self.confirm_replacement()

    # ------------------------------------------------------------------ filtering

    def on_vendor_changed(self) -> None:
        """Another vendor: offer its coatings, then filter."""
        vendor = self.filter_controls.vendor_combo.currentData()
        listed = [entry for entry in self.entries if vendor in (None, entry.vendor)]
        self.filter_controls.set_coatings(available_coatings(listed))
        self.refresh()

    def refresh(self) -> None:
        """Read the filters, update the range sliders and rebuild the tree."""
        controls = self.filter_controls
        lens_filter = self.lens_filter
        coating_choice = controls.coating_combo.currentData()
        suits_beams = coating_choice == SUITS_BEAMS
        lens_filter.coating = None if suits_beams else coating_choice
        lens_filter.wavelengths_nm = self.design_wavelengths_nm if suits_beams else None
        lens_filter.search_text = self.search_box.text()
        lens_filter.vendor = controls.vendor_combo.currentData()

        # Each slider spans the lenses that pass every other filter, including what the user
        # chose on the other slider. A free end of the other slider must not limit it: its
        # value follows the list, which would still be the list of the previous filters.
        lens_filter.diameter_range_mm = self.diameter_range.chosen_limits_mm()
        self.focal_length_range.span = focal_length_span_mm(
            entry for entry in self.entries if lens_filter.matches(entry, check_focal_length=False)
        )
        lens_filter.focal_length_range_mm = self.focal_length_range.chosen_limits_mm()
        self.diameter_range.span = diameter_span_mm(
            entry for entry in self.entries if lens_filter.matches(entry, check_diameter=False)
        )
        lens_filter.focal_length_range_mm = self.focal_length_range.range_mm()
        lens_filter.diameter_range_mm = self.diameter_range.range_mm()
        self._show_range(self.focal_length_range, controls.focal_length_slider)
        self._show_range(self.diameter_range, controls.diameter_slider)
        controls.focal_length_text.setText(self.focal_length_range.text())
        controls.diameter_text.setText(self.diameter_range.text())

        self.rebuild_tree(lens_filter.apply(self.entries))

    def _on_range_moved(self, chosen: ChosenRange, low_step: int, high_step: int) -> None:
        """A range slider moved: store the new range and refresh."""
        chosen.set_from_steps(low_step, high_step)
        self.refresh()

    @staticmethod
    def _show_range(chosen: ChosenRange, slider: RangeSlider) -> None:
        """Put a slider's handles where the chosen range is on its current span."""
        slider.setEnabled(chosen.span is not None)
        slider.set_values(*chosen.steps())

    # ------------------------------------------------------------------ the tree

    def rebuild_tree(self, shown_entries: list[CatalogEntry]) -> None:
        """Replace the tree's rows with the given lenses, keeping open groups and selection.

        With only a few lenses shown, every group is opened, so they are all visible. So it
        is while a search text is typed or a lens of the same focal length is being chosen,
        unless there are too many lenses; then only the categories are.
        """
        previously_selected = self.selected_lens()
        wants_open = self.open_every_group or bool(self.lens_filter.search_text.strip())
        open_all = len(shown_entries) < EXPAND_ALL_BELOW or (
            wants_open and len(shown_entries) <= AUTO_OPEN_AT_MOST
        )

        self.tree.blockSignals(True)  # no expand/collapse or selection signals while rebuilding
        self.tree.setUpdatesEnabled(False)
        self.tree.clear()
        self.shown_entries = shown_entries
        self.group_rows = {}
        self.unfilled_groups = {}
        # With one vendor listed, a column repeating its name would say nothing.
        several_vendors = len(self.vendors) > 1 and self.lens_filter.vendor is None
        self.tree.setColumnHidden(VENDOR_COLUMN, not several_vendors)

        # Create the groups first, then populate only the open ones.
        groups_to_open = []
        # Offering replacements, what can still be bought comes first.
        by_category = group_for_tree(shown_entries, current_first=self.replacing)
        for category, by_size in by_category.items():
            category_count = sum(len(lenses) for lenses in by_size.values())
            category_item = self._add_group_item(
                self.tree.invisibleRootItem(), category, category, category_count
            )
            category_item.setExpanded(
                open_all or wants_open or category in self.expanded_group_keys
            )
            for size, lenses in by_size.items():
                if size is None:  # the lens rows go straight under the category
                    self.unfilled_groups[category] = lenses
                    if category_item.isExpanded():
                        groups_to_open.append(category_item)
                    else:
                        _show_indicator(category_item)
                    continue
                key = _size_group_key(category, size)
                diameter_item = self._add_group_item(
                    category_item, size_label(size), key, len(lenses)
                )
                _show_indicator(diameter_item)
                self.unfilled_groups[key] = lenses
                if open_all or key in self.expanded_group_keys:
                    groups_to_open.append(diameter_item)

        for group_item in groups_to_open:
            self._fill_group(group_item)
            group_item.setExpanded(True)

        self.tree.setUpdatesEnabled(True)
        self.tree.blockSignals(False)

        if previously_selected is not None and not self.select_lens(previously_selected):
            self.on_selection_changed()  # the chosen lens was filtered out
        self.count_label.setText(f"{len(shown_entries):,} of {len(self.entries):,}")
        self.update_expand_button()
        self.update_replace_button()

    def _add_group_item(
        self, parent: QTreeWidgetItem, text: str, key: str, count: int
    ) -> QTreeWidgetItem:
        """A category or diameter row, which opens and closes but cannot be selected."""
        item = QTreeWidgetItem(parent, [text])
        item.setData(0, GROUP_KEY_ROLE, key)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)  # groups open and close but cannot be chosen
        item.setText(3, f"{count:,}")
        item.setTextAlignment(3, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        self.group_rows[key] = item
        return item

    def _fill_group(self, group: QTreeWidgetItem) -> None:
        """Give a group its lens rows, if it has some and does not show them yet."""
        for entry in self.unfilled_groups.pop(group.data(0, GROUP_KEY_ROLE), []):
            self._add_lens_item(group, entry)

    def _add_lens_item(self, parent: QTreeWidgetItem, entry: CatalogEntry) -> None:
        """One lens row: part number, focal length, vendor and product family. A complete
        design has a short name for its part number, which its tooltip gives. A part its maker
        no longer sells says so before its family. A black box that cannot be used with the
        beams is faded, and its last column says what it needs."""
        family = TYPE_NAMES.get(entry.family, entry.family)
        usable = is_usable(entry, self.design_wavelengths_nm)
        if not usable:
            family = f"needs {whitebox.wavelengths_text(entry)}"
        if entry.discontinued:  # first, so that a narrow column cuts the family, not this
            family = f"{DISCONTINUED} · {family}"
        texts = [entry.list_name, f"{entry.focal_length:g}", entry.vendor, family]
        item = QTreeWidgetItem(parent, texts)
        item.setTextAlignment(
            FOCAL_LENGTH_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        item.setData(LENS_COLUMN, LENS_ROLE, entry)
        item.setTextAlignment(
            FOCAL_LENGTH_COLUMN, Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
        )
        lines = [f"{entry.vendor} {entry.part_number}", entry.description, entry.coating]
        if entry.discontinued:
            lines.insert(1, f"{DISCONTINUED}: {entry.vendor} no longer sells it.")
        lines.append(stated_values_line(entry))
        lines.append(textwrap.fill(immersion_line(entry), TOOLTIP_NOTES_WIDTH))
        lines.append(textwrap.fill(provenance_line(entry), TOOLTIP_NOTES_WIDTH))
        if entry.per_surface_apertures:
            lines.append(
                DERIVED_APERTURES_NOTE if entry.apertures_derived else DESIGN_APERTURES_NOTE
            )
        lines += [
            textwrap.fill(paragraph, TOOLTIP_NOTES_WIDTH) for paragraph in entry.notes.split("\n")
        ]
        tooltip = "\n".join(line for line in lines if line)
        for column in range(len(texts)):
            item.setToolTip(column, tooltip)
            if not usable:
                item.setForeground(column, QColor(palette.TEXT_DISABLED))
        if not usable:
            item.setFlags(Qt.ItemFlag.NoItemFlags)

    def _group_items(self) -> list[QTreeWidgetItem]:
        """The category and diameter rows, in the order they are shown."""
        return list(self.group_rows.values())

    def _lens_items(self) -> list[QTreeWidgetItem]:
        """The lens rows built so far (those of every group opened since the last rebuild)."""
        return [
            row
            for group in self._group_items()
            for row in _children(group)
            if row.data(LENS_COLUMN, LENS_ROLE) is not None
        ]

    def toggle_expand_all(self) -> None:
        """Open every group, or close them all if every one is already open."""
        groups = self._group_items()
        expand = not all(item.isExpanded() for item in groups)
        self.tree.setUpdatesEnabled(False)
        for item in groups:
            item.setExpanded(expand)  # on_group_toggled remembers each one
        self.tree.setUpdatesEnabled(True)
        self.update_expand_button()

    def update_expand_button(self) -> None:
        """The button offers to close the groups once they are all open."""
        groups = self._group_items()
        all_open = bool(groups) and all(item.isExpanded() for item in groups)
        self.expand_button.setText("Collapse all" if all_open else "Expand all")

    def on_group_toggled(self, item: QTreeWidgetItem, expanded: bool) -> None:
        """Build an opened group's rows, and remember it so a rebuild can open it again."""
        key = item.data(0, GROUP_KEY_ROLE)
        if key is None:
            return
        if expanded:
            self._fill_group(item)
            self.expanded_group_keys.add(key)
        else:
            self.expanded_group_keys.discard(key)
        self.update_expand_button()


def _size_group_key(category: str, size: SizeKey) -> str:
    """What a size group of the tree (a diameter, or a rectangle's width and height) is known
    by across rebuilds."""
    if isinstance(size, tuple):
        return f"{category}|{size[0]:g}x{size[1]:g}"
    return f"{category}|{size:g}"


def _group_key(entry: CatalogEntry) -> str:
    """The key of the group a lens's row is directly under."""
    if entry.category in DESIGN_CATEGORIES:
        return entry.category
    return _size_group_key(entry.category, size_key(entry))


def _show_indicator(group: QTreeWidgetItem) -> None:
    """Let a group be opened before it has any rows."""
    group.setChildIndicatorPolicy(QTreeWidgetItem.ChildIndicatorPolicy.ShowIndicator)


def _children(item: QTreeWidgetItem) -> list[QTreeWidgetItem]:
    """The rows directly under a row."""
    return [item.child(index) for index in range(item.childCount())]


class CatalogueDrawer(QWidget):
    """Cover only Analysis, leaving the bench available for ghost placement. It holds the
    lens browser, the custom parts panel (#368), or the optomechanics drawer's (#450) at a
    ``share`` of its own.

    The drawer lives outside the plots' layout. Its leftmost pixel covers the palette's
    right-hand border, joining the browser to the palette; it has the palette's rounded corners
    (style) and casts its shadow (``palette_frame.shadow_picture``), above and below as well
    as to the right. The browser reaches ``OVERHANG_PX`` above the analysis row and below it,
    over the bench's bottom rule and the footer's top one, so that its edges do not sit on
    those lines. The drawer is taller still by the shadow's spread, to hold the shadow.
    """

    dismissed = pyqtSignal()

    def __init__(
        self,
        workspace: QWidget,
        modes: QWidget,
        browser: QWidget,
        share: float = DRAWER_SHARE,
        leaves_plots: bool = False,
    ) -> None:
        super().__init__(workspace.window())
        # Of the analysis width; never narrower than the content needs, so 0 fits the content.
        self.share = share
        # True for one used beside the plots (#605): it covers no more than it needs, and washes
        # nothing out.
        self.leaves_plots = leaves_plots
        self.workspace = workspace
        self.modes = modes
        self.browser = browser
        browser.setParent(self)
        browser.setObjectName("catalogueDrawer")
        browser.setAttribute(Qt.WidgetAttribute.WA_StyledBackground)
        self.slide = QVariantAnimation(self)
        self.slide.setDuration(160)
        self.slide.setStartValue(0.0)
        self.slide.setEndValue(1.0)
        self.slide.valueChanged.connect(self._position_browser)
        self.hide()
        workspace.installEventFilter(self)
        modes.installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Track changes to the analysis row even when the window size stays fixed."""
        if event.type() in (QEvent.Type.Move, QEvent.Type.Resize) and not self.isHidden():
            self._fit()
        return False

    def set_open(self, opened: bool) -> None:
        """Slide in on selection. Dismiss immediately when returning to the bench."""
        if opened == (not self.isHidden()):
            return
        self.slide.stop()
        if opened:
            self._fit()
            self.show()
            self.raise_()
            self.slide.start()
        else:
            self.hide()

    def refit(self) -> None:
        """Fit the drawer again to its content's width, if open (a custom form changed)."""
        if self.isHidden():
            return
        if self.leaves_plots:  # it is only as wide as its content itself
            self._fit()
        else:
            self._position_browser()

    def _fit(self) -> None:
        area = self.workspace
        top = analysis_top(self.modes)
        origin = area.mapTo(self.parentWidget(), QPoint(-1, top))
        room = OVERHANG_PX + SHADOW_SPREAD_PX
        width = self.body_width() + SHADOW_SPREAD_PX if self.leaves_plots else area.width() + 1
        self.setGeometry(origin.x(), origin.y() - room, width, area.height() - top + 2 * room)
        self._position_browser()

    def body_width(self) -> int:
        """How wide it is once open, its shadow apart."""
        whole = self.workspace.width() + 1
        wanted = round(whole * self.share)
        return min(whole, max(wanted, self.browser.minimumSizeHint().width()))

    def _wash_area(self) -> QRect:
        """The part of the drawer over the analysis plots, which it washes out."""
        room = OVERHANG_PX + SHADOW_SPREAD_PX
        return self.rect().adjusted(0, room, 0, -room)

    def _position_browser(self) -> None:
        fraction = self.slide.currentValue() or 0.0
        width = self.body_width()
        self.browser.setGeometry(
            round((fraction - 1) * width),
            SHADOW_SPREAD_PX,
            width,
            self.height() - 2 * SHADOW_SPREAD_PX,
        )
        self.update()

    def paintEvent(self, event) -> None:
        """Wash out the analysis plots as the catalogue enters, and cast the catalogue's
        shadow round it, as the tool palette casts its own (``palette_frame``); evenly above
        and below, so that its top edge casts one too."""
        wash = QColor(palette.PAPER)
        wash.setAlphaF(0.78 * (self.slide.currentValue() or 0.0))
        painter = QPainter(self)
        if not self.leaves_plots:
            painter.fillRect(self._wash_area(), wash)
        body = self.browser.geometry()
        painter.drawPixmap(
            body.x() - SHADOW_SPREAD_PX,
            body.y() - SHADOW_SPREAD_PX,
            shadow_picture(body.width(), body.height(), offset_down_px=0.0),
        )

    def mousePressEvent(self, event) -> None:
        """Clicking the exposed wash returns to Move; a click on the strips that hold the shadow,
        above and below, does nothing."""
        if self.leaves_plots:
            return
        if not self.browser.geometry().contains(event.pos()) and self._wash_area().contains(
            event.pos()
        ):
            self.dismissed.emit()
