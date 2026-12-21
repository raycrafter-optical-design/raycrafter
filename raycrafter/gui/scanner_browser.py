"""The scanner drawer: choose a catalogue scanner to place (#451, #487).

It slides over Analysis as the lens catalogue and the optomechanics drawer do
(``lens_browser.CatalogueDrawer``), leaving the bench free for placing. On the left, the parts
grouped by maker with a filter by maker; a close-coupled pair is listed whole, and under it
each of its mirrors alone (a pair can be bought and its galvos used apart). On the right, the
chosen part drawn to scale (``scanner_picture``) beside its specifications.

A choice emits ``scanner_chosen(part_number, mirror_index)`` (``mirror_index`` None for the
whole part); the tool makes its ghost follow the pointer (``scanner_actions``).
"""

from __future__ import annotations

from html import escape

from PyQt6.QtCore import Qt, pyqtSignal
from PyQt6.QtWidgets import QFrame, QGridLayout, QHBoxLayout, QLabel, QScrollArea, QWidget

from raycrafter import palette
from raycrafter.core import scanner_parts
from raycrafter.core.scanners import DEFAULT_SCAN
from raycrafter.gui.bar_controls import drop_down, group
from raycrafter.gui.drawer_page import ITEM_ROLE, DrawerPage
from raycrafter.gui.scanner_picture import ScannerPicture, outline_bounds_mm
from raycrafter.lenscatalog import scanners as scanner_catalogue
from raycrafter.lenscatalog.scanners import ScannerEntry

DRAWER_SHARE = 0.82  # of the analysis width: the list, the drawing and the specifications
LIST_WIDTH_PX = 190  # holds "mirror 2 alone" under "QS7X-AG pair" with the serif's width
FILTER_WIDTH_PX = 130
SPECS_WIDTH_PX = 230
ALL_MAKERS = "All makers"
DEFAULT_PART = ("GVS002", None)  # the usual first scanner: a close-coupled pair
SUB_ROW_INDENT = "      "
# How the datasheet gives its angle: "±" for an angle to each side of rest, or the whole swing.
CONVENTION_WORDS = {
    "mechanical_each_side": ("\u00b1", "mechanical"),
    "optical_each_side": ("\u00b1", "optical"),
    "optical_peak_to_peak": ("", "optical, peak to peak"),
    "mechanical_peak_to_peak": ("", "mechanical, peak to peak"),
}


def short_maker(entry: ScannerEntry) -> str:
    """The maker as the drawer names it: "Novanta (Cambridge Technology)" is "Novanta"."""
    return entry.maker.split(" (")[0]


def makers() -> list[str]:
    """The catalogue's makers, in alphabetical order."""
    return sorted({short_maker(entry) for entry in scanner_catalogue.load_scanners().values()})


def part_text(entry: ScannerEntry) -> str:
    """How the list names a part: "GVS002 (pair)", "QS7X-AG", "CRS 8 kHz (resonant)"."""
    if entry.is_pair:
        return f"{entry.part_number} (pair)"
    return f"{entry.part_number} (resonant)" if entry.kind == "resonant" else entry.part_number


def chosen_text(entry: ScannerEntry, mirror_index: int | None) -> str:
    """What the drawer says is chosen: "GVS002", or "GVS002 mirror 2 alone"."""
    if mirror_index is None:
        return entry.part_number
    return f"{entry.part_number} mirror {mirror_index + 1} alone"


def spec_rows(entry: ScannerEntry, mirror_index: int | None) -> list[tuple[str, str]]:
    """The specification table of a part (or one mirror of it): (name, text) rows, the text
    in HTML (links in the sources)."""
    numbered = list(enumerate(entry.mirrors))
    shown = numbered if mirror_index is None else [numbered[mirror_index]]
    several = len(shown) > 1

    def per_mirror(format_value) -> str:
        parts = [format_value(mirror) for _, mirror in shown]
        if several:
            parts = [
                f"{number + 1}: {text}" for (number, _), text in zip(shown, parts, strict=True)
            ]
        return "<br>".join(parts)

    kind = "resonant" if entry.kind == "resonant" else "galvo"
    if entry.is_pair and mirror_index is None:
        kind += ", close-coupled pair"
    elif entry.is_pair:
        kind += f", one mirror of a {entry.part_number} pair"
    datasheet = entry.datasheet_angle
    sign, words = CONVENTION_WORDS.get(datasheet["convention"], ("", datasheet["convention"]))
    rows = [
        ("Maker", escape(entry.maker)),
        ("Kind", kind),
        (
            "Largest angle",
            per_mirror(lambda m: f"\u00b1{m.max_optical_angle_deg:g}\u00b0 optical"),
        ),
        ("Datasheet", f"{sign}{datasheet['value']:g}\u00b0 {words}"),
        ("Widest beam", _beam_text(entry, mirror_index)),
        ("Face", per_mirror(lambda m: _face_text(m))),
        ("Thickness", per_mirror(lambda m: f"{m.thickness_mm:g} mm")),
        ("Shaft depth", per_mirror(lambda m: f"{m.pivot_depth_mm:g} mm behind the face")),
    ]
    if entry.is_pair and mirror_index is None and entry.pivot_spacing_mm is not None:
        rows.append(("Shaft spacing", f"{entry.pivot_spacing_mm:g} mm"))
    if entry.resonant_frequency_hz is not None:
        rows.append(("Frequency", f"{entry.resonant_frequency_hz / 1000:g} kHz"))
    links = [
        f'<a href="{escape(url)}">{number}</a>'
        for number, url in enumerate(entry.sources.get("datasheet_urls", []), start=1)
    ]
    if links:
        rows.append(("Datasheets", ", ".join(links)))
    if entry.notes:
        rows.append(("Notes", "<br>".join(escape(note) for note in entry.notes)))
    return rows


def _beam_text(entry: ScannerEntry, mirror_index: int | None) -> str:
    """The widest beam the part (or the one mirror) passes unclipped, at the default scan range
    and at its full range (``scanner_parts.passing_beam_mm``, by trace; Rob 261221)."""
    shown = entry.mirrors if mirror_index is None else [entry.mirrors[mirror_index]]
    full_deg = min(mirror.max_optical_angle_deg for mirror in shown)
    texts = []
    for each_side_deg in sorted({min(DEFAULT_SCAN.max_angle_deg, full_deg), full_deg}):
        angles = tuple(min(each_side_deg, mirror.max_optical_angle_deg) for mirror in shown)
        width_mm = scanner_parts.passing_beam_mm(entry.part_number, mirror_index, angles)
        texts.append(f"{width_mm:g} mm at \u00b1{each_side_deg:g}\u00b0")
    return "<br>".join(texts)


def _face_text(mirror) -> str:
    """The face's size: an ellipse's axes, or a polygon's bounding box."""
    u0, u1, v0, v1 = outline_bounds_mm(mirror)
    shape = "ellipse" if mirror.outline.kind == "ellipse" else "polygon"
    return f"{shape}, {u1 - u0:.2f} \u00d7 {v1 - v0:.2f} mm"


class ScannerBrowser(DrawerPage):
    """Choose a catalogue scanner (or one mirror of a pair) to place.

    Signals
    -------
    scanner_chosen(str, object)
        The part number and the mirror alone (0 or 1; None: the whole part), on every choice.
    """

    scanner_chosen = pyqtSignal(str, object)

    def __init__(self) -> None:
        super().__init__("Scanners", "Scanner", LIST_WIDTH_PX)
        self.quiet = False  # True while a choice is shown without being announced
        self.maker_filter = drop_down(FILTER_WIDTH_PX)
        self.maker_filter.addItem(ALL_MAKERS, None)
        for maker in makers():
            self.maker_filter.addItem(maker, maker)
        self.maker_filter.setToolTip("Manufacturer")
        self.list_column.addWidget(group("Maker", self.maker_filter))

        self.picture = ScannerPicture()
        self.specs_grid = QGridLayout()
        self.specs_grid.setContentsMargins(6, 4, 6, 4)
        self.specs_grid.setHorizontalSpacing(8)
        self.specs_grid.setVerticalSpacing(5)
        self.specs_grid.setColumnStretch(1, 1)
        specs_holder = QWidget()
        specs_holder.setObjectName("scannerSpecs")
        holder_layout = QGridLayout(specs_holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.addLayout(self.specs_grid, 0, 0)
        holder_layout.setRowStretch(1, 1)
        self.specs_area = QScrollArea()
        self.specs_area.setWidgetResizable(True)
        self.specs_area.setFrameShape(QFrame.Shape.NoFrame)
        self.specs_area.setWidget(specs_holder)
        self.specs_area.setStyleSheet(
            f"QScrollArea, QScrollArea > QWidget > QWidget {{ background: {palette.PAPER}; }}"
        )
        self.specs_area.setMinimumWidth(SPECS_WIDTH_PX)
        self.specs_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        body = QHBoxLayout()
        body.setSpacing(8)
        body.addWidget(self.picture, stretch=3)
        body.addWidget(self.specs_area, stretch=2)
        self.content.addLayout(body, stretch=1)

        self.part_list.itemSelectionChanged.connect(self._on_choice_changed)
        self.maker_filter.activated.connect(lambda _row: self._fill_list(self.chosen()))
        self._fill_list(DEFAULT_PART)

    # ------------------------------------------------------------------ the list

    def _fill_list(self, keep: tuple[str, int | None] | None) -> None:
        """List the parts of the chosen maker (all of them), choosing ``keep`` again if it is
        still listed (else the first row)."""
        wanted = self.maker_filter.currentData()
        entries = list(scanner_catalogue.load_scanners().values())
        self.quiet = True
        try:
            self.clear_list()
            for maker in makers():
                if wanted not in (None, maker):
                    continue
                self.add_heading(maker)
                for entry in entries:
                    if short_maker(entry) != maker:
                        continue
                    self.add_row(part_text(entry), (entry.part_number, None), entry.description)
                    if entry.is_pair:
                        for number in range(len(entry.mirrors)):
                            self.add_row(
                                f"{SUB_ROW_INDENT}mirror {number + 1} alone",
                                (entry.part_number, number),
                                f"Use the {entry.part_number}'s mirror {number + 1} on its own",
                            )
            if keep is None or not self.choose(keep):
                firsts = [row for row in self.rows() if row.data(0, ITEM_ROLE) is not None]
                if firsts:
                    self.part_list.setCurrentItem(firsts[0])
        finally:
            self.quiet = False
        self._on_choice_changed(announce=keep != self.chosen())

    def chosen(self) -> tuple[str, int | None] | None:
        """The chosen part number and mirror alone (None: the whole part), or None if none."""
        return self.chosen_item()

    def select(self, part_number: str, mirror_index: int | None = None) -> bool:
        """Choose a part (or one mirror of a pair) in the list, as a click would; False if
        the maker filter hides it."""
        return self.choose((part_number, mirror_index))

    def choose_quietly(self, part_number: str, mirror_index: int | None) -> None:
        """Show this choice without announcing it (a placed scanner's part)."""
        self.quiet = True
        try:
            if self.maker_filter.currentData() is not None:
                self.maker_filter.setCurrentIndex(0)
                self._fill_list(None)
            self.choose((part_number, mirror_index))
        finally:
            self.quiet = False
        self._on_choice_changed(announce=False)

    # ------------------------------------------------------------------ showing the choice

    def _on_choice_changed(self, announce: bool = True) -> None:
        choice = self.chosen()
        if choice is None:
            return
        part_number, mirror_index = choice
        entry = scanner_catalogue.find_scanner(part_number)
        self.picture.show_scanner(entry, mirror_index)
        self.note_label.setText(chosen_text(entry, mirror_index))
        self._show_specs(spec_rows(entry, mirror_index))
        if announce and not self.quiet:
            self.scanner_chosen.emit(part_number, mirror_index)

    def _show_specs(self, rows: list[tuple[str, str]]) -> None:
        """Fill the specification grid: a muted name and its text, wrapped."""
        while self.specs_grid.count():
            item = self.specs_grid.takeAt(0)
            if item is not None and item.widget() is not None:
                item.widget().deleteLater()
        for row, (name, text) in enumerate(rows):
            name_label = QLabel(name)
            name_label.setObjectName("sliderLabel")  # the muted label beside a control
            name_label.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
            value_label = QLabel(text)
            value_label.setWordWrap(True)
            value_label.setTextFormat(Qt.TextFormat.RichText)
            value_label.setOpenExternalLinks(True)
            self.specs_grid.addWidget(name_label, row, 0, Qt.AlignmentFlag.AlignTop)
            self.specs_grid.addWidget(value_label, row, 1, Qt.AlignmentFlag.AlignTop)
