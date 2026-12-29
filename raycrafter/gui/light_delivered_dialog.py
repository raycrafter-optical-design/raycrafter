"""The breakdown of the light delivered, opened from the status bar (#429): how much of the light
the objective collects (or a light guide sends) reaches the detector, with and without the glass
and coating losses, and where the rest goes. With a tissue phantom, the share of its photons that reaches each place."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

from PyQt6.QtCore import QModelIndex, Qt
from PyQt6.QtGui import QColor, QPainter
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QHeaderView,
    QLabel,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.collection import CollectionResult, WavelengthCollection, range_text
from raycrafter.core.light_on_target import LightOnTarget, share_rows
from raycrafter.core.plot_geometry import percent_text
from raycrafter.core.transmission import TransmissionResult
from raycrafter.gui.app import resize_within_screen
from raycrafter.gui.style import section_label
from raycrafter.report.collection_report import counted_text, headline_text, uncertainty_text
from raycrafter.report.glass_report import coating_text

DELIVERED_TITLE = "Light delivered"
SECTION_RULE_PX = 2  # the dark line above a table's second section


def glass_rows(result: TransmissionResult) -> list[tuple[str, str, str]]:
    """Each lens, black box and filled gap: its name, its coating and the share it loses."""
    rows = []
    for lens in result.lenses:
        surfaces = [each for each in result.surfaces if each.element_index == lens.element_index]
        rows.append((lens.lens_name, coating_text(surfaces), percent_text(1.0 - lens.total)))
    for box in result.black_boxes:
        rows.append((box.lens_name, "Measured, whole box", percent_text(1.0 - box.transmission)))
    for medium in result.media:
        rows.append((medium.lens_name, "", percent_text(1.0 - medium.internal_transmission)))
    if result.polarisation is not None:  # (#592)
        lost = percent_text(1.0 - result.polarisation.share)
        rows.append(("Polarisation", "Plates, polarisers and cubes", lost))
    return rows


def ray_rows(each: WavelengthCollection) -> list[tuple[str, str, str]]:
    """The rows saying what the rays lose more than the central ray, which the lenses' rows are
    for (#540): by meeting the faces at an angle, and by their own paths in the glass (less than
    nothing where these are shorter, as at the edge of a thick lens). A row that would read 0.0%
    is left out."""
    rows = [
        ("Faces met at an angle, not head-on", "Each ray's own angle", 1.0 - each.angle_share),
        ("Paths in the glass, not the central one", "", 1.0 - each.path_share),
    ]
    return [
        (name, coating, percent_text(lost)) for name, coating, lost in rows if abs(lost) >= 0.0005
    ]


class _SectionRule(QStyledItemDelegate):
    """Draws a dark line along the top of a table's row ``row``, if it has one."""

    row: int | None = None

    def paint(self, painter: QPainter, option: QStyleOptionViewItem, index: QModelIndex) -> None:
        super().paint(painter, option, index)
        if index.row() == self.row:
            area = option.rect
            line = QColor(palette.WARM_CHARCOAL)
            painter.fillRect(area.left(), area.top(), area.width() + 1, SECTION_RULE_PX, line)


class _Table(QTableWidget):
    """A read-only table whose last column, the shares, is on the right."""

    def __init__(self, headings: Sequence[str]) -> None:
        super().__init__(0, len(headings))
        self.setHorizontalHeaderLabels(headings)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionMode(QAbstractItemView.SelectionMode.NoSelection)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)  # nor a frame round a current cell
        self.setAlternatingRowColors(True)
        self.section_rule = _SectionRule(self)
        self.setItemDelegate(self.section_rule)

    def show_rows(self, rows: Sequence[Sequence[str]]) -> None:
        """Show these rows instead of the last ones."""
        self.section_rule.row = None
        self.clearSpans()
        self.setRowCount(len(rows))
        for row, values in enumerate(rows):
            for column, value in enumerate(values):
                item = QTableWidgetItem(value)
                if column == self.columnCount() - 1:
                    item.setTextAlignment(
                        Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                    )
                self.setItem(row, column, item)

    def show_sections(
        self, first: Sequence[Sequence[str]], second: Sequence[Sequence[str]], bold: Sequence[int]
    ) -> None:
        """Show two sections with a dark line between them; ``bold`` are the rows set in bold. The
        second's first row is its heading, over every column."""
        self.show_rows([*first, *second])
        if first and second:
            self.section_rule.row = len(first)
            self.setSpan(len(first), 0, 1, self.columnCount())
        for row in bold:
            for column in range(self.columnCount()):
                item = self.item(row, column)
                if item is not None:
                    font = item.font()
                    font.setBold(True)
                    item.setFont(font)

    def show_whole(self) -> None:
        """Never so low that a row must be scrolled to."""
        rows_px = self.verticalHeader().length() + self.horizontalHeader().sizeHint().height()
        self.setMinimumHeight(rows_px + 2 * self.frameWidth())


class LightDeliveredDialog(QDialog):
    """Non-modal: it stays open and follows the design.

    Attributes
    ----------
    shares : _Table
        The share delivered with all losses and counting rays only; or the phantom's shares.
    places : _Table
        Where rays are lost, largest share first.
    glass : _Table
        What each lens that counts loses in its glass and at its surfaces.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setWindowTitle(DELIVERED_TITLE)
        resize_within_screen(self, 680, 760)
        self.heading = QLabel()
        self.shares = _Table(("", "Share"))
        self.places_title = section_label("Rays lost")
        self.places = _Table(("Where", "Of the light collected"))
        self.glass_title = section_label("Lost in glass and at surfaces")
        self.glass = _Table(("Lens", "Coating", "Of the light reaching it"))
        self.notes = QLabel()
        for label in (self.heading, self.notes):
            label.setWordWrap(True)
            label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)

        layout = QVBoxLayout(self)
        layout.addWidget(self.heading)
        layout.addWidget(self.shares, stretch=2)
        layout.addWidget(self.places_title)
        layout.addWidget(self.places, stretch=2)
        layout.addWidget(self.glass_title)
        layout.addWidget(self.glass, stretch=3)
        layout.addWidget(self.notes)

    def show_collection(self, result: CollectionResult) -> None:
        """Show the light the objective collects (``core.collection``)."""
        self.setWindowTitle(DELIVERED_TITLE)
        self._show_losses(not result.unavailable_reason)
        self.notes.setText("\n".join(f"• {note}" for note in result.notes))
        if result.unavailable_reason:
            self.heading.setText(result.unavailable_reason)
            self.shares.show_rows([])
            return
        uncertainty = uncertainty_text(result)
        self.heading.setText(headline_text(result) + (f" ({uncertainty})" if uncertainty else ""))
        with_losses = percent_text(result.delivered) if result.transmission_included else "unknown"
        shares = [
            ("All losses counted", with_losses),
            ("Rays only, no glass or coating losses", percent_text(result.geometric)),
        ]
        if result.range_matters:
            shares.insert(
                1, ("Range: how the coatings do at an angle is assumed", range_text(result))
            )
        self.shares.show_rows(shares)
        self.places.setHorizontalHeaderLabels(["Where", counted_text(result).capitalize()])
        places, glass = [], []
        for each in result.wavelengths:
            at = f"{each.wavelength_nm:g} nm: " if len(result.wavelengths) > 1 else ""
            places += [(at + place, percent_text(share)) for place, share in each.losses.items()]
            if each.glass_behind is None:
                glass.append((at + "unknown", each.transmission_reason, "-"))
            else:
                rows = glass_rows(each.glass_behind)
                rows += ray_rows(each)
                glass += [(at + name, coating, lost) for name, coating, lost in rows]
        self.places.show_rows(places or [("None", "")])
        self.glass.show_rows(glass or [("None", "", "")])

    def show_target(self, light: LightOnTarget, glass: TransmissionResult) -> None:
        """Show how much of a beam lands on the detector or the image plane (#592): ``glass`` says what
        each lens loses along the central ray."""
        self._show_losses(not light.unavailable_reason)
        self.setWindowTitle(f"Light on {light.target}")
        self.notes.setText("\n".join(f"• {note}" for note in light.notes))
        if light.unavailable_reason:
            self.heading.setText(light.unavailable_reason)
            self.shares.show_rows([])
            return
        self.heading.setText(
            f"Of the light field {light.field_index} sends in, at {light.wavelength_nm:g} nm"
        )
        self.shares.show_rows(share_rows(light))
        self.shares.show_whole()
        self.places.setHorizontalHeaderLabels(["Where", "Of the light sent in"])
        places = [(place, percent_text(share)) for place, share in light.lost]
        self.places.show_rows(places or [("None", "")])
        rows = glass_rows(replace(glass, polarisation=None))  # which is among the shares above
        self.glass.show_rows(rows or [(glass.unavailable_reason or "None", "", "")])

    def show_phantom(
        self,
        heading: str,
        collected: Sequence[tuple[str, str]],
        emitted: Sequence[tuple[str, str]],
    ) -> None:
        """Show a tissue phantom's light: ``heading`` over the shares of what the objective
        collects, then, below a line, those of all that is emitted, whose first row is their
        heading. In bold: that heading, and the share the optics can be improved by (the
        second, with no glass or coating losses)."""
        self.setWindowTitle(DELIVERED_TITLE)
        self._show_losses(False)
        self.heading.setText(heading)
        bold = [1, len(collected)] if collected and emitted else []
        self.shares.show_sections(collected, emitted, bold)
        self.notes.setText("")

    def _show_losses(self, shown: bool) -> None:
        """Show or hide the two tables of losses, which a phantom does not have."""
        for widget in (self.places_title, self.places, self.glass_title, self.glass):
            widget.setVisible(shown)
