"""The table of the light's polarisation in the glass window (#592): for each wavelength, the light
behind each part, the share of it that is left, and what leaves a beam splitter cube the other way."""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QFont
from PyQt6.QtWidgets import QAbstractItemView, QHeaderView, QTableWidget, QTableWidgetItem, QWidget

from raycrafter.core.polarisation import PolarisationResult
from raycrafter.report.polarisation_report import HEADINGS, SHARE_COLUMN, polarisation_rows


class PolarisationTable(QTableWidget):
    """Read-only: a heading row per wavelength, then a row per part."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(0, len(HEADINGS), parent)
        self.setHorizontalHeaderLabels(HEADINGS)
        header = self.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setStretchLastSection(True)
        self.verticalHeader().setVisible(False)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)

    def whole_width_px(self) -> int:
        """How wide it is with every column whole."""
        columns = sum(
            max(self.sizeHintForColumn(column), self.horizontalHeader().sectionSizeHint(column))
            for column in range(self.columnCount())
        )
        return columns + self.verticalScrollBar().sizeHint().width() + 2 * self.frameWidth()

    def show_results(self, results: Sequence[PolarisationResult]) -> None:
        """Show these wavelengths instead of the last ones."""
        self.clearSpans()
        self.setRowCount(0)
        for result in results:
            row = self.rowCount()
            self.insertRow(row)
            title = QTableWidgetItem(f"{result.wavelength_nm:g} nm")
            font = QFont(self.font())
            font.setBold(True)
            title.setFont(font)
            self.setItem(row, 0, title)
            self.setSpan(row, 0, 1, len(HEADINGS))
            for values in polarisation_rows(result):
                row = self.rowCount()
                self.insertRow(row)
                for column, value in enumerate(values):
                    item = QTableWidgetItem(value)
                    if column == SHARE_COLUMN:
                        item.setTextAlignment(
                            Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter
                        )
                    self.setItem(row, column, item)
