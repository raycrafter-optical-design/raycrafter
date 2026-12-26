"""View > Parts list… (#594): what to buy for the design on the bench.

One table: the parts to order, then what cannot be ordered as it stands. A click on a row
selects its element on the bench, and a further click the next one of the row; a click in the
"Page" column opens the supplier's page in the web browser. With the keyboard, the arrow keys go
through the table and Enter does what a click does. **Copy** puts the list on the
clipboard for a spreadsheet, **Save as CSV…** writes it to a file.

What is listed, and the text copied and saved, are ``raycrafter.core.parts_list``'s. The window
follows the bench once a change has settled, while it is open; never during a drag.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtCore import QModelIndex, Qt, QUrl, pyqtSignal
from PyQt6.QtGui import QDesktopServices, QGuiApplication, QKeyEvent, QShowEvent
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QMessageBox,
    QPushButton,
    QStackedWidget,
    QStyle,
    QStyledItemDelegate,
    QStyleOptionViewItem,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from raycrafter.core.parts_list import (
    EMPTY_NOTE,
    MOUNTS_NOTE,
    ORDER_HEADING,
    OTHER_HEADING,
    PartsList,
    csv_text,
    element_texts,
    order_notes,
    other_details,
    parts_list,
    tab_separated_text,
)

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

MENU_ENTRY = "Parts list\u2026"
HEADINGS = ("Qty", "Supplier", "Part", "Description", "Elements", "Page")
QUANTITY_COLUMN, PART_COLUMN, DESCRIPTION_COLUMN, PAGE_COLUMN = 0, 2, 3, 5
OPEN_PAGE = "Open \u2197"
NEXT_ELEMENT_TIP = "Click again for the next of its elements"
WINDOW_SIZE_PX = (900, 520)


class _PartsTable(QTableWidget):
    """The table, which says when Enter is pressed on a cell."""

    enter_pressed = pyqtSignal(int, int)  # the row and column of the current cell

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Enter is told; every other key does what it usually does."""
        if event is not None and event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.enter_pressed.emit(self.currentRow(), self.currentColumn())
            return
        super().keyPressEvent(event)


class _NoCellFrame(QStyledItemDelegate):
    """Draws no frame round the current cell: the chosen row is what counts."""

    def initStyleOption(self, option: QStyleOptionViewItem | None, index: QModelIndex) -> None:
        """As usual, but as if the table did not have the keyboard's focus."""
        super().initStyleOption(option, index)
        if option is not None:
            option.state &= ~QStyle.StateFlag.State_HasFocus


class PartsListWindow(QDialog):
    """The parts list of the bench, open beside the main window.

    Parameters
    ----------
    window : MainWindow
        The window whose bench is listed.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.main_window = window
        self.setWindowTitle("Parts list")
        self.parts = PartsList()
        self._element_ids: list[str] = []  # of the bench as listed, by element index
        self._row_elements: dict[int, list[str]] = {}  # table row -> its elements' ids
        self._row_links: dict[int, str] = {}

        self.table = _PartsTable(0, len(HEADINGS))
        self.table.setHorizontalHeaderLabels(HEADINGS)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(DESCRIPTION_COLUMN, QHeaderView.ResizeMode.Stretch)
        header.setDefaultAlignment(Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter)
        self.table.verticalHeader().setVisible(False)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setAlternatingRowColors(True)
        self.table.setItemDelegate(_NoCellFrame(self.table))
        self.table.setTabKeyNavigation(False)  # Tab goes on to the buttons
        self.table.setWordWrap(True)
        self.table.cellClicked.connect(self._cell_clicked)
        self.table.enter_pressed.connect(self._cell_clicked)
        # Widening or narrowing the description changes how many lines it takes.
        header.sectionResized.connect(lambda *_: self.table.resizeRowsToContents())

        self.empty_label = QLabel(EMPTY_NOTE)
        self.empty_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self.empty_label.setWordWrap(True)
        self.pages = QStackedWidget()
        self.pages.addWidget(self.table)
        self.pages.addWidget(self.empty_label)

        note = QLabel(MOUNTS_NOTE)
        note.setObjectName("hintLabel")

        self.copy_button = QPushButton("Copy")
        self.copy_button.setToolTip("Copy for a spreadsheet")
        self.copy_button.clicked.connect(self.copy)
        self.save_button = QPushButton("Save as CSV\u2026")
        self.save_button.clicked.connect(self.save_csv)
        self.close_button = QPushButton("Close")
        self.close_button.clicked.connect(self.close)
        buttons = QHBoxLayout()
        buttons.addWidget(self.copy_button)
        buttons.addWidget(self.save_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        for button in (self.copy_button, self.save_button, self.close_button):
            button.setAutoDefault(False)

        layout = QVBoxLayout(self)
        layout.addWidget(self.pages, stretch=1)
        layout.addWidget(note)
        layout.addLayout(buttons)
        self.resize(*WINDOW_SIZE_PX)

    # -------------------------------------------------------------- following the bench

    def open_on_bench(self) -> None:
        """Show the window, listing the bench as it is."""
        self.main_window.finish_pending_redraw()
        self.show()
        self.raise_()
        self.activateWindow()
        self._list_bench()

    def bench_settled(self) -> None:
        """A change of the bench has settled: list it again, if the window is open."""
        if self.isVisible():
            self._list_bench()

    def showEvent(self, event: QShowEvent) -> None:
        """Fit the window to a small screen."""
        super().showEvent(event)
        screen = self.screen() or QGuiApplication.primaryScreen()
        available = screen.availableGeometry()
        frame_px = self.frameGeometry().height() - self.height()
        self.resize(
            min(self.width(), available.width()), min(self.height(), available.height() - frame_px)
        )

    def _list_bench(self) -> None:
        model = self.main_window.model
        parts = parts_list(model.state, model.catalog)
        element_ids = [element.element_id for element in model.state.elements]
        if (parts, element_ids) == (self.parts, self._element_ids) and self.table.rowCount():
            return  # what is shown stands, with the row the user picked
        self.parts, self._element_ids = parts, element_ids
        self._fill_table()

    def _fill_table(self) -> None:
        self.table.clearSpans()
        self.table.setRowCount(0)
        self._row_elements, self._row_links = {}, {}
        if self.parts.to_order:
            self._add_heading(ORDER_HEADING)
        for order in self.parts.to_order:
            notes = order_notes(order)
            description = f"{notes}. {order.description}" if notes else order.description
            row = self._add_row(
                (
                    str(order.quantity),
                    order.supplier,
                    order.part_number,
                    description,
                    element_texts(order.elements),
                    "" if order.link is None else OPEN_PAGE,
                ),
                order.elements,
            )
            if order.link is not None:
                self._row_links[row] = order.link
                self.table.item(row, PAGE_COLUMN).setToolTip(order.link)
        if self.parts.not_to_order:
            self._add_heading(OTHER_HEADING)
        for other in self.parts.not_to_order:
            known = other_details(other)
            description = f"{known}. {other.reason}" if known else other.reason
            self._add_row(
                (
                    str(other.quantity),
                    "",
                    other.description,
                    description,
                    element_texts(other.elements),
                    "",
                ),
                other.elements,
            )
        self.table.resizeRowsToContents()
        self.pages.setCurrentWidget(self.empty_label if self.parts.is_empty else self.table)
        self.copy_button.setEnabled(not self.parts.is_empty)
        self.save_button.setEnabled(not self.parts.is_empty)

    def _add_heading(self, text: str) -> None:
        row = self.table.rowCount()
        self.table.insertRow(row)
        item = QTableWidgetItem(text)
        item.setFlags(Qt.ItemFlag.ItemIsEnabled)
        font = item.font()
        font.setBold(True)
        item.setFont(font)
        self.table.setItem(row, 0, item)
        self.table.setSpan(row, 0, 1, len(HEADINGS))

    def _add_row(self, cells: tuple[str, ...], elements: tuple[int, ...]) -> int:
        row = self.table.rowCount()
        self.table.insertRow(row)
        for column, text in enumerate(cells):
            item = QTableWidgetItem(text)
            side = (
                Qt.AlignmentFlag.AlignRight
                if column == QUANTITY_COLUMN
                else Qt.AlignmentFlag.AlignLeft
            )
            item.setTextAlignment(side | Qt.AlignmentFlag.AlignVCenter)
            if len(elements) > 1:
                item.setToolTip(NEXT_ELEMENT_TIP)
            self.table.setItem(row, column, item)
        self._row_elements[row] = [self._element_ids[index] for index in elements]
        return row

    # ------------------------------------------------------------------ user actions

    def _cell_clicked(self, row: int, column: int) -> None:
        if column == PAGE_COLUMN and row in self._row_links:
            QDesktopServices.openUrl(QUrl(self._row_links[row]))
        self._select_on_bench(self._row_elements.get(row, []))

    def _select_on_bench(self, element_ids: list[str]) -> None:
        """Select the row's first element, or the one after the selected one of the row (the
        bench selects one element at a time)."""
        elements = self.main_window.model.state.elements
        indices = [
            index for index, element in enumerate(elements) if element.element_id in element_ids
        ]
        if not indices:
            return  # the detector's row, or a heading
        side_view = self.main_window.side_view
        selected = side_view.selected_index
        following = indices.index(selected) + 1 if selected in indices else 0
        side_view.set_selected_element(indices[following % len(indices)])

    def copy(self) -> None:
        """Put the list on the clipboard, as tab-separated text with a header line."""
        clipboard = QGuiApplication.clipboard()
        assert clipboard is not None
        clipboard.setText(tab_separated_text(self.parts))

    def save_csv(self) -> None:
        """Ask for a file and write the list to it."""
        project_path = self.main_window.model.project_path
        name = "parts.csv" if project_path is None else f"{project_path.stem} parts.csv"
        folder = Path.home() if project_path is None else project_path.parent
        file_name, _ = QFileDialog.getSaveFileName(
            self, "Save the parts list", str(folder / name), "CSV files (*.csv)"
        )
        if file_name:
            self.write_csv(Path(file_name))

    def write_csv(self, path: Path) -> None:
        """Write the list to ``path``; a warning says why if it cannot be written."""
        try:
            path.write_text(csv_text(self.parts), encoding="utf-8-sig", newline="")
        except OSError as error:
            QMessageBox.warning(self, "Parts list", f"The list could not be saved: {error}")
