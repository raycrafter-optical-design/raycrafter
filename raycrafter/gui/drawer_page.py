"""The layout the parts drawers share: a title row, a list of parts on the left and what to
do with the chosen part on the right.

The cage cube drawer (``optomech_browser``, #450) and the custom parts drawer
(``custom_parts_panel``, #368) are laid out alike: a printed title with a note at its right
(what is chosen), then a narrow list in the lens list's look, headings in bold, and to its
right the pictures or the form. ``DrawerPage`` builds that frame; each drawer fills it.
"""

from __future__ import annotations

from typing import Any

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import (
    QAbstractItemView,
    QHBoxLayout,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.style import section_label

ITEM_ROLE = Qt.ItemDataRole.UserRole  # where a row of the list keeps what it names
MARGINS_PX = (10, 8, 10, 10)  # left, top, right, bottom
LIST_TO_CONTENT_PX = 10


class DrawerPage(QWidget):
    """A drawer's page: a title row, a list column on the left and content on the right.

    Parameters
    ----------
    title : str
        The printed title at the top left.
    list_header : str
        The list's column header.
    list_width_px : int
        The list column's width.

    Attributes
    ----------
    title_label, note_label : QLabel
        The title, and the note at the right of the title row (what is chosen).
    part_list : QTreeWidget
        The list: rows added with ``add_heading``, ``add_row`` and ``add_note``.
    list_column : QVBoxLayout
        The list, and anything to go under it (buttons) with ``addWidget``/``addLayout``.
    list_section : QWidget
        The list column, to hide where there is nothing to list.
    content : QVBoxLayout
        Where the drawer puts what acts on the chosen row.
    """

    def __init__(self, title: str, list_header: str, list_width_px: int) -> None:
        super().__init__()
        self.title_label = section_label(title)
        self.note_label = QLabel()
        self.note_label.setObjectName("panelValue")
        heading = QHBoxLayout()
        heading.setContentsMargins(8, 0, 10, 0)
        heading.addWidget(self.title_label)
        heading.addStretch()
        heading.addWidget(self.note_label)

        self.part_list = QTreeWidget()
        self.part_list.setObjectName("lensTree")  # the lens list's look
        self.part_list.setColumnCount(1)
        self.part_list.setHeaderLabels([list_header])
        self.part_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.part_list.setRootIsDecorated(False)
        self.list_section = QWidget()
        self.list_section.setFixedWidth(list_width_px)
        self.list_column = QVBoxLayout(self.list_section)
        self.list_column.setContentsMargins(0, 0, 0, 0)
        self.list_column.setSpacing(6)
        self.list_column.addWidget(self.part_list, stretch=1)

        self.content = QVBoxLayout()
        self.content.setSpacing(8)
        body = QHBoxLayout()
        body.setSpacing(LIST_TO_CONTENT_PX)
        body.addWidget(self.list_section)
        body.addLayout(self.content, stretch=1)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(*MARGINS_PX)
        layout.setSpacing(6)
        layout.addLayout(heading)
        layout.addLayout(body, stretch=1)

    # ------------------------------------------------------------------ the list

    def clear_list(self) -> None:
        """Empty the list."""
        self.part_list.clear()

    def add_heading(self, text: str) -> None:
        """A bold row that groups the rows under it; it cannot be chosen."""
        self._add_fixed_row(text, bold=True)

    def add_note(self, text: str) -> None:
        """A row that only says something (e.g. that there is nothing yet); not chosen."""
        self._add_fixed_row(text, bold=False)

    def add_row(self, text: str, item: Any, tooltip: str = "") -> QTreeWidgetItem:
        """A row that can be chosen, naming ``item``."""
        row = QTreeWidgetItem([text])
        row.setData(0, ITEM_ROLE, item)
        if tooltip:
            row.setToolTip(0, tooltip)
        self.part_list.addTopLevelItem(row)
        return row

    def rows(self) -> list[QTreeWidgetItem]:
        """Every row, in order."""
        return [
            self.part_list.topLevelItem(index)
            for index in range(self.part_list.topLevelItemCount())
        ]

    def chosen_item(self) -> Any:
        """What the chosen row names, or None if none is chosen."""
        rows = self.part_list.selectedItems()
        return rows[0].data(0, ITEM_ROLE) if rows else None

    def choose(self, item: Any) -> bool:
        """Choose the row naming ``item``; False if there is none."""
        for row in self.rows():
            if row.data(0, ITEM_ROLE) is not None and row.data(0, ITEM_ROLE) == item:
                self.part_list.setCurrentItem(row)
                return True
        return False

    def _add_fixed_row(self, text: str, bold: bool) -> None:
        row = QTreeWidgetItem([text])
        row.setFlags(Qt.ItemFlag.ItemIsEnabled if bold else Qt.ItemFlag.NoItemFlags)
        if bold:
            font = row.font(0)
            font.setBold(True)
            row.setFont(0, font)
        self.part_list.addTopLevelItem(row)
