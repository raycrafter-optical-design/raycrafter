"""The custom parts drawer: the user's saved parts, and the form that designs a new one (#368).

It slides over the left of Analysis, as the lens catalogue does (``lens_browser.
CatalogueDrawer``), while a tool of the Custom button is on. At the top, the saved parts of
the tool's kind (``show_kind``): custom lenses, with any saved assemblies under their own
heading, or custom mirrors. Choosing one makes its ghost follow the pointer; Rename and the
red cross act on the one chosen. Below, the form that designs a new part of that kind, saved
into the list. This module only displays; ``custom_part_actions`` does the work.
"""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.style import section_label
from raycrafter.gui.tool_icons import delete_icon

LENS, MIRROR = "lens", "mirror"  # the kinds of part the drawer shows
LIST_TITLES = {LENS: "Custom lenses", MIRROR: "Custom mirrors"}
FORM_TITLES = {LENS: "New lens", MIRROR: "New mirror"}
NO_PARTS = {LENS: "No custom lenses yet", MIRROR: "No custom mirrors yet"}
ASSEMBLIES_HEADING = "Assemblies"
LIST_HEIGHT_PX = 84  # about four parts: the form below needs the room more
DELETE_BUTTON_PX = 22


class CustomPartsPanel(QWidget):
    """The saved parts of one kind and the form that designs a new one.

    Parameters
    ----------
    forms : dict
        The design form of each kind (``LENS``, ``MIRROR``).

    Signals
    -------
    part_chosen(object)
        The name of the part chosen in the list, or None when none is.
    rename_requested(str), delete_requested(str)
        Rename or delete the part of this name.
    """

    part_chosen = pyqtSignal(object)
    rename_requested = pyqtSignal(str)
    delete_requested = pyqtSignal(str)

    def __init__(self, forms: dict[str, QWidget]) -> None:
        super().__init__()
        self.kind = LENS
        self.forms = forms

        self.list_title = section_label(LIST_TITLES[LENS])
        self.part_list = QListWidget()
        self.part_list.setFixedHeight(LIST_HEIGHT_PX)
        self.part_list.currentItemChanged.connect(lambda _now, _before: self._emit_chosen())
        self.rename_button = QPushButton("Rename…")
        self.rename_button.setToolTip("Rename the chosen part")
        self.rename_button.clicked.connect(lambda _checked: self._request(self.rename_requested))
        self.delete_button = QPushButton()
        self.delete_button.setIcon(delete_icon())
        self.delete_button.setFlat(True)
        self.delete_button.setFixedSize(QSize(DELETE_BUTTON_PX, DELETE_BUTTON_PX))
        self.delete_button.setToolTip("Delete the chosen part")
        self.delete_button.clicked.connect(lambda _checked: self._request(self.delete_requested))
        buttons = QHBoxLayout()
        buttons.addWidget(self.rename_button)
        buttons.addStretch(1)
        buttons.addWidget(self.delete_button)

        self.form_title = section_label(FORM_TITLES[LENS])
        self.form_stack = QStackedWidget()
        for form in forms.values():
            self.form_stack.addWidget(form)
        form_scroll = QScrollArea()  # the form keeps its size on a small screen
        form_scroll.setWidget(self.form_stack)
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_title)
        layout.addWidget(self.part_list)
        layout.addLayout(buttons)
        layout.addWidget(self.form_title)
        layout.addWidget(form_scroll, 1)

    def show_kind(self, kind: str) -> None:
        """Show the list title and the form of this kind (``LENS`` or ``MIRROR``)."""
        self.kind = kind
        self.list_title.setText(LIST_TITLES[kind])
        self.form_title.setText(FORM_TITLES[kind])
        self.form_stack.setCurrentWidget(self.forms[kind])

    def set_parts(
        self,
        part_labels: list[tuple[str, str]],
        assembly_labels: list[tuple[str, str]] = (),  # type: ignore[assignment]
        chosen_name: str | None = None,
    ) -> None:
        """Fill the list with (label, part name) pairs, any assemblies under their own heading.

        It chooses ``chosen_name``, or, without one, keeps the choice it had if it is still
        there, or else chooses the first part.
        """
        previous_name = chosen_name or self.chosen_part()
        self.part_list.blockSignals(True)
        self.part_list.clear()
        for label, name in part_labels:
            self._add_row(label, name)
        if not part_labels:
            self._add_note(NO_PARTS[self.kind])
        if assembly_labels:
            self._add_note(ASSEMBLIES_HEADING, heading=True)
            for label, name in assembly_labels:
                self._add_row(label, name)
        rows = [self.part_list.item(row) for row in range(self.part_list.count())]
        named = [item for item in rows if item.data(Qt.ItemDataRole.UserRole) is not None]
        chosen = next(
            (item for item in named if item.data(Qt.ItemDataRole.UserRole) == previous_name),
            named[0] if named else None,
        )
        self.part_list.setCurrentItem(chosen)
        self.part_list.blockSignals(False)
        for button in (self.rename_button, self.delete_button):
            button.setEnabled(bool(named))

    def chosen_part(self) -> str | None:
        """The name of the part chosen in the list, or None if none is."""
        item = self.part_list.currentItem()
        return None if item is None else item.data(Qt.ItemDataRole.UserRole)

    def _add_row(self, label: str, name: str) -> None:
        item = QListWidgetItem(label)
        item.setData(Qt.ItemDataRole.UserRole, name)
        item.setToolTip(name)
        self.part_list.addItem(item)

    def _add_note(self, text: str, heading: bool = False) -> None:
        """A row that cannot be chosen: a heading, or the note that there are no parts."""
        item = QListWidgetItem(text)
        item.setFlags(Qt.ItemFlag.NoItemFlags)
        if heading:
            font = item.font()
            font.setBold(True)
            item.setFont(font)
        self.part_list.addItem(item)

    def _emit_chosen(self) -> None:
        self.part_chosen.emit(self.chosen_part())

    def _request(self, signal) -> None:
        name = self.chosen_part()
        if name is not None:
            signal.emit(name)


def grid_form(parent: QWidget, rows: list[list[tuple[str, QWidget]]]) -> QGridLayout:
    """Lay out a design form's labelled boxes, one or two to a row, so that it fits the
    drawer's height. A row of one pair spans the width; a pair with an empty label is a
    widget alone (a note, a button)."""
    layout = QGridLayout(parent)
    layout.setHorizontalSpacing(6)
    layout.setVerticalSpacing(4)
    layout.setColumnStretch(1, 1)
    layout.setColumnStretch(3, 1)
    for row, pairs in enumerate(rows):
        for column, (label, widget) in enumerate(pairs):
            if not label:
                layout.addWidget(widget, row, 2 * column, 1, 4 if len(pairs) == 1 else 2)
                continue
            layout.addWidget(QLabel(label), row, 2 * column)
            span = 3 if len(pairs) == 1 else 1
            layout.addWidget(widget, row, 2 * column + 1, 1, span)
    layout.setRowStretch(len(rows), 1)
    return layout
