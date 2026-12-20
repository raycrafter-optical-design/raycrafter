"""The custom parts drawer: the user's saved parts, and the form that designs a new one (#368).

It slides over the left of Analysis, as the lens catalogue does (``lens_browser.
CatalogueDrawer``), while a tool of the Custom button is on. At the top, the saved parts of
the tool's kind (``show_kind``): custom lenses, with any saved assemblies under their own
heading, or custom mirrors. Choosing one makes its ghost follow the pointer; Rename and the
red cross act on the one chosen. Below, the form that designs a new part of that kind, saved
into the list. For the datasheet objective there is no list, only its settings
(``objective_settings``). This module only displays; ``custom_part_actions`` does the work.
"""

from __future__ import annotations

from collections.abc import Sequence

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.style import section_label
from raycrafter.gui.tool_icons import delete_icon

LENS, MIRROR, OBJECTIVE = "lens", "mirror", "objective"  # what the drawer shows
LIST_TITLES = {LENS: "Custom lenses", MIRROR: "Custom mirrors"}  # an objective has no list
FORM_TITLES = {LENS: "New lens", MIRROR: "New mirror", OBJECTIVE: "Datasheet objective"}
NO_PARTS = {LENS: "No custom lenses yet", MIRROR: "No custom mirrors yet"}
ASSEMBLIES_HEADING = "Assemblies"
LIST_HEIGHT_PX = 84  # about four parts: the form below needs the room more
DELETE_BUTTON_PX = 22
QWIDGETSIZE_MAX = (1 << 24) - 1  # Qt's largest widget size: no maximum set


class CustomPartsPanel(QWidget):
    """The saved parts of one kind and the form that designs a new one.

    Parameters
    ----------
    forms : dict
        The form of each kind (``LENS``, ``MIRROR``, ``OBJECTIVE``).

    Signals
    -------
    part_chosen(object)
        The name of the part chosen in the list, or None when none is.
    rename_requested(str), delete_requested(str)
        Rename or delete the part of this name.
    width_changed()
        Another form is shown, whose width the drawer must fit.
    """

    part_chosen = pyqtSignal(object)
    rename_requested = pyqtSignal(str)
    delete_requested = pyqtSignal(str)
    width_changed = pyqtSignal()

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
        # The forms, one shown at a time; hidden ones take no room, so a short form never
        # scrolls (a QStackedWidget is as tall as its tallest page).
        self.form_holder = QWidget()
        holder_layout = QVBoxLayout(self.form_holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        for form in forms.values():
            holder_layout.addWidget(form)
        self.form_scroll = form_scroll = QScrollArea()  # the form keeps its size on a small screen
        form_scroll.setWidget(self.form_holder)
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )

        # The saved parts: the objective's drawer has none.
        self.list_section = QWidget()
        list_layout = QVBoxLayout(self.list_section)
        list_layout.setContentsMargins(0, 0, 0, 0)
        list_layout.addWidget(self.list_title)
        list_layout.addWidget(self.part_list)
        list_layout.addLayout(buttons)

        layout = QVBoxLayout(self)
        layout.addWidget(self.list_section)
        layout.addWidget(self.form_title)
        layout.addWidget(form_scroll, 1)

    def show_kind(self, kind: str) -> None:
        """Show the saved parts and the form of this kind (``LENS`` or ``MIRROR``), or the
        objective's settings alone (``OBJECTIVE``)."""
        self.kind = kind
        self.list_section.setVisible(kind in LIST_TITLES)
        self.list_title.setText(LIST_TITLES.get(kind, ""))
        self.form_title.setText(FORM_TITLES[kind])
        for form_kind, form in self.forms.items():
            form.setVisible(form_kind == kind)
        # The drawer is never narrower than the form (it scrolls only up and down).
        scroll_bar_px = self.form_scroll.verticalScrollBar().sizeHint().width()
        self.form_scroll.setMinimumWidth(self.forms[kind].minimumSizeHint().width() + scroll_bar_px)
        self.width_changed.emit()

    def shown_form(self) -> QWidget:
        """The form shown: that of the kind shown."""
        return self.forms[self.kind]

    def set_parts(
        self,
        part_labels: list[tuple[str, str]],
        assembly_labels: Sequence[tuple[str, str]] = (),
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


def grid_form(parent: QWidget, rows: list[list[tuple[str | QLabel, QWidget]]]) -> QGridLayout:
    """Lay out a design form's labelled boxes, one or two to a row, so that it fits the
    drawer's height. A row of one pair spans the width; a pair with an empty label is a
    widget alone (a note, a button). A label may be given as a ``QLabel`` whose text changes."""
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
            layout.addWidget(label if isinstance(label, QLabel) else QLabel(label), row, 2 * column)
            span = 3 if len(pairs) == 1 else 1
            # A box of fixed width (the context bar's kind) stays beside its label.
            fixed_width = widget.maximumWidth() < QWIDGETSIZE_MAX
            alignment = Qt.AlignmentFlag.AlignLeft if fixed_width else Qt.AlignmentFlag(0)
            layout.addWidget(widget, row, 2 * column + 1, 1, span, alignment)
    layout.setRowStretch(len(rows), 1)
    return layout
