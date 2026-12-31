"""The custom parts drawer: the user's saved parts, and the form that designs a new one (#368).

It slides over the left of Analysis, as the lens catalogue does (``lens_browser.
CatalogueDrawer``), while a tool of the Custom button is on, and is laid out as the cage cube
drawer is (``drawer_page``): the saved parts of the tool's kind (``show_kind``) in a list on
the left, custom lenses, custom mirrors or saved assemblies, with Rename and the red cross
under it; on the right the form that designs a new part of that kind, saved into the list (an
assembly has none: it is saved from the bench). The bought beam expanders (#628) are listed the
same way, with neither form nor buttons. Choosing a part makes its ghost follow the
pointer. The user's tunable lenses (ETLs) are listed apart from the assemblies, with
a form of their own. The drawer is as wide as what it shows. This module only displays;
``custom_part_actions`` does the work.
"""

from __future__ import annotations

from PyQt6.QtCore import QSize, Qt, pyqtSignal
from PyQt6.QtWidgets import (
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from raycrafter.gui.drawer_page import ITEM_ROLE, DrawerPage
from raycrafter.gui.style import section_label
from raycrafter.gui.tool_icons import delete_icon

# What the drawer shows. An assembly is a saved part of two or more elements, or a live
# instrument: it has no form.
LENS, MIRROR, ASSEMBLY = "lens", "mirror", "assembly"
TUNABLE = "tunable lens"  # a custom ETL
EXPANDER = "beam expander"  # bought ones (#628), not the user's: no Rename or Delete
TITLES = {
    LENS: "Custom lenses",
    MIRROR: "Custom mirrors",
    ASSEMBLY: "Saved assemblies",
    TUNABLE: "Custom ETLs",
    EXPANDER: "Beam expanders",
}
LIST_HEADER = "Saved"
EXPANDER_HEADER = "Part"
FORM_TITLES = {LENS: "New lens", MIRROR: "New mirror", TUNABLE: "New ETL"}
NO_PARTS = {
    LENS: "No custom lenses yet",
    MIRROR: "No custom mirrors yet",
    ASSEMBLY: "No saved assemblies yet",
    TUNABLE: "No custom ETLs yet",
    EXPANDER: "No beam expanders",
}
LIST_WIDTH_PX = 190  # a part's label, e.g. "N-BK7 f=55 Ø52.4 equi (17.8 mm)", may be elided
FORM_TITLE_PX = 14
DELETE_BUTTON_PX = 22
QWIDGETSIZE_MAX = (1 << 24) - 1  # Qt's largest widget size: no maximum set


class CustomPartsPanel(DrawerPage):
    """The saved parts of one kind and the form that designs a new one.

    Parameters
    ----------
    forms : dict
        The form of each kind that has one (``LENS``, ``MIRROR``, ``TUNABLE``).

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
        super().__init__(TITLES[LENS], LIST_HEADER, LIST_WIDTH_PX)
        self.kind = LENS
        self.forms = forms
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
        # Why the chosen part cannot go on the bench, e.g. a beam it is not made for.
        self.refusal_label = QLabel()
        self.refusal_label.setWordWrap(True)
        self.refusal_label.hide()
        self.list_column.addWidget(self.refusal_label)
        buttons = QHBoxLayout()
        buttons.addWidget(self.rename_button)
        buttons.addStretch(1)
        buttons.addWidget(self.delete_button)
        self.list_column.addLayout(buttons)

        # The forms, one shown at a time, at the top; hidden ones take no room. They scroll
        # (up and down only) only on a screen too short for them.
        self.form_title = section_label(FORM_TITLES[LENS], FORM_TITLE_PX)
        self.form_holder = QWidget()
        holder_layout = QVBoxLayout(self.form_holder)
        holder_layout.setContentsMargins(0, 0, 0, 0)
        holder_layout.setSpacing(6)
        holder_layout.addWidget(self.form_title)
        for form in forms.values():
            holder_layout.addWidget(form)
        holder_layout.addStretch(1)
        self.form_scroll = form_scroll = QScrollArea()
        form_scroll.setWidget(self.form_holder)
        form_scroll.setWidgetResizable(True)
        form_scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        form_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        form_scroll.setStyleSheet(
            "QScrollArea, QScrollArea > QWidget > QWidget { background: transparent; }"
        )
        self.content.addWidget(form_scroll, stretch=1)

    def show_kind(self, kind: str) -> None:
        """Show the saved parts and the form of this kind (a key of ``forms``), or the
        saved assemblies or the beam expanders alone (``ASSEMBLY``, ``EXPANDER``)."""
        self.kind = kind
        self.show_refusal("")
        self.part_list.setHeaderLabels([EXPANDER_HEADER if kind == EXPANDER else LIST_HEADER])
        for button in (self.rename_button, self.delete_button):
            button.setVisible(kind != EXPANDER)
        self.title_label.setText(TITLES[kind])
        self.form_title.setVisible(kind in FORM_TITLES)
        self.form_title.setText(FORM_TITLES.get(kind, ""))
        for form_kind, form in self.forms.items():
            form.setVisible(form_kind == kind)
        self.note_label.setText(self.chosen_part() or "")
        # The drawer is as wide as the list and the form at its natural width, so that no box
        # is squeezed (the form scrolls only up and down, on a short screen).
        self.form_scroll.setVisible(kind in self.forms)
        if kind in self.forms:
            scroll_bar_px = self.form_scroll.verticalScrollBar().sizeHint().width()
            self.form_scroll.setMinimumWidth(self.forms[kind].sizeHint().width() + scroll_bar_px)
        layout = self.layout()
        if layout is not None:
            layout.activate()  # the new size now, for the drawer to fit
        self.width_changed.emit()

    def show_refusal(self, reason: str) -> None:
        """Say under the list why the chosen part cannot be placed; "" to say nothing."""
        self.refusal_label.setText(reason)
        self.refusal_label.setVisible(bool(reason))

    def shown_form(self) -> QWidget | None:
        """The form shown: that of the kind shown (None for assemblies and expanders)."""
        return self.forms.get(self.kind)

    def set_parts(self, part_labels: list[tuple[str, str]], chosen_name: str | None = None) -> None:
        """Fill the list with (label, part name) pairs.

        It chooses ``chosen_name``, or, without one, keeps the choice it had if it is still
        there, or else chooses the first part.
        """
        previous_name = chosen_name or self.chosen_part()
        self.part_list.blockSignals(True)
        self.clear_list()
        for label, name in part_labels:
            self.add_row(label, name, tooltip=name)
        if not part_labels:
            self.add_note(NO_PARTS[self.kind])
        named = [row for row in self.rows() if row.data(0, ITEM_ROLE) is not None]
        chosen = next(
            (row for row in named if row.data(0, ITEM_ROLE) == previous_name),
            named[0] if named else None,
        )
        self.part_list.setCurrentItem(chosen)
        self.part_list.blockSignals(False)
        self.note_label.setText(self.chosen_part() or "")
        for button in (self.rename_button, self.delete_button):
            button.setEnabled(bool(named))

    def chosen_part(self) -> str | None:
        """The name of the part chosen in the list, or None if none is."""
        row = self.part_list.currentItem()
        return None if row is None else row.data(0, ITEM_ROLE)

    def _emit_chosen(self) -> None:
        self.note_label.setText(self.chosen_part() or "")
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


def save_row(button: QPushButton) -> QWidget:
    """A form's last row: its "Save part" button at the right, as wide as its text."""
    row = QWidget()
    layout = QHBoxLayout(row)
    layout.setContentsMargins(0, 4, 0, 0)
    layout.addStretch(1)
    layout.addWidget(button)
    return row
