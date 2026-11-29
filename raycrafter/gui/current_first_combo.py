"""RayCrafter's drop-down: its list always opens with the current choice at the top.

Every drop-down in RayCrafter is a ``CurrentFirstComboBox`` (a test checks that no plain
``QComboBox`` is made).
"""

from __future__ import annotations

from PyQt6.QtCore import Qt
from PyQt6.QtGui import QStandardItemModel
from PyQt6.QtWidgets import QComboBox, QListView, QWidget

# Where each entry stands in the usual order, kept on the entry itself. (UserRole alone holds
# the entry's data.)
USUAL_POSITION_ROLE = Qt.ItemDataRole.UserRole + 1


class CurrentFirstComboBox(QComboBox):
    """A drop-down whose list opens with the current choice in its top row.

    The list opens under the pointer, so its top row is the one highlighted first. With
    the current choice anywhere else, the highlight jumped from it to the top row as the
    list opened. The other choices follow in their usual order, the one they were added in.

    Read the choice with ``currentData()`` and set it with ``findData``: an entry's row
    changes as the choice does, its data does not.

    Parameters
    ----------
    parent : QWidget, optional
        The parent widget.
    """

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        # A plain list view: the native macOS popup ignores the style sheet (the highlighted
        # entry's text was unreadable) and moves the list so that the current entry sits over
        # the box, so the entries jumped about as one was picked.
        self.setView(QListView())

    def showPopup(self) -> None:
        """Move the current choice to the top (without counting as a change), then open."""
        if self.currentIndex() >= 0:
            self._put_current_first()
        view = self.view()
        assert view is not None  # set when the box was made
        view.setMinimumWidth(self.width())  # the list is as wide as the box
        super().showPopup()

    def _put_current_first(self) -> None:
        """Order the rows: the current choice, then the others in their usual order."""
        model = self.model()
        assert isinstance(model, QStandardItemModel)  # a QComboBox's own model
        positions = [self.itemData(row, USUAL_POSITION_ROLE) for row in range(self.count())]
        # Entries not numbered yet (added since the list was last opened) follow the others.
        next_position = 1 + max((each for each in positions if each is not None), default=-1)
        for row, position in enumerate(positions):
            if position is None:
                self.setItemData(row, next_position, USUAL_POSITION_ROLE)
                positions[row] = next_position
                next_position += 1

        current = positions[self.currentIndex()]
        wanted = [current, *sorted(each for each in positions if each != current)]
        if wanted == positions:
            return
        self.blockSignals(True)  # reordering does not change the choice
        entries = {position: model.takeRow(0) for position in positions}  # whole, with all data
        for position in wanted:
            model.appendRow(entries[position])
        self.setCurrentIndex(0)
        self.blockSignals(False)
