"""Copy and paste of what is on the bench, in the side view.

Copy takes the selected element (or else the one under the pointer): the whole assembly or
instrument if it is in one. Paste makes its ghost follow the pointer, as when adding a part, and
a click puts it down. The copy is held by the window, not the system clipboard, so it can be
pasted into another design opened in the same window.
"""

from __future__ import annotations

import copy
import sys
from typing import TYPE_CHECKING

from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QMenu

from raycrafter.core.return_pass import part_index
from raycrafter.core.user_parts import UserPart, copy_from_bench
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

STATUS_MESSAGE_MS = 5000

# macOS adds an AutoFill entry (contacts, passwords) to a menu holding items called "Copy" and
# "Paste". A zero-width space inside each name looks the same but is not recognised.
COPY_TEXT = "C\u200bopy" if sys.platform == "darwin" else "Copy"
PASTE_TEXT = "P\u200baste" if sys.platform == "darwin" else "Paste"


class ElementClipboard:
    """The window's copied element, and the Edit menu's Copy and Paste."""

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.copied: UserPart | None = None

    def add_menu_actions(self, menu: QMenu) -> None:
        """Add Copy and Paste, with the system's own keys, to the Edit menu.

        A text or number box that has the keyboard keeps those keys for its own text.
        """
        self.copy_action = QAction(COPY_TEXT, menu)
        self.copy_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Copy))
        self.copy_action.triggered.connect(self.copy_current)
        self.paste_action = QAction(PASTE_TEXT, menu)
        self.paste_action.setShortcut(QKeySequence(QKeySequence.StandardKey.Paste))
        self.paste_action.triggered.connect(self.paste)
        menu.addSeparator()
        menu.addActions([self.copy_action, self.paste_action])

    def copy_current(self) -> None:
        """Copy the selected element, or else the one under the pointer."""
        side_view = self.window.side_view
        index = side_view.selected_index
        if index is None:
            index = side_view.hovered_index
        if index is None:
            self._say("Click an element on the bench to copy it")
        else:
            self.copy_element(index)

    def copy_element(self, element_index: int) -> None:
        """Copy one element, with the rest of its assembly or instrument."""
        state = self.window.model.state
        self.copied = copy_from_bench(state, part_index(state, element_index))
        paste_keys = QKeySequence(QKeySequence.StandardKey.Paste).toString(
            QKeySequence.SequenceFormat.NativeText
        )
        self._say(f"Copied {self.copied.name}: {paste_keys} to paste")

    def paste(self) -> None:
        """Start placing a new copy of what was copied."""
        if self.copied is None:
            self._say("Nothing has been copied")
            return
        self.window.tools.choose_tool(Tool.MOVE)  # ends any tool or placement in progress
        self.window.folded.show_straight()  # placing works on the straight view (#156)
        elements = copy.deepcopy(self.copied.elements)  # placing moves them
        self.window.start_element_placement(
            elements,
            self.copied.name if len(elements) > 1 else None,
            copy.deepcopy(self.copied.instrument),
        )

    def _say(self, message: str) -> None:
        self.window.statusBar().showMessage(message, STATUS_MESSAGE_MS)
