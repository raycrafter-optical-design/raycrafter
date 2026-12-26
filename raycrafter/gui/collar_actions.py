"""What turning a correction collar does: the link between the context bar's collar controls
(``collar_settings``) and the bench. A run of small steps is one undo step.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt
from PyQt6.QtWidgets import QApplication

from raycrafter.core.correction_collar import has_collar
from raycrafter.core.state import AnyElement, PlacedLens

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions

STATUS_MESSAGE_MS = 8000


class CollarActions:
    """Turns the selected objective's correction collar, for the main window.

    Parameters
    ----------
    tools : ToolActions
        The tool actions this belongs to; its window and bar are used.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.window = tools.window
        self.bar = tools.bar
        self.settings = tools.bar.collar_settings
        self.settings.cover_glass_changed.connect(lambda value: self.turn(cover_glass_mm=value))
        self.settings.gap_changed.connect(lambda value: self.turn(gap_mm=value))
        self.settings.best_wanted.connect(self.set_for_bench)

    def show_for(self, element: AnyElement | None) -> bool:
        """Show the page if an objective with a collar is selected; False otherwise."""
        if not isinstance(element, PlacedLens) or not has_collar(element):
            return False
        self.settings.show_collar(element)
        self.bar.show_collar_page()
        return True

    def _selected(self) -> tuple[int, PlacedLens] | None:
        """The selected objective with a collar, and its index; None without one."""
        index = self.window.side_view.selected_index
        elements = self.window.model.state.elements
        if index is None or index >= len(elements):
            return None
        element = elements[index]
        if not isinstance(element, PlacedLens) or not has_collar(element):
            return None
        return index, element

    def turn(self, cover_glass_mm: float | None = None, gap_mm: float | None = None) -> None:
        """Turn the collar to a mark or a gap; a refusal is explained in the status bar."""
        selected = self._selected()
        if selected is None:
            return
        index, _lens = selected
        try:
            self.window.model.set_collar(index, cover_glass_mm=cover_glass_mm, gap_mm=gap_mm)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._show(index)
            return
        self._show(index)
        self.window.request_update(undo_merge_key=("collar", index))

    def set_for_bench(self) -> None:
        """Find and set the best gap for the glass and water on the bench, and say what it is."""
        selected = self._selected()
        if selected is None:
            return
        index, _lens = selected
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            setting = self.window.model.set_collar_for_bench(index)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            return
        finally:
            QApplication.restoreOverrideCursor()
        self._show(index)
        self.window.request_update()
        self.window.statusBar().showMessage(setting.text, STATUS_MESSAGE_MS)

    def _show(self, index: int) -> None:
        lens = self.window.model.state.elements[index]
        assert isinstance(lens, PlacedLens)
        self.settings.show_collar(lens)
