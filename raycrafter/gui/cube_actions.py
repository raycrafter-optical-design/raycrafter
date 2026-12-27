"""What the Beam splitter cube tool does (#592): the link between the palette's tool, its context bar
page (``cube_settings``) and the bench.

With the tool, a ghost of a cube with the bar's settings follows the pointer, and a click places it,
as for a window (``ToolActions``). With Move, a selected cube shows the same page, and a change there
changes the cube. On the way back of a return pass it is the cube of the first pass that is shown
and changed.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from raycrafter.core.return_pass import layout
from raycrafter.core.state import AnyElement, PlacedLens, is_beam_splitter_cube
from raycrafter.gui.cube_settings import cube_settings_of
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions

STATUS_MESSAGE_MS = 5000


class CubeActions:
    """Carries out the Beam splitter cube tool for the main window.

    Parameters
    ----------
    tools : ToolActions
        The tool actions this belongs to; its window, bar and placement are used.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.tools = tools
        self.window = tools.window
        self.settings = tools.bar.cube_settings
        self.next_settings = cube_settings_of(self.window.model.make_cube())
        self.settings.settings_changed.connect(self.on_changed)

    def start_placement(self) -> None:
        """A ghost of a cube with the context bar's settings follows the pointer."""
        new_cube = self.window.model.make_cube(**self.next_settings)
        self.settings.show_cube(new_cube)
        self.tools._replace_placement([new_cube])

    def show_for(self, element: AnyElement | None) -> bool:
        """Show the page if a cube is selected; False if the element is something else."""
        if element is None or not is_beam_splitter_cube(element):
            return False
        self.tools.bar.show_page(Tool.ADD_BEAM_SPLITTER_CUBE)
        self._show(self.selected_index())
        return True

    def selected_index(self) -> int | None:
        """The index of the selected cube, as the light going in meets it; None without one."""
        index = self.window.side_view.selected_index
        state = self.window.model.state
        if index is None or index >= len(state.elements):
            return None
        if not is_beam_splitter_cube(state.elements[index]):
            return None
        places = layout(state)
        return index if places is None else places.first_pass_index(index)

    def on_changed(self, changed: dict) -> None:
        """A setting from the context bar: for the cube being placed, or the selected one. A
        refused one is explained in the status bar and not applied."""
        model, side_view = self.window.model, self.window.side_view
        placing = self.tools.tool == Tool.ADD_BEAM_SPLITTER_CUBE
        index = None if placing else self.selected_index()
        if not placing and index is None:
            return
        try:
            if index is None:
                wanted = {**self.next_settings, **changed}
                ghost = side_view.placement
                new_cube = model.make_cube(**wanted, z=ghost.elements[0].z if ghost else 0.0)
                self.next_settings = wanted  # only now it is known to be valid
                if ghost is not None:
                    side_view.update_ghost_elements([new_cube])
            else:
                model.set_cube(index, **changed)
        except ValueError as error:
            self.window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self._show(index)
            return
        self._show(index)
        if index is not None:
            # A run of small steps (arrow presses) in the size box is one undo step.
            self.window.request_update(undo_merge_key=("cube", index, *changed))

    def _show(self, index: int | None) -> None:
        """Show what the cube being placed (None) or on the bench really has."""
        model = self.window.model
        cube = None if index is None else model.state.elements[index]
        if not isinstance(cube, PlacedLens):
            cube = model.make_cube(**self.next_settings)
        self.settings.show_cube(cube)
