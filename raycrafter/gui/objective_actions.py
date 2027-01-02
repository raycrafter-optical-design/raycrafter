"""What the Objective tool does (#355, #587): the link between the objective's drawer
(``objective_panel``) and the bench.

While the tool is on, the drawer holds the values of the next objective, whose ghost follows the
pointer; a click places it with its principal plane there and goes back to Move with it selected.
A selected objective is changed in the same drawer, which closes when it is no longer selected.
An undo, or a change made by an agent or through the API, shows in the drawer at once, and leaves
the objective selected (``keeping_selection``).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TYPE_CHECKING

from raycrafter.core import instruments
from raycrafter.core.objective import AplanaticObjective
from raycrafter.core.objective_field_limit import AutomaticFieldLimit
from raycrafter.core.placement import light_goes_to_sample_at
from raycrafter.core.state import AnyElement, PlacedLens
from raycrafter.gui.tool_palette import Tool

if TYPE_CHECKING:
    from raycrafter.gui.tool_actions import ToolActions


class ObjectiveActions:
    """Carries out the Objective tool, and the changes to a selected objective.

    Parameters
    ----------
    tools : ToolActions
        The palette's tools: its window's ``objective_panel``, side view and model are used, and
        its ``_replace_placement`` starts the ghost.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.tools = tools
        self.window = tools.window
        self.panel = self.window.objective_panel
        # The next objective to be placed: at first a 20x, NA 0.8 one of a 180 mm tube lens.
        self.next_objective = AplanaticObjective(
            9.0, 0.8, working_distance_mm=0.6, field_limit=AutomaticFieldLimit()
        )
        self.selected_id: str | None = None  # the ``element_id`` of the one the drawer changes
        self.reselecting = False  # True while a redraw clears the selection to make it again
        self.panel.objective_changed.connect(self.on_objective_changed)
        self.window.side_view.ghost_turned.connect(self.on_ghost_turned)

    def start_placement(self) -> None:
        """A ghost of an objective with the drawer's values follows the pointer."""
        self.selected_id = None
        self.panel.note_label.setText("to be placed")
        # The way it will face behind what is on the bench; the ghost turns where that is not so
        to_sample = light_goes_to_sample_at(self.window.model.state, math.inf)
        self.panel.show_objective(self.next_objective, to_sample)
        self.tools._replace_placement(
            [self.window.model.make_objective(self.next_objective, to_sample=to_sample)]
        )

    def on_ghost_turned(self) -> None:
        """The ghost faces the other way than before: so does the diagram, and the hint says it."""
        ghost = self.window.side_view.placement
        if self.tools.tool != Tool.ADD_OBJECTIVE or ghost is None:
            return
        lens = ghost.elements[0]
        assert isinstance(lens, PlacedLens)  # the tool's own ghost
        self.panel.show_side(lens.flipped)
        self.window.show_placement_hint(lens.name)

    def selected(self) -> tuple[int, PlacedLens] | None:
        """The selected element's index and itself if it is a datasheet objective (and not an
        instrument's, whose recipe makes it), else None."""
        index = self.window.side_view.selected_index
        state = self.window.model.state
        if index is None or index >= len(state.elements):
            return None
        element = state.elements[index]
        if not is_objective(element) or instruments.instrument_id(state, index) is not None:
            return None
        assert isinstance(element, PlacedLens)  # as is_objective found
        return index, element

    def follow_selection(self) -> None:
        """With Move, the selection changed: open the drawer on a selected objective; close it
        when anything else, or nothing, is selected."""
        if self.reselecting:
            return
        window = self.window
        selected = self.selected()
        if selected is None:
            self.selected_id = None
            if not window.objective_drawer.isHidden():
                window.show_in_bottom_right(window.right_tabs)
            return
        lens = selected[1]
        assert lens.objective is not None  # as selected found
        self.panel.note_label.setText(lens.name)
        if lens.element_id == self.selected_id:  # selected again after a redraw of the design
            self.panel.follow(lens.objective, lens.flipped)  # keeps what is being typed
        else:
            self.panel.show_objective(lens.objective, lens.flipped)
        self.selected_id = lens.element_id
        window.show_in_bottom_right(self.panel)

    def show_selected(self) -> None:
        """Bring the drawer up to date with the selected objective, if one is."""
        selected = self.selected()
        if self.tools.tool != Tool.MOVE or selected is None:
            return
        lens = selected[1]
        assert lens.objective is not None  # as selected found
        self.panel.note_label.setText(lens.name)
        self.panel.follow(lens.objective, lens.flipped)

    @contextmanager
    def keeping_selection(self) -> Iterator[None]:
        """Round a redraw of a changed design, which clears the selection: select the drawer's
        objective again if it is still on the bench (the drawer stays open), or close it."""
        kept_id = self.selected_id
        if kept_id is None:
            yield
            return
        self.reselecting = True
        try:
            yield
            elements = self.window.model.state.elements
            index = next(
                (
                    index
                    for index, element in enumerate(elements)
                    if element.element_id == kept_id and is_objective(element)
                ),
                None,
            )
        finally:
            self.reselecting = False
        if index is None:
            self.follow_selection()
        else:
            self.window.side_view.set_selected_element(index)

    def on_objective_changed(self, objective: AplanaticObjective, names: tuple[str, ...]) -> None:
        """The drawer's values changed (those of ``names``): change the objective being placed,
        or the selected one."""
        window = self.window
        if self.tools.tool == Tool.ADD_OBJECTIVE:
            self.next_objective = objective
            ghost = window.side_view.placement
            if ghost is not None:
                old_lens = ghost.elements[0]
                assert isinstance(old_lens, PlacedLens)  # the tool's own ghost
                new_lens = window.model.make_objective(
                    objective, old_lens.z, to_sample=old_lens.flipped
                )
                window.side_view.replace_ghost_as_it_faces(new_lens)  # cheap: no new placement
                window.show_placement_hint(new_lens.name)
            return
        selected = self.selected()
        if selected is None:
            return
        index = selected[0]
        window.model.set_objective(index, objective)
        # A run of small steps (arrow presses) in one box is one undo step.
        window.request_update(undo_merge_key=("objective", index, *names))


def is_objective(element: AnyElement | None) -> bool:
    """Whether an element is a datasheet objective."""
    return isinstance(element, PlacedLens) and element.is_objective
