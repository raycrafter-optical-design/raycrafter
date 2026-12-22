"""What setting a lens's coating does (#316): the link between the context bar's coating controls
(``lens_coating_settings``), the lens menu and the bench.

The controls are shown for a selected lens whose coating the catalogue does not state. A coating
moves no ray, so a change traces nothing again and redraws no plot: it is one undo step, and
what counts the light (the status bar's readouts, their windows and the live report) follows a
moment later, once for a run of small steps.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING

from PyQt6.QtCore import QTimer

from raycrafter.core.lens_coating import coating_problem, settable_indices
from raycrafter.core.light_cut_policy import quick_light_cuts
from raycrafter.core.state import AnyElement, LensCoating, PlacedLens
from raycrafter.gui.safety_net import collected_failures, run_part_guarded

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMenu

    from raycrafter.gui.tool_actions import ToolActions

STATUS_MESSAGE_MS = 5000
SETTLE_MS = 120  # how long after the last change the readouts are worked out


class LensCoatingActions:
    """Sets the coating of the selected lens, or of its whole assembly, for the main window.

    Parameters
    ----------
    tools : ToolActions
        The tool actions this belongs to; its window and bar are used.
    """

    def __init__(self, tools: ToolActions) -> None:
        self.window = tools.window
        # The same controls on each page a lens of real glass may show.
        self.settings = tools.window.context_bar.all_lens_coating_settings
        for settings in self.settings:
            settings.coating_changed.connect(self.on_coating_changed)
        self.timer = QTimer()
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.refresh_light)

    def show_for(self, element: AnyElement | None) -> bool:
        """Show the element's coating on every page if it can be set, else hide the controls
        (their room stays). True if it can be set."""
        settable = (
            isinstance(element, PlacedLens)
            and coating_problem(element, self.window.model.catalog) is None
        )
        for settings in self.settings:
            settings.setVisible(settable)
            if settable:
                assert isinstance(element, PlacedLens)
                settings.show_lens(element)
        return settable

    def on_coating_changed(self, coating: LensCoating | None) -> None:
        """The context bar's coating: give it to the selected lens."""
        index = self.window.side_view.selected_index
        if index is not None and index < len(self.window.model.state.elements):
            self.set_coating(index, coating)

    def set_coating(
        self, element_index: int, coating: LensCoating | None, whole_assembly: bool = False
    ) -> None:
        """Give a lens, or every lens of its assembly that can have one, a coating; a refusal is
        explained in the status bar."""
        window = self.window
        window.finish_pending_redraw()  # a change not yet drawn is an undo step of its own
        try:
            window.model.set_lens_coating(element_index, coating, whole_assembly)
        except ValueError as error:
            window.statusBar().showMessage(str(error), STATUS_MESSAGE_MS)
            self.show_for(window.model.state.elements[element_index])
            return
        # A run of small steps (arrow presses) in a number box is one undo step; a choice from
        # the drop-down starts another.
        window.undo_merge_key = (
            "lens coating",
            element_index,
            whole_assembly,
            None if coating is None else coating.kind,
        )
        window.record_undo_step()
        self._keep_traces()
        self.timer.start(SETTLE_MS)

    def _keep_traces(self) -> None:
        """The rays drawn are still those of the design, which differs only in a coating: say so
        to what compares the two, and let the exact spots start again if they were still due."""
        window = self.window
        if window.settled_trace is None:
            return
        trace = window.settled_trace[1]
        window.settled_trace = (copy.deepcopy(window.model.evaluated_state()), trace)
        if window.model.state.light_guide is None:
            window.exact_spots.settled(trace)

    def refresh_light(self) -> None:
        """Bring what counts the light up to date: the readouts with their windows, the live
        report, and whether the bench is an edited design."""
        window = self.window
        if window.is_dragging() or window.update_timer.isActive() or window.slow_timer.isActive():
            return  # the slow path is due, and does all of this
        with quick_light_cuts(), collected_failures(window):
            for update in (
                window.glass_readout.refresh,
                window.collection_readout.refresh,
                window.reports.design_settled,
                window.design_bar.refresh,
            ):
                run_part_guarded(window, update)

    def add_menu_entry(self, menu: QMenu, element_index: int) -> None:
        """For a lens of an assembly, offer to give its coating to the assembly's other lenses
        whose coating can be set, if there are any."""
        model = self.window.model
        lens = model.state.elements[element_index]
        settable = settable_indices(model.state, element_index, model.catalog, whole_assembly=True)
        if not isinstance(lens, PlacedLens) or element_index not in settable or len(settable) < 2:
            return
        action = menu.addAction("Use coating for whole assembly")
        action.triggered.connect(
            lambda: self.set_coating(element_index, lens.coating, whole_assembly=True)
        )
