"""Optimise > A new design (#593): the search window (``raycrafter.gui.search_window``) in the program.

The window is made when first asked for. It stands on its own, not over the main window, so that
each can be brought to the front. While it is open a worker process stands by, as loading the optics
takes seconds; a search goes on if the window is closed, and ends, with its process, when RayCrafter
does. A design that is opened takes the place of the bench as one undo step.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from raycrafter.core.lens_swap_request import swap_problem
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.state import OpticalState, PlacedLens
from raycrafter.gui.style import style_sheet

if TYPE_CHECKING:
    from PyQt6.QtWidgets import QMenu

    from raycrafter.control.lens_search_jobs import LensSearchJobs
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.search_window import SearchWindow

MENU_ENTRY = "A new design\u2026"
BETTER_LENS_MENU = "A better lens"
NO_LENSES = "No lens on the bench"
BETTER_LENS_ENTRY = "Find a better lens\u2026"
MESSAGE_MS = 20000
ENDED = "The search for lenses has ended: Optimise > A new design\u2026 shows it"
NOT_OPENED = "Not opened: the bench of your lesson was kept."
OPENED_BRIEFLY = "Opened: Undo takes it back"  # with more to say behind it
OPENED = "Design opened: Undo brings the old one back"


class SearchActions:
    """Opens the search window, and puts its designs on the bench.

    Parameters
    ----------
    window : MainWindow
        The window whose bench the designs are opened on.
    """

    def __init__(self, window: MainWindow) -> None:
        self.window = window
        self.search_window: SearchWindow | None = None
        self.jobs: LensSearchJobs | None = None

    def show(self) -> None:
        """Optimise > A new design: open the window, or bring it to the front as it was left."""
        self._bring_to_front()

    def fill_better_lens_menu(self, menu: QMenu) -> None:
        """Optimise > A better lens: the lenses on the bench, in order; one that no other can take the
        place of is greyed, and says why."""
        menu.clear()
        menu.setToolTipsVisible(True)
        state = self.window.model.state
        for index, element in enumerate(state.elements):
            if not isinstance(element, PlacedLens) or element.is_objective:
                continue
            action = menu.addAction(f"{index + 1}. {element.name}")
            problem = swap_problem(state, index)
            action.setEnabled(problem is None)
            action.setToolTip(problem or "Find a better lens in its place")
            action.triggered.connect(
                lambda _checked=False, index=index: self.show_better_lens(index)
            )
        if menu.isEmpty():
            menu.addAction(NO_LENSES).setEnabled(False)

    def show_better_lens(self, element_index: int) -> None:
        """Find a better lens, in a lens's menu: the window, on the form for that lens."""
        from raycrafter.control.lens_search_jobs import BetterLensSearch  # as in _make_window

        self.window.finish_pending_redraw()  # an earlier change belongs to the design
        self._bring_to_front()
        assert self.search_window is not None and self.jobs is not None
        try:
            search = BetterLensSearch(lambda: self.window.model.state, element_index, self.jobs)
        except ValueError as problem:
            self.window.statusBar().showMessage(str(problem), MESSAGE_MS)
            return
        self.search_window.offer(search)

    def _bring_to_front(self) -> None:
        if self.search_window is None:
            self._make_window()
        assert self.search_window is not None and self.jobs is not None
        self.search_window.show()
        if self.search_window.isMinimized():
            self.search_window.showNormal()
        self.search_window.raise_()
        self.search_window.activateWindow()
        if self.search_window.running is None:
            self.jobs.keep_ready()

    def _make_window(self) -> None:
        # imported here, as the searches take a while to load and are not always wanted
        from raycrafter.control.lens_search_jobs import LensSearchJobs, joined_searches
        from raycrafter.control.past_searches import PastSearches
        from raycrafter.gui.search_pages import first_page_drawings
        from raycrafter.gui.search_window import SearchWindow

        self.jobs = LensSearchJobs()
        searches = joined_searches(self.jobs, lambda: self.window.model.state)
        self.search_window = SearchWindow(
            searches,
            first_page_drawings(),
            past=PastSearches(searches, lambda: self.window.model.state, self.jobs),
            own_source=lambda: (self.window.model.state, self.window.model.named_designs),
        )
        self.search_window.setStyleSheet(style_sheet())  # it is no child of the main window
        self.search_window.fit_to_screen()
        self.search_window.design_opened.connect(self.open_design)
        self.search_window.search_ended.connect(self._search_ended)
        self.search_window.closed.connect(self.jobs.let_go)

    def _search_ended(self) -> None:
        """Say that the search has ended to someone who closed its window meanwhile."""
        if self.search_window is not None and not self.search_window.isVisible():
            self.window.statusBar().showMessage(ENDED, MESSAGE_MS)

    def open_design(self, state: OpticalState, versions: Sequence[NamedDesign] = ()) -> None:
        """Put a design that was found on the bench, as one undo step, and show it. Its
        ``versions``, if it has more than one, the opened one first, are kept as named designs."""
        window = self.window
        if not window.lessons.leave_lesson("opening the design"):
            if self.search_window is not None:
                self.search_window.message.setText(NOT_OPENED)
            return
        window.finish_pending_redraw()  # an earlier change is a step of its own
        if versions:
            window.model.open_versions(list(versions))
        else:
            window.model.replace_bench(state)
        # The image plane is where the search put it, for the whole image and every colour
        lock_change = window.suit_lock_focus_to_chosen_design()
        window.aberrations.forget_lens()  # its lens was in the design before
        window.docked.frame_next_scene()
        window.side_view.zoom.fit()
        window.show_new_design()  # redraws, which makes it an undo step
        said = f"{OPENED} ({lock_change})" if lock_change else OPENED
        if versions and versions[0].note:
            opened = f"{OPENED_BRIEFLY} ({lock_change})." if lock_change else f"{OPENED_BRIEFLY}."
            said = f"{opened} {versions[0].note}"
        window.statusBar().showMessage(said, MESSAGE_MS)
        window.raise_()
        window.activateWindow()

    def stop(self) -> None:
        """End the search and every process, and close the window: RayCrafter ends."""
        if self.search_window is not None and self.jobs is not None:
            self.search_window.own.stop()
            self.jobs.close()
            self.search_window.comparison.stop()
            self.search_window.cancel()
            self.search_window.close()
            self.search_window.deleteLater()
            self.search_window = None
