"""The window that searches the catalogue for lenses (#593): one for every kind of search.

It goes through the same four steps whatever is built: **choose** what to build from drawings, give a
few **values**, watch it **search**, and **compare** about ten designs, of which one can be opened on
the bench. "Find a better lens..." in a lens's menu starts at the second step. Every page leads back
to the first one, "All searches"; a search under way goes on meanwhile (``RunningBar``).

The window knows no optics and no search. It is given the searches (``core.search_report.Search``),
each with its form, and shows the progress and the report they hand back; ``core.search_report`` is
the whole interface. It is not modal: the main window stays usable while it searches, and nothing on
the bench changes until a design is opened, which the main window does
(``raycrafter.gui.search_actions``), as one undo step, when it gets ``design_opened``.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QEvent, QPoint, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QKeyEvent, QResizeEvent
from PyQt6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.collection_adapter import asked_scene
from raycrafter.core.collection_scene import CollectionScene
from raycrafter.core.folded_drawing import FoldedDrawing
from raycrafter.core.image_scene import ImageScene, asked_image_scene
from raycrafter.core.past_search_words import found_words, when_in_sentence
from raycrafter.core.saved_searches import NEWER_VERSION, OLDER_VERSION, SavedSearch
from raycrafter.core.search_report import RunningSearch, Search, SearchReport
from raycrafter.gui import trash
from raycrafter.gui.comparison_opener import ComparisonOpener
from raycrafter.gui.elided_label import ElidedLabel
from raycrafter.gui.own_designs import (
    OTHER_VERSION,
    AddedDesign,
    BenchSource,
    OwnDesigns,
    join_own_designs,
)
from raycrafter.gui.past_searches_page import PastSearchesPage
from raycrafter.gui.result_files import (
    ask_for_folder,
    ask_what_to_open,
    ask_where_to_save,
    day,
    export_benches,
)
from raycrafter.gui.scrolling_dialog import ContentScroller
from raycrafter.gui.search_compare import ComparePage, SearchedPanel
from raycrafter.gui.search_curve import CurveAsker
from raycrafter.gui.search_detail import CloseLook
from raycrafter.gui.search_list import (
    compared_figures,
    compared_names,
)
from raycrafter.gui.search_pages import ChoosePage, NothingPage, RunningPage, time_left_text
from raycrafter.gui.search_trail import (
    CHOOSE,
    COMPARE,
    SEARCHING,
    VALUES,
    RunningBar,
    StepTrail,
)
from raycrafter.gui.search_values import FOLD_ICON_PX, ValuesPage, fold_icon
from raycrafter.gui.style import section_label
from raycrafter.report.comparison import ComparedDesign

if TYPE_CHECKING:
    from raycrafter.control.past_searches import AskedSearch, PastSearches

USUAL_SIZE = QSize(1180, 720)
SMALLEST_SIZE = QSize(720, 400)
UNSCROLLED_SIZE = QSize(1040, 640)  # below it the pages scroll, never the buttons
LEAST_PAGES_SIZE, LEAST_LIST_SIZE = QSize(1000, 470), QSize(660, 180)
TITLE_BAR_PX = 32  # room for it, where the system draws one
POLL_MS = 200
CHOOSE_TITLE = "What would you like to build?"
OPENED = "Opened on the bench. Undo there takes it back."
ALL_SEARCHES = "All searches"
ONE_AT_A_TIME = "This search is still going on: cancel it to look for another lens."
FINISHING = "Finishing with the best designs so far"
SEARCH, SHOW_RESULTS, SEARCH_AGAIN = "Search", "Show results", "Search again"
PAST_SEARCHES = "Past searches"
NONE_SAVED = "No search has been run yet"
PAST_WORDS = "Click a search to see what it found."
CLEAR_QUESTION = "Delete all saved searches? This cannot be undone."
CLEAR_TO_TRASH_QUESTION = f"Move all saved searches to the {trash.TRASH_NAME}?"
REMOVE_QUESTION = "Delete this saved search? This cannot be undone."
IN_THE_TRASH = (
    f"Moved to the {trash.TRASH_NAME}. To have it back, take it out of there and choose "
    "\u201cOpen results\u2026\u201d."
)
NO_TRASH_QUESTION = (
    f"It could not be moved to the {trash.TRASH_NAME}. Delete it instead? This cannot be undone."
)
NOT_REMOVED = "It could not be removed: RayCrafter may not write to the folder it is in."
NOT_ALL_FILLED = "Some of its values could not be filled in: look through them."
BENCH_CHANGED = "your bench has changed since: a design opens with the bench as it was then"


@dataclass
class ShownResult:
    """A result that can be looked at.

    Attributes
    ----------
    report : SearchReport
    search : Search
        The one that has its designs: not always the one that would be started next.
    saved : SavedSearch or None
        Where it was brought back from the disk.
    is_from_list : bool
        True if the form does not have its values yet, as it was chosen among the past searches.
    asked : AskedSearch or None
        What it was started with; the form may have been changed since.
    ended_at : float
        When, in seconds since 1970.
    file : SavedSearch or None
        Where it is kept on the disk, whether it was brought back or is new.
    """

    report: SearchReport
    search: Search
    saved: SavedSearch | None = None
    is_from_list: bool = False
    asked: AskedSearch | None = None
    ended_at: float = field(default_factory=time.time)
    file: SavedSearch | None = None


@dataclass(frozen=True)
class Failure:
    """Why the last search failed: kept until another one is started."""

    search: Search
    asked: AskedSearch | None
    words: str
    ended_at: float = field(default_factory=time.time)


class Pages(QStackedWidget):
    """The pages of the window. They fit in ``LEAST_PAGES_SIZE``: the lists and texts that may need
    more scroll within a page, so none asks for the height of its text at its full length. The list
    of past searches needs less."""

    def __init__(self) -> None:
        super().__init__()
        self.currentChanged.connect(lambda _index: self.updateGeometry())

    def minimumSizeHint(self) -> QSize:  # noqa: N802  (Qt's name)
        is_list = isinstance(self.currentWidget(), PastSearchesPage)
        return LEAST_LIST_SIZE if is_list else LEAST_PAGES_SIZE

    def hasHeightForWidth(self) -> bool:  # noqa: N802  (Qt's name)
        return False


class SearchWindow(QDialog):
    """The window (see the module docstring).

    Parameters
    ----------
    searches : sequence of Search
        In the order of the first page.
    drawings : mapping of str to (FoldedDrawing, int or None)
        For the first page: each form's drawing, by its key, and the element pointed out in it.
    parent : QWidget, optional
    past : PastSearches, optional
        The searches that were run before; without it none is saved or offered.
    own_source : callable, optional
        Gives the bench and its named designs, to add to a result; none can be without it or ``past``.

    Signals
    -------
    design_opened(object, object)
        The ``OpticalState`` of a design to be opened on the bench, and the versions to keep of it
        (a list of ``NamedDesign``, the opened one first; empty if there is only the one).
    search_ended()
        A search has its result, or has failed; not sent when it was cancelled.
    closed()
        The window was closed; a search under way goes on.
    """

    design_opened = pyqtSignal(object, object)
    search_ended = pyqtSignal()
    closed = pyqtSignal()

    def __init__(
        self,
        searches: Sequence[Search],
        drawings: Mapping[str, tuple[FoldedDrawing, int | None]],
        parent: QWidget | None = None,
        past: PastSearches | None = None,
        own_source: BenchSource | None = None,
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Lens optimiser")
        self.past = past
        self.matched: SavedSearch | None = None  # that gives what the form asks for
        self.asked_search: AskedSearch | None = None  # what the one under way was started with
        self.searches = {search.form.key: search for search in searches}
        self.search: Search | None = None
        self.running: RunningSearch | None = None
        self.running_search: Search | None = None  # whose it is; the user may look at another
        self.running_asked = ""  # what it was asked for: the form may have been changed since
        self.is_finishing = False  # it was told to end with the best so far
        self.results: dict[str, ShownResult] = {}  # the last of each search, by its form's key
        self.ended_unseen = ""  # the form's key of a search that ended while another page showed
        self.ended: ShownResult | None = (
            None  # its result, which takes the last one's place once seen
        )
        self.failure = ""  # why it failed, if it did
        self.last_failure: Failure | None = None  # the same, also once it was seen
        self.values_pages: dict[str, ValuesPage] = {}
        self.last_of_family: dict[str, str] = {}  # the form's key last used, by the family's name
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(POLL_MS)
        self.poll_timer.timeout.connect(self.poll)
        self.curves = CurveAsker(self)
        self.comparison = ComparisonOpener(self)
        self.own = OwnDesigns(self)
        self._build_widgets(drawings)
        join_own_designs(self, own_source if past is not None else None)
        self.comparison.stage.connect(self._comparison_stage)
        self.curves.ready.connect(lambda _key: self._show_curve())
        self.compare_page.designs.design_chosen.connect(lambda _key: self._design_chosen())
        self.setMinimumSize(SMALLEST_SIZE)
        self.resize(USUAL_SIZE)
        self.show_page(self.choose_page)

    # ------------------------------------------------------------------ setup

    def _build_widgets(self, drawings: Mapping[str, tuple[FoldedDrawing, int | None]]) -> None:
        self.title = section_label(CHOOSE_TITLE, 23)
        self.title.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.asked = ElidedLabel()
        self.asked.setObjectName("sliderLabel")
        self.trail = StepTrail()
        self.all_button = QPushButton(ALL_SEARCHES)
        self.all_button.setToolTip("Back to the first page. A search that is running goes on.")
        self.running_bar = RunningBar()
        words = QVBoxLayout()
        words.setSpacing(0)
        words.addWidget(self.title)
        words.addWidget(self.asked)
        head = QHBoxLayout()
        head.setSpacing(16)
        head.addWidget(self.all_button, 0, Qt.AlignmentFlag.AlignTop)
        head.addLayout(words, 1)
        head.addWidget(self.trail, 0, Qt.AlignmentFlag.AlignTop)

        self.choose_page = ChoosePage(
            [search.form for search in self.searches.values()], dict(drawings)
        )
        self.running_page = RunningPage()
        self.compare_page = ComparePage()
        self.close_page = CloseLook()
        self.nothing_page = NothingPage()
        self.past_page = PastSearchesPage()
        self.pages = Pages()
        for page in (
            self.choose_page,
            self.running_page,
            self.compare_page,
            self.close_page,
            self.nothing_page,
            self.past_page,
        ):
            self.pages.addWidget(page)

        self.past_button = QPushButton(PAST_SEARCHES)
        self.past_button.setObjectName("mainButton")  # nothing else is blue on the first page
        self.back_button = QPushButton("Back")
        self.searched_button = QPushButton("What was searched")
        self.searched_button.setObjectName("foldButton")
        self.searched_button.setCheckable(True)
        self.searched_button.setIconSize(QSize(FOLD_ICON_PX, FOLD_ICON_PX))
        self.searched_button.setIcon(fold_icon(False))
        self.message = QLabel()
        self.message.setObjectName("sliderLabel")
        self.message.setWordWrap(True)  # why a search failed may be a long sentence
        self.again_button = QPushButton(SEARCH_AGAIN)
        self.main_button = QPushButton(SEARCH)
        self.main_button.setObjectName("mainButton")
        self.close_button = QPushButton("Close")
        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addWidget(self.past_button)
        buttons.addWidget(self.back_button)
        buttons.addWidget(self.searched_button)
        buttons.addWidget(self.message, 1)
        buttons.addWidget(self.again_button)
        buttons.addWidget(self.main_button)
        buttons.addWidget(self.close_button)
        for button in (
            self.all_button,
            self.past_button,
            self.back_button,
            self.searched_button,
            self.again_button,
            self.main_button,
            self.close_button,
        ):
            button.setAutoDefault(False)  # Enter ends the typing of a number, and no more

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(12)
        layout.addLayout(head)
        layout.addWidget(self.running_bar)
        self.saved_words = ElidedLabel()  # that a result is an earlier one
        self.saved_words.setObjectName("hintLabel")
        layout.addWidget(self.saved_words)
        holder = QWidget()  # else the scroll area asks the pages' layout, not ``Pages``
        around = QVBoxLayout(holder)
        around.setContentsMargins(0, 0, 0, 0)
        around.addWidget(self.pages)
        self.pages_scroller = ContentScroller(holder)
        layout.addWidget(self.pages_scroller, 1)
        layout.addLayout(buttons)
        self.searched_panel = SearchedPanel(self)

        self.all_button.clicked.connect(lambda: self.show_page(self.choose_page))
        self.running_bar.wanted.connect(self.show_running)
        self.trail.step_wanted.connect(self.go_to_step)
        self.choose_page.chosen.connect(self.choose_card)
        self.past_button.clicked.connect(self.show_past)
        self.past_page.opened.connect(self.show_saved)
        self.past_page.change_wanted.connect(self.change_saved)
        self.past_page.remove_wanted.connect(self.remove_saved)
        self.past_page.clear_wanted.connect(self.clear_saved)
        self.past_page.open_wanted.connect(self.open_results)
        self.compare_page.save_button.results_wanted.connect(self.save_results)
        self.compare_page.save_button.benches_wanted.connect(self.export_benches)
        self.nothing_page.change_wanted.connect(self.change_value)
        self.nothing_page.beside_wanted.connect(lambda: self.show_page(self.compare_page))
        self.compare_page.look_closer.connect(self.look_closer)
        self.compare_page.open_wanted.connect(self.open_design)
        self.compare_page.compare_wanted.connect(self.compare_designs)
        self.compare_page.designs.tick_refused.connect(self.message.setText)
        self.close_page.step.connect(self._step_design)
        self.back_button.clicked.connect(self.go_back)
        self.main_button.clicked.connect(self._main_button)
        self.again_button.clicked.connect(self.start)
        self.close_button.clicked.connect(self.close)
        self.searched_button.toggled.connect(self._show_searched)

    def add_own(self, added: AddedDesign) -> None:
        """Have a design judged beside those of the result that shows."""
        if self.result is not None:
            self.own.add(self.result, added)

    def other_version_note(self, result: ShownResult) -> str:
        """What a design added now to this result says, if another version ran the search."""
        saved = result.saved or result.file
        if self.past is None or saved is None:
            return ""
        marks = self.past.marks(saved)
        for mark, which in ((OLDER_VERSION, "an older"), (NEWER_VERSION, "a newer")):
            if mark in marks:
                return OTHER_VERSION.format(which)
        return ""

    def say_own(self) -> None:
        """Say which design is being judged, or why one was not added."""
        self.compare_page.judging_line.say(*self.own.words_of(self.result))

    def own_judged(self, result: ShownResult) -> None:
        """A design was added to this result: save it, and show it if the result shows."""
        if self.past is not None and result.file is not None and result.asked is not None:
            self.past.keep_again(result.file, result.asked, result.search, result.report)
        if result is not self.result:
            return
        if self.page is self.nothing_page:
            self._show_report(result.report)
        else:
            self.compare_page.update_report(result.report)

    def fit_to_screen(self) -> None:
        """As large as usual, or as the screen has room for."""
        screen = self.screen()
        if screen is not None:
            room = screen.availableGeometry().size() - QSize(0, TITLE_BAR_PX)
            self.resize(USUAL_SIZE.boundedTo(room).expandedTo(SMALLEST_SIZE))

    # ------------------------------------------------------------------ the steps

    @property
    def page(self) -> QWidget:
        """The page that shows."""
        page = self.pages.currentWidget()
        assert page is not None
        return page

    @property
    def result(self) -> ShownResult | None:
        """The last result of the search chosen."""
        return self.results.get(self.search.form.key) if self.search is not None else None

    @property
    def report(self) -> SearchReport | None:
        """Its report, for the use of the wavelengths that is chosen."""
        if self.result is None:
            return None
        page, report = self.compare_page, self.result.report
        return page.report if page.whole is report else report

    @property
    def values_page(self) -> ValuesPage | None:
        """The form of the search chosen."""
        return self.values_pages.get(self.search.form.key) if self.search is not None else None

    def show_page(self, page: QWidget) -> None:
        """Go to a page: its title, what the buttons do, and the step it belongs to."""
        self.pages.setCurrentWidget(page)
        self.pages_scroller.scroll_past_boxes()
        self.searched_button.setChecked(False)
        self.message.setText("")
        values = page is self.values_page
        running = page is self.running_page
        close_look = page is self.close_page
        comparing = page is self.compare_page or close_look
        first, past = page is self.choose_page, page is self.past_page
        step = CHOOSE if first or past else VALUES if values else SEARCHING if running else COMPARE
        self.title.setText(
            PAST_SEARCHES
            if past
            else CHOOSE_TITLE
            if self.search is None or step == CHOOSE
            else self.search.form.name
        )
        asked = PAST_WORDS if past else ""
        if self.search is not None and step == VALUES:
            asked = self.search.form.sentence
        elif step == COMPARE and self.report is not None:
            asked = self.report.asked  # the values may have been changed since
        elif step == SEARCHING:
            asked = self.running_asked
        self.asked.set_full_text(asked)
        self.asked.setToolTip(asked)
        self.all_button.setVisible(not first)
        self.back_button.setVisible(not first)
        self.past_button.setVisible(first and self.past is not None)
        self._show_past_button()
        is_open = self._can_go_to_values()
        self.back_button.setEnabled(step != COMPARE or close_look or is_open)
        self.back_button.setToolTip("" if self.back_button.isEnabled() else self._why_no_values())
        self.back_button.setText(
            "Cancel"
            if running
            else "All designs"
            if close_look
            else "Change the values"
            if step == COMPARE
            else "Back"
        )
        self.searched_button.setVisible(comparing)
        self.main_button.setVisible(values or running or close_look)
        self.main_button.setText(
            "Finish now" if running else "Open on the bench" if close_look else SEARCH
        )
        self.main_button.setEnabled(
            self._can_search(self.values_page.is_ready)
            if values and self.values_page is not None
            else True
        )
        self._keep_room_for_buttons(values)
        self._look_for_saved()
        self.saved_words.set_full_text(self._saved_words() if step == COMPARE else "")
        self.saved_words.setVisible(bool(self.saved_words.full_text))
        open_steps = {CHOOSE}
        if self.search is not None and is_open:
            open_steps.add(VALUES)
        if self.running is not None:
            open_steps.add(SEARCHING)
        if self.report is not None or self._has_ended(self.search):
            open_steps.add(COMPARE)
        self._show_running_bar()
        self.trail.show_step(step, open_steps)
        self.trail.setVisible(not past)  # it is none of the steps
        if page is self.choose_page:
            self.choose_page.look_again()
            self.choose_page.cards[0].setFocus()
        elif page is self.compare_page:
            self.compare_page.designs.setFocus()
        elif past:
            self.past_page.take_focus()

    def choose_card(self, key: str) -> None:
        """Start on the search of a card: of a family, on the one that was used last."""
        family = self.searches[key].form.family
        self.choose(key if family is None else self.last_of_family.get(family.name, key))

    def choose_sibling(self, key: str) -> None:
        """Go to another search of the same card, from the drop-down on top of its form."""
        self.choose(key)
        page = self.values_page
        if page is not None and page.family_box is not None:
            page.family_box.setFocus(Qt.FocusReason.OtherFocusReason)

    def choose(self, key: str) -> None:
        """Start on the search of that key: show its form, as it was left."""
        self.search = self.searches[key]
        if self.search.form.family is not None:
            self.last_of_family[self.search.form.family.name] = key
        if key not in self.values_pages:
            page = ValuesPage(self.search.form_to_start())
            page.ready_changed.connect(self._ready_changed)
            page.sibling_wanted.connect(self.choose_sibling)
            self.values_pages[key] = page
            self.pages.addWidget(page)
        page = self.values_pages[key]
        self.show_page(page)
        page.go_to(page.form.rows[0].key)

    def offer(self, search: Search) -> None:
        """Start on a search that is not on the first page, made for the design on the bench: show
        its form. One like it that is under way is shown instead, as one runs at a time."""
        key = search.form.key
        if self.running_search is not None and self.running_search.form.key == key:
            self.show_running()
            self.message.setText(ONE_AT_A_TIME)
            return
        self.searches[key] = search
        self.results.pop(key, None)  # what was found for the bench as it was then
        if self.ended_unseen == key:
            self.ended_unseen, self.failure, self.ended = "", "", None
        self._choose_afresh(key)

    def _choose_afresh(self, key: str) -> None:
        """``choose``, with a form as it starts."""
        page = self.values_pages.pop(key, None)
        self.choose(key)
        if page is not None:
            self.pages.removeWidget(page)
            page.deleteLater()

    def change_value(self, key: str = "") -> None:
        """Go back to the form, to one of its rows if that is given. A result that was chosen among the
        past searches first fills in the values it was found with."""
        result = self.result
        if result is not None and result.saved is not None and result.is_from_list:
            result.is_from_list = False
            self.change_saved(result.saved)
        elif self.values_page is not None:
            self.show_page(self.values_page)
        if key and self.page is self.values_page and self.values_page is not None:
            self.values_page.go_to(key)

    def go_to_step(self, step: int) -> None:
        """Go to a step that was passed before."""
        if step == CHOOSE:
            self.show_page(self.choose_page)
        elif step == VALUES:
            self.change_value()
        elif step == SEARCHING:
            self.show_running()
        elif step == COMPARE and self.search is not None:
            if self._has_ended(self.search):
                self._take_ended()
            if self.report is not None:
                self._show_report(self.report)

    def go_back(self) -> None:
        """What the button at the left does: a step back, or cancel the search."""
        if self.page is self.running_page:
            self.cancel()
        elif self.page is self.close_page:
            self.show_page(self.compare_page)
        elif self.page is self.values_page or self.page is self.past_page:
            self.show_page(self.choose_page)
        else:
            self.change_value()

    def _main_button(self) -> None:
        if self.page is self.values_page and self.matched is not None:
            assert self.values_page is not None
            self.values_page.look_again()  # an agent may have changed the bench meanwhile
            if self.matched is not None:
                self.show_saved(self.matched, is_from_list=False)
        elif self.page is self.values_page:
            self.start()
        elif self.page is self.running_page:
            self.finish_now()
        elif self.page is self.close_page:
            self.open_design()

    def _ready_changed(self, is_ready: bool) -> None:
        if self.page is self.values_page:
            self.main_button.setEnabled(self._can_search(is_ready))
            self._look_for_saved()

    def _can_search(self, is_ready: bool) -> bool:
        """One search at a time: with another under way, its bar says so."""
        return is_ready and self.running is None

    def show_running(self) -> None:
        """Go to the search under way, or to what the one that ended has found."""
        if self.running is not None:
            self.search = self.running_search
            self.show_page(self.running_page)
            self.message.setText(FINISHING if self.is_finishing else "")
            self.poll()
        elif self.ended_unseen:
            self.search, failure = self.searches[self.ended_unseen], self.failure
            self._take_ended()
            if self.report is not None and not failure:
                self._show_report(self.report)
            elif self.values_page is not None:
                self.show_page(self.values_page)
                self.message.setText(failure)

    @property
    def seen_result(self) -> ShownResult | None:
        """The result that the user is looking at, if it is one."""
        is_seen = self.isVisible() and not self.isMinimized()
        on_page = self.page in (self.compare_page, self.close_page, self.nothing_page)
        return self.result if is_seen and on_page else None

    def _show_running_bar(self) -> None:
        """Say on every other page how far the search is, or that it has ended."""
        away = self.running is not None and self.page is not self.running_page
        self.running_bar.setVisible(away or bool(self.ended_unseen))
        if away and self.running is not None and self.running_search is not None:
            left = time_left_text(self.running.progress())
            words = f"searching. {left}."
            if self.page is self.values_page:
                words += " The next search can start when it has ended."
            self.running_bar.say(self.running_search.form.name, words, "Show the search")
        elif self.ended_unseen:
            name = self.searches[self.ended_unseen].form.name
            if self.failure:
                self.running_bar.say(name, self.failure, "Show the values")
            else:
                self.running_bar.say(name, "the search has ended.", "Show the result")

    def _has_ended(self, search: Search | None) -> bool:
        """True if this search has a new result that was not looked at yet."""
        return (
            search is not None and self.ended is not None and self.ended_unseen == search.form.key
        )

    def _take_ended(self) -> None:
        """Put the result of the search that ended in the place of its last one."""
        if self.ended is not None:
            self.results[self.ended_unseen] = self.ended
        self.ended, self.ended_unseen = None, ""

    # ------------------------------------------------------------------ past searches

    def _look_for_saved(self) -> None:
        """On the form: offer the saved search that was asked the same, or say what is wrong. Both
        stand beside the buttons, which keep their places."""
        page = self.values_page
        if page is not self.page:
            page = None
        self.matched = None
        if page is not None and self.past and self.search is not None and page.is_ready:
            self.matched = self.past.match(self.search, page.values())
        self.again_button.setVisible(self.matched is not None)
        self.again_button.setEnabled(self.running is None)
        if page is None:
            return
        self.main_button.setText(SEARCH if self.matched is None else SHOW_RESULTS)
        if self.matched is None:
            self.message.setText(page.problem_words)
            return
        self.main_button.setEnabled(True)  # also while another search goes on
        when = when_in_sentence(self.matched.saved_at)
        self.message.setText(f"You ran this on {when}. {found_words(self.matched)}")

    def _keep_room_for_buttons(self, on_values: bool) -> None:
        """On the form, give the main button and "Search again" the room of what they may say."""
        keeps = self.again_button.sizePolicy()
        keeps.setRetainSizeWhenHidden(on_values)
        self.again_button.setSizePolicy(keeps)
        self.main_button.setMinimumWidth(0)
        if on_values:
            widths = []
            for words in (SHOW_RESULTS, SEARCH):
                self.main_button.setText(words)
                widths.append(self.main_button.sizeHint().width())
            self.main_button.setMinimumWidth(max(widths))

    def _show_past_button(self) -> None:
        has_some = self.past is not None and bool(self.past.listed)
        self.past_button.setToolTip("" if has_some else NONE_SAVED)

    def _saved_words(self) -> str:
        """That the result shown is an earlier one, and what to know of it; empty for a new one."""
        result = self.result
        if self.past is None or result is None or result.saved is None:
            return ""
        words = [f"Saved result from {when_in_sentence(result.saved.saved_at)}"]
        words += self.past.marks(result.saved)
        words += [BENCH_CHANGED] if self.past.is_bench_changed(result.search) else []
        return " \u00b7 ".join(words)

    def _can_go_to_values(self) -> bool:
        """True if there is a form to go back to, or one can be filled in."""
        result = self.result
        if result is not None and result.saved is not None and result.is_from_list:
            return not self._why_no_values()
        return self.values_page is not None

    def _why_no_values(self) -> str:
        saved = self.result.saved if self.result is not None else None
        return "" if self.past is None or saved is None else self.past.why_not_change(saved)

    def show_past(self) -> None:
        """Go to the list of past searches."""
        if self.past is not None:
            self.past.refresh()
            self._list_past()
            self.show_page(self.past_page)

    def _list_past(self) -> None:
        assert self.past is not None
        listed = self.past.listed
        self.past_page.show_searches(
            listed,
            [self.past.marks(saved) for saved in listed],
            [self.past.why_not_change(saved) for saved in listed],
        )

    def show_saved(self, saved: SavedSearch, is_from_list: bool = True) -> None:
        """Show what a past search found, as it was."""
        assert self.past is not None
        # A design may be on its way to this result: it goes to the one that is shown
        result = self.own.result_in(saved)
        if result is None:
            try:
                found = self.past.recall(saved)
            except ValueError as problem:
                self.past.refresh()
                self.message.setText(str(problem))
                return
            result = ShownResult(found.report, found.search, file=saved, asked=found.asked)
        result.saved, result.is_from_list = saved, is_from_list
        key = saved.search
        self.search = self.searches.get(key, result.search)
        self.results[key] = result
        self._show_report(result.report)

    def change_saved(self, saved: SavedSearch) -> None:
        """Go to the form of a past search, with its values filled in."""
        assert self.past is not None
        try:
            search, values = self.past.to_change(saved)
        except ValueError as problem:
            self.message.setText(f"{problem}.")
            return
        key = search.form.key
        if key in self.past.searches:
            self._choose_afresh(key)
        else:  # a better lens, for the bench as it is now
            result = self.results.get(key)
            self.offer(search)
            if self.search is not search:  # one is under way, which is shown instead
                return
            if result is not None and result.saved is saved:
                self.results[key] = result
        page = self.values_page
        assert page is not None
        is_whole = page.fill(values)
        self.show_page(page)
        page.go_to(page.form.rows[0].key)
        if not is_whole and self.matched is None and page.is_ready:
            self.message.setText(NOT_ALL_FILLED)

    def remove_saved(self, saved: SavedSearch) -> None:
        """Move one of the past searches to the Trash; where there is none, delete it after asking."""
        assert self.past is not None
        if not trash.THERE_IS_ONE:
            question = f"{REMOVE_QUESTION}\n\n{saved.name}: {saved.asked}"
            answer = QMessageBox.question(self, PAST_SEARCHES, question)
            if answer != QMessageBox.StandardButton.Yes:
                return
        past = self.past
        self._say_removed(past.remove(saved, self._discard), lambda: past.remove(saved))

    def clear_saved(self) -> None:
        """Remove them all in the same way, after asking."""
        assert self.past is not None
        question = CLEAR_TO_TRASH_QUESTION if trash.THERE_IS_ONE else CLEAR_QUESTION
        answer = QMessageBox.question(self, PAST_SEARCHES, question)
        if answer == QMessageBox.StandardButton.Yes:
            past = self.past
            self._say_removed(past.clear(self._discard), past.clear)

    @property
    def _discard(self) -> Callable[[Path], bool] | None:
        """How a saved search is taken away: None to delete it."""
        return trash.move_to_trash if trash.THERE_IS_ONE else None

    def _say_removed(self, removed: bool, delete: Callable[[], bool]) -> None:
        """Show the list without what was removed. ``delete`` is for what the Trash did not take, as that
        of a drive on the network may not: it is done if the user agrees."""
        words = IN_THE_TRASH if trash.THERE_IS_ONE else ""
        if not removed:
            words = NOT_REMOVED
            if trash.THERE_IS_ONE:
                answer = QMessageBox.question(self, PAST_SEARCHES, NO_TRASH_QUESTION)
                if answer != QMessageBox.StandardButton.Yes or delete():
                    words = ""
        self._list_past()
        self.message.setText(words)

    # ------------------------------------------------------------------ files of the user's

    def save_results(self) -> None:
        """Write the result that shows to a file that the user names."""
        result = self.result
        if self.past is None or result is None or result.asked is None:
            return
        when = result.ended_at if result.saved is None else result.saved.saved_at
        path = ask_where_to_save(self, result.search.form.name, when)
        if path is None:
            return
        try:
            self.past.export(result.file, result.asked, result.search, result.report, path)
        except (OSError, ValueError, TypeError) as problem:
            self.message.setText(f"The results were not saved: {problem}")
            return
        self.message.setText(f"Saved as {path.name}")

    def open_results(self) -> None:
        """Show the results in a file that the user chooses; they are then among the past searches."""
        path = None if self.past is None else ask_what_to_open(self)
        if self.past is None or path is None:
            return
        try:
            saved = self.past.bring_in(path)
        except ValueError as problem:
            self.message.setText(str(problem))
            return
        self._list_past()
        self.show_saved(saved)

    def export_benches(self, only_ticked: bool) -> None:
        """Write the benches of the designs, or of those ticked, to a new folder."""
        result = self.result
        if result is None:
            return
        listed = [design.key for design in result.report.everything]
        ticked = self.compare_page.designs.ticked_keys
        keys = [key for key in listed if key in ticked] if only_ticked else listed
        folder = ask_for_folder(self) if keys else None
        if folder is None:
            return
        name = f"{result.search.form.name} {day(result.ended_at if result.saved is None else result.saved.saved_at)}"
        try:
            place = export_benches(result.search, result.report, keys, folder, name)
        except (OSError, ValueError) as problem:
            self.message.setText(f"The benches were not all saved: {problem}")
            return
        count = f"{len(keys)} bench{'' if len(keys) == 1 else 'es'}"
        self.message.setText(f"Saved {count} in the folder \u201c{place.name}\u201d")

    # ------------------------------------------------------------------ the search

    def start(self) -> None:
        """Start to search with the values as they are."""
        page = self.values_page
        if self.search is None or page is None or not page.is_ready or self.running is not None:
            return
        values: dict[str, Any] = page.values()
        asked = None if self.past is None else self.past.asked(self.search, values)
        try:
            self.running = self._started(values)
        except ValueError as problem:
            self.message.setText(f"The search cannot start: {problem}")
            return
        self.running_search, self.is_finishing = self.search, False
        self.running_asked, self.asked_search = self.search.form.asked(values), asked
        self._take_ended()
        self.failure, self.last_failure = "", None
        self.compare_page.designs.clear_ticks()
        self.show_page(self.running_page)
        self.poll()
        self.poll_timer.start()

    def _started(self, values: dict[str, Any]) -> RunningSearch:
        """Start the search; a design that is being judged gives way if too much runs already."""
        assert self.search is not None
        try:
            return self.search.start(values)
        except ValueError:
            if not self.own.give_way():
                raise
        return self.search.start(values)

    def poll(self) -> None:
        """Ask the search how far it is; show its report once it has one."""
        if self.running is None:
            return
        try:
            report = self.running.report()
        except RuntimeError as problem:
            self._search_over(None, f"The search failed: {problem}")
            return
        if report is not None:
            self._search_over(report)
            return
        if self.page is not self.running_page:
            self._show_running_bar()
            return
        progress = self.running.progress()
        self.running_page.show_progress(progress)
        self.main_button.setEnabled(progress.can_finish and not self.is_finishing)

    def _search_over(self, report: SearchReport | None, failure: str = "") -> None:
        """The search under way has its report, or has failed. Show that, unless the user is
        looking at something else: the bar over the page then says so."""
        run, search, was_watched = self.running, self.running_search, self.page is self.running_page
        assert run is not None and search is not None
        self._end_search()
        asked = self.asked_search
        self.ended = None if report is None else ShownResult(report, run.search, asked=asked)
        self.ended_unseen, self.failure = search.form.key, failure
        self.last_failure = Failure(search, asked, failure) if failure else None
        if report is not None and self.past is not None and asked is not None:
            assert self.ended is not None
            self.ended.file = self.past.keep(asked, run, report)
        self.own.search_over(self.ended)
        if was_watched:
            self.show_running()
        else:
            self.show_page(self.page)
        self.search_ended.emit()

    def finish_now(self) -> None:
        """End the search soon, with the best designs so far."""
        if self.running is not None:
            self.running.finish_now()
            self.is_finishing = True
            self.message.setText(FINISHING)
            self.poll()

    def cancel(self) -> None:
        """End the search with nothing, and go back to the values."""
        if self.running is not None:
            self.running.cancel()
            self.own.search_over(None)
            self.search = self.running_search
            self._end_search()
        if self.values_page is not None:
            self.show_page(self.values_page)

    def _end_search(self) -> None:
        self.running = self.running_search = None
        self.poll_timer.stop()

    # ------------------------------------------------------------------ the designs

    def _show_report(self, report: SearchReport) -> None:
        self.searched_panel.show_report(report)
        self.say_own()
        if report.everything:
            self.compare_page.show_report(report)
        if report.designs:
            self.show_page(self.compare_page)
            return
        form = self.search.form if self.search is not None else None
        names = {row.key: row.name for row in form.every_row} if form is not None else {}
        self.nothing_page.show_report(report, names)
        self.show_page(self.nothing_page)

    def look_closer(self) -> None:
        """Show the chosen design on a page of its own."""
        key = self.compare_page.designs.chosen_key
        design = self.report.find(key) if self.report is not None else None
        if self.report is not None and design is not None:
            self.close_page.show_design(self.report, design)
            self.close_page.uses.show_design(design, self.compare_page.uses.use)
            self._show_curve()
            self.show_page(self.close_page)

    def _design_chosen(self) -> None:
        if not self.comparison.running:
            self.message.setText("")  # it was about the design before
        self._show_curve()

    def _show_curve(self) -> None:
        """Show the curve of the chosen design as well as it is known, and have the rest of it
        worked out."""
        key = self.compare_page.designs.chosen_key
        design = self.report.find(key) if self.report is not None else None
        if self.result is None or design is None:
            return
        curve, failed = self.curves.curve_of(design), self.curves.has_failed(design)
        for view in (self.compare_page.pane.curve, self.close_page.curve):
            view.show_curve(curve, failed)
        self.curves.want(design, self.result.search.curve)

    def _step_design(self, way: int) -> None:
        """The design before or behind the one that is looked at."""
        if self.report is None:
            return
        keys = [design.key for design in self.report.everything]
        place = keys.index(self.compare_page.designs.chosen_key) + way
        if 0 <= place < len(keys):
            self.compare_page.designs.choose(keys[place])
            self.look_closer()

    def open_design(self) -> None:
        """Hand the chosen design to the main window."""
        key = self.compare_page.designs.chosen_key
        if self.result is not None and key:
            search = self.result.search
            try:
                design, versions = search.design(key), search.versions(key)
            except ValueError as problem:  # it was made for a bench that is no longer there
                self.message.setText(str(problem))
                return
            note = versions[0].note if versions else ""
            # Before it is handed over: that may be refused
            self.message.setText(f"{OPENED} {note}".strip())
            self.design_opened.emit(design, versions)

    def compare_designs(self) -> None:
        """Show the ticked designs side by side on the comparison page, in the web browser. The
        bench is not touched: each design is made as "Open on the bench" would make it."""
        keys = self.compare_page.designs.ticked_keys
        report = self.report
        if self.search is None or self.result is None or report is None or len(keys) < 2:
            return
        search = self.result.search
        try:
            states = [search.design(key) for key in keys]
            versions = [search.versions(key) for key in keys]
        except ValueError as problem:  # it was made for a bench that is no longer there
            self.message.setText(str(problem))
            return
        names = compared_names(report, keys)
        compared = []
        for key, (name, note), state, others in zip(keys, names, states, versions):
            # The bench with a scan mirror has one colour; the version beside it has them all
            benches = [state, *(each.state for each in others)]
            colours = {light.wavelength_nm for each in benches for light in each.fields}
            listed = report.find(key)
            alone = [each.wavelengths_nm for each in listed.uses] if listed is not None else []
            # The bench has one wavelength where they are used one at a time: all were judged
            colours |= {use[0] for use in alone if len(use) == 1}
            figures = compared_figures(report, key, sorted(colours))
            # Not the bench to open: a real objective behind a relay takes up its errors differently
            judged = search.judged(key)
            compared.append(ComparedDesign(name, note, state, figures, judged))
        asked = self.result.asked
        key = self.search.form.key
        scene: CollectionScene | ImageScene | None = None
        if asked is not None:
            scene = asked_scene(key, asked.values, asked.bench) or asked_image_scene(
                key, asked.values, report.asked, asked.bench
            )
        self.comparison.open(compared, self.search.form.name, scene)

    def _comparison_stage(self, message: str, button_text: str | None) -> None:
        self.compare_page.set_comparing(button_text)
        self.message.setText(message)

    def _show_searched(self, is_open: bool) -> None:
        self.searched_button.setIcon(fold_icon(is_open))
        self.searched_panel.setVisible(is_open)
        if is_open:
            self._place_searched()
            self.searched_panel.raise_()

    def _place_searched(self) -> None:
        """Put the panel over the foot of the list, above its button."""
        width = min(620, self.width() - 40)
        height = min(self.searched_panel.height_for(width), self.height() - 200)
        foot = self.mapFromGlobal(self.searched_button.mapToGlobal(QPoint(0, 0))).y() - 8
        self.searched_panel.setGeometry(20, foot - height, width, height)

    # ------------------------------------------------------------------ Qt

    def changeEvent(self, event: QEvent | None) -> None:
        """The user comes back to the window, maybe from the bench: a card or a form may ask for what is
        there."""
        super().changeEvent(event)
        if (
            event is not None
            and event.type() == QEvent.Type.ActivationChange
            and self.isActiveWindow()
        ):
            if self.past is not None:
                self.past.refresh()  # another window may have saved one
                self._show_past_button()
            self.choose_page.look_again()
            if self.values_page is not None:
                self.values_page.look_again()

    def resizeEvent(self, event: QResizeEvent | None) -> None:
        """Keep the panel above its button."""
        super().resizeEvent(event)
        if self.searched_button.isChecked():
            self._place_searched()

    def keyPressEvent(self, event: QKeyEvent | None) -> None:
        """Escape closes what lies over the page, then goes a page back; it never closes the
        window or cancels a search."""
        if event is None or event.key() != Qt.Key.Key_Escape:
            super().keyPressEvent(event)
        elif self.searched_button.isChecked():
            self.searched_button.setChecked(False)
        elif self.page is self.close_page:
            self.show_page(self.compare_page)
        elif self.page is self.past_page:
            self.show_page(self.choose_page)

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Only hide: a search under way goes on, and is there when the window is shown again. The
        main window calls ``cancel`` when the program ends."""
        self.searched_button.setChecked(False)
        super().closeEvent(event)
        self.closed.emit()
