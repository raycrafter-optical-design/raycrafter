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

from collections.abc import Mapping, Sequence
from typing import Any

from PyQt6.QtCore import QEvent, QPoint, QPointF, QSize, Qt, QTimer, pyqtSignal
from PyQt6.QtGui import QCloseEvent, QColor, QKeyEvent, QPainter, QPaintEvent, QPen, QResizeEvent
from PyQt6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.core.folded_drawing import FoldedDrawing
from raycrafter.core.search_report import RunningSearch, Search, SearchReport
from raycrafter.gui.comparison_opener import ComparisonOpener
from raycrafter.gui.elided_label import ElidedLabel
from raycrafter.gui.scrolling_dialog import ContentScroller
from raycrafter.gui.search_curve import CurveAsker
from raycrafter.gui.search_detail import CloseLook, DesignPane, words_label
from raycrafter.gui.search_list import (
    CountStrip,
    DesignList,
    ScaleHeading,
    compared_figures,
    compared_names,
)
from raycrafter.gui.search_pages import ChoosePage, NothingPage, RunningPage, time_left_text
from raycrafter.gui.search_values import FOLD_ICON_PX, ValuesPage, fold_icon
from raycrafter.gui.style import section_label
from raycrafter.report.comparison import ComparedDesign

STEPS = ("What to build", "Values", "Search", "Compare")
CHOOSE, VALUES, SEARCH, COMPARE = range(4)
USUAL_SIZE = QSize(1180, 720)
SMALLEST_SIZE = QSize(720, 400)
UNSCROLLED_SIZE = QSize(1040, 640)  # below it the pages scroll, never the buttons
LEAST_PAGES_SIZE = QSize(1000, 470)
ENDED_EARLY = "You ended the search early: there may be better designs."
TITLE_BAR_PX = 32  # room for it, where the system draws one
POLL_MS = 200
COMPARE_BUTTON_PX = 120  # wide enough for what it says meanwhile, so that nothing moves
COMPARE_TIP = "Show the ticked designs side by side in the web browser"
TOO_FEW_TIP = "Tick two designs or more to compare them"
CHOOSE_TITLE = "What would you like to build?"
OPENED = "Opened on the bench. Undo there takes it back."
ALL_SEARCHES = "All searches"
ONE_AT_A_TIME = "This search is still going on: cancel it to look for another lens."
FINISHING = "Finishing with the best designs so far"


class StepTrail(QWidget):
    """The four steps, the one in hand in ink; one that was passed can be clicked to go back.

    Signals
    -------
    step_wanted(int)
    """

    step_wanted = pyqtSignal(int)
    DOT_PX = 20

    def __init__(self) -> None:
        super().__init__()
        self.step = CHOOSE
        self.buttons: list[QPushButton] = []
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.setSpacing(4)
        for number, name in enumerate(STEPS):
            if number:
                row.addWidget(_Dash())
            button = QPushButton(f"{number + 1}  {name}")
            button.setObjectName("stepButton")
            button.setAutoDefault(False)
            button.clicked.connect(lambda _checked, step=number: self.step_wanted.emit(step))
            row.addWidget(button)
            self.buttons.append(button)

    def show_step(self, step: int, open_steps: set[int]) -> None:
        """Mark the step in hand; those in ``open_steps`` can be gone to."""
        self.step = step
        for number, button in enumerate(self.buttons):
            button.setProperty("now", number == step)
            button.setEnabled(number in open_steps and number != step)
            style = button.style()
            assert style is not None
            style.unpolish(button)
            style.polish(button)


class _Dash(QWidget):
    """The short line from one step to the next."""

    def __init__(self) -> None:
        super().__init__()
        self.setFixedSize(16, 20)

    def paintEvent(self, event: QPaintEvent | None) -> None:
        """A fine line."""
        painter = QPainter(self)
        painter.setPen(QPen(QColor(palette.BORDER), 1.0))
        painter.drawLine(QPointF(1, 10), QPointF(15, 10))
        painter.end()


class RunningBar(QFrame):
    """A line that stands over every other page while a search goes on, and once it has ended, so
    that nobody loses it.

    Signals
    -------
    wanted()
        Its button was pressed: go to that search.
    """

    wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.setObjectName("searchPaper")
        self.words = QLabel()
        self.button = QPushButton("Show")
        self.button.setObjectName("slimButton")
        self.button.setAutoDefault(False)
        self.button.clicked.connect(self.wanted)
        row = QHBoxLayout(self)
        row.setContentsMargins(14, 5, 6, 5)
        row.addWidget(self.words, 1)
        row.addWidget(self.button)
        self.hide()

    def say(self, name: str, words: str, button: str) -> None:
        """What the search of that name does, and what the button is called."""
        self.words.setText(f"{name}: {words}")
        self.button.setText(button)


class SearchedPanel(QFrame):
    """What was searched and what was left out: folded away, it opens over the list's foot."""

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setObjectName("searchedPanel")
        self.words = words_label()
        self.words.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Preferred)
        scroller = QScrollArea()
        scroller.setObjectName("searchScroller")
        scroller.setWidgetResizable(True)
        scroller.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroller.setWidget(self.words)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(16, 12, 8, 12)
        layout.addWidget(scroller)
        self.hide()

    def height_for(self, width: int) -> int:
        """As high as its sentences need at this width."""
        return self.words.heightForWidth(width - 44) + 34

    def show_report(self, report: SearchReport) -> None:
        """Take the sentences of this report."""
        parts = []
        if report.stopped:
            parts.append(f"<p><b>{ENDED_EARLY}</b></p>")
        for heading, lines in (("Searched", report.searched), ("Left out", report.left_out)):
            if lines:
                items = "".join(f'<p style="margin: 3px 0px 0px 0px;">{line}</p>' for line in lines)
                parts.append(f'<p style="margin: 6px 0px 0px 0px;"><b>{heading}</b></p>{items}')
        self.words.setText("".join(parts))


class ComparePage(QWidget):
    """The designs side by side: the strip, the list, and the one chosen."""

    look_closer = pyqtSignal()
    open_wanted = pyqtSignal()
    compare_wanted = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.report: SearchReport | None = None
        self.summary = words_label()
        self.strip = CountStrip()
        self.designs = DesignList()
        self.heading = ScaleHeading(self.designs)
        self.order_words = words_label("hintLabel")
        self.pane = DesignPane()
        self.compare_button = QPushButton("Compare")
        self.compare_button.setAutoDefault(False)
        self.compare_button.setFixedWidth(COMPARE_BUTTON_PX)
        self.comparing = ""  # what the button says while a comparison is on its way

        under = QHBoxLayout()
        under.setSpacing(10)
        under.addWidget(self.order_words, 1)
        under.addWidget(self.compare_button, 0, Qt.AlignmentFlag.AlignTop)

        left = QVBoxLayout()
        left.setSpacing(3)
        left.addWidget(self.heading)
        left.addWidget(self.designs, 1)
        left.addLayout(under)
        body = QHBoxLayout()
        body.setSpacing(16)
        body.addLayout(left, 12)
        body.addWidget(self.pane, 9)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(10)
        layout.addWidget(self.summary)
        layout.addWidget(self.strip)
        layout.addLayout(body, 1)

        self.strip.design_chosen.connect(self.designs.choose)
        self.designs.design_chosen.connect(self._show_design)
        self.designs.design_opened.connect(lambda _key: self.look_closer.emit())
        self.pane.look_closer.connect(self.look_closer)
        self.pane.open_wanted.connect(self.open_wanted)
        self.compare_button.clicked.connect(self.compare_wanted)
        self.designs.ticks_changed.connect(self._show_compare_button)
        self._show_compare_button()

    def set_comparing(self, button_text: str | None) -> None:
        """Say on the button how far the comparison is; None once it is over."""
        self.comparing = button_text or ""
        self._show_compare_button()

    def _show_compare_button(self) -> None:
        enough = len(self.designs.ticked_keys) >= 2
        self.compare_button.setText(self.comparing or "Compare")
        self.compare_button.setEnabled(enough and not self.comparing)
        self.compare_button.setToolTip(COMPARE_TIP if enough else TOO_FEW_TIP)

    def show_report(self, report: SearchReport) -> None:
        """Compare the designs of this report."""
        self.report = report
        self.heading.show_measure(report.measure)
        self.summary.setText(report.summary)
        self.summary.setVisible(bool(report.summary))
        self.strip.show_report(report)
        measure = report.measure
        mark = (
            ""
            if measure.mark is None
            else f"The dotted line is {measure.mark_name}: {measure.text(measure.mark)}."
        )
        early = ENDED_EARLY if report.stopped else ""
        self.order_words.setText(
            " ".join(words for words in (early, mark, report.order_words) if words)
        )
        self.designs.show_report(report)
        self._show_compare_button()

    def _show_design(self, key: str) -> None:
        design = self.report.find(key) if self.report is not None else None
        if self.report is not None and design is not None:
            self.pane.show_design(self.report, design)
            self.strip.mark(key)


class Pages(QStackedWidget):
    """The pages of the window. They fit in ``LEAST_PAGES_SIZE``: the lists and texts that may need
    more scroll within a page, so none asks for the height of its text at its full length."""

    def minimumSizeHint(self) -> QSize:  # noqa: N802  (Qt's name)
        return LEAST_PAGES_SIZE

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
    ) -> None:
        super().__init__(parent)
        self.setWindowTitle("Lens optimiser")
        self.searches = {search.form.key: search for search in searches}
        self.search: Search | None = None
        self.running: RunningSearch | None = None
        self.running_search: Search | None = None  # whose it is; the user may look at another
        self.running_asked = ""  # what it was asked for: the form may have been changed since
        self.is_finishing = False  # it was told to end with the best so far
        self.reports: dict[str, SearchReport] = {}  # the last of each search, by its form's key
        self.ended_unseen = ""  # the form's key of a search that ended while another page showed
        self.failure = ""  # why it failed, if it did
        self.values_pages: dict[str, ValuesPage] = {}
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(POLL_MS)
        self.poll_timer.timeout.connect(self.poll)
        self.curves = CurveAsker(self)
        self.comparison = ComparisonOpener(self)
        self._build_widgets(drawings)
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
        self.pages = Pages()
        for page in (
            self.choose_page,
            self.running_page,
            self.compare_page,
            self.close_page,
            self.nothing_page,
        ):
            self.pages.addWidget(page)

        self.back_button = QPushButton("Back")
        self.searched_button = QPushButton("What was searched")
        self.searched_button.setObjectName("foldButton")
        self.searched_button.setCheckable(True)
        self.searched_button.setIconSize(QSize(FOLD_ICON_PX, FOLD_ICON_PX))
        self.searched_button.setIcon(fold_icon(False))
        self.message = QLabel()
        self.message.setObjectName("sliderLabel")
        self.message.setWordWrap(True)  # why a search failed may be a long sentence
        self.main_button = QPushButton("Search")
        self.main_button.setObjectName("mainButton")
        self.close_button = QPushButton("Close")
        buttons = QHBoxLayout()
        buttons.setSpacing(10)
        buttons.addWidget(self.back_button)
        buttons.addWidget(self.searched_button)
        buttons.addWidget(self.message, 1)
        buttons.addWidget(self.main_button)
        buttons.addWidget(self.close_button)
        for button in (
            self.all_button,
            self.back_button,
            self.searched_button,
            self.main_button,
            self.close_button,
        ):
            button.setAutoDefault(False)  # Enter ends the typing of a number, and no more

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 14, 20, 14)
        layout.setSpacing(12)
        layout.addLayout(head)
        layout.addWidget(self.running_bar)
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
        self.choose_page.chosen.connect(self.choose)
        self.nothing_page.change_wanted.connect(self.change_value)
        self.compare_page.look_closer.connect(self.look_closer)
        self.compare_page.open_wanted.connect(self.open_design)
        self.compare_page.compare_wanted.connect(self.compare_designs)
        self.compare_page.designs.tick_refused.connect(self.message.setText)
        self.close_page.step.connect(self._step_design)
        self.back_button.clicked.connect(self.go_back)
        self.main_button.clicked.connect(self._main_button)
        self.close_button.clicked.connect(self.close)
        self.searched_button.toggled.connect(self._show_searched)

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
    def report(self) -> SearchReport | None:
        """The last result of the search chosen."""
        return self.reports.get(self.search.form.key) if self.search is not None else None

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
        step = (
            CHOOSE
            if page is self.choose_page
            else VALUES
            if values
            else SEARCH
            if running
            else COMPARE
        )
        self.title.setText(
            CHOOSE_TITLE if self.search is None or step == CHOOSE else self.search.form.name
        )
        asked = ""
        if self.search is not None and step == VALUES:
            asked = self.search.form.sentence
        elif step == COMPARE and self.report is not None:
            asked = self.report.asked  # the values may have been changed since
        elif step == SEARCH:
            asked = self.running_asked
        self.asked.set_full_text(asked)
        self.asked.setToolTip(asked)
        self.all_button.setVisible(step != CHOOSE)
        self.back_button.setVisible(step != CHOOSE)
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
            "Finish now" if running else "Open on the bench" if close_look else "Search"
        )
        self.main_button.setEnabled(
            self._can_search(self.values_page.is_ready)
            if values and self.values_page is not None
            else True
        )
        if values:
            self._say_what_is_wrong()
        open_steps = {CHOOSE}
        if self.search is not None:
            open_steps.add(VALUES)
        if self.running is not None:
            open_steps.add(SEARCH)
        if self.report is not None:
            open_steps.add(COMPARE)
        if comparing and self.search is not None and self.search.form.key == self.ended_unseen:
            self.ended_unseen = ""
        self._show_running_bar()
        self.trail.show_step(step, open_steps)
        if page is self.choose_page:
            self.choose_page.cards[0].setFocus()
        elif page is self.compare_page:
            self.compare_page.designs.setFocus()

    def choose(self, key: str) -> None:
        """Start on the search of that key: show its form, as it was left."""
        self.search = self.searches[key]
        if key not in self.values_pages:
            page = ValuesPage(self.search.form)
            page.ready_changed.connect(self._ready_changed)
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
        self.reports.pop(key, None)  # what was found for the bench as it was then
        if self.ended_unseen == key:
            self.ended_unseen = self.failure = ""
        page = self.values_pages.pop(key, None)
        self.choose(key)
        if page is not None:
            self.pages.removeWidget(page)
            page.deleteLater()

    def change_value(self, key: str) -> None:
        """Go back to the form, to one of its rows."""
        page = self.values_page
        if page is not None:
            self.show_page(page)
            page.go_to(key)

    def go_to_step(self, step: int) -> None:
        """Go to a step that was passed before."""
        if step == CHOOSE:
            self.show_page(self.choose_page)
        elif step == VALUES and self.values_page is not None:
            self.show_page(self.values_page)
        elif step == SEARCH:
            self.show_running()
        elif step == COMPARE and self.report is not None:
            self._show_report(self.report)

    def go_back(self) -> None:
        """What the button at the left does: a step back, or cancel the search."""
        if self.page is self.running_page:
            self.cancel()
        elif self.page is self.close_page:
            self.show_page(self.compare_page)
        elif self.page is self.values_page:
            self.show_page(self.choose_page)
        elif self.values_page is not None:
            self.show_page(self.values_page)

    def _main_button(self) -> None:
        if self.page is self.values_page:
            self.start()
        elif self.page is self.running_page:
            self.finish_now()
        elif self.page is self.close_page:
            self.open_design()

    def _ready_changed(self, is_ready: bool) -> None:
        if self.page is self.values_page:
            self.main_button.setEnabled(self._can_search(is_ready))
            self._say_what_is_wrong()

    def _say_what_is_wrong(self) -> None:
        """Beside the button that then does nothing."""
        page = self.values_page
        self.message.setText(page.problem_words if page is not None else "")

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
            self.search = self.searches[self.ended_unseen]
            self.ended_unseen, failure = "", self.failure
            if self.report is not None and not failure:
                self._show_report(self.report)
            elif self.values_page is not None:
                self.show_page(self.values_page)
                self.message.setText(failure)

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

    # ------------------------------------------------------------------ the search

    def start(self) -> None:
        """Start to search with the values as they are."""
        page = self.values_page
        if self.search is None or page is None or not page.is_ready or self.running is not None:
            return
        values: dict[str, Any] = page.values()
        try:
            self.running = self.search.start(values)
        except ValueError as problem:
            self.message.setText(f"The search cannot start: {problem}")
            return
        self.running_search, self.is_finishing = self.search, False
        self.running_asked = self.search.form.asked(values)
        self.ended_unseen = self.failure = ""
        self.compare_page.designs.clear_ticks()
        self.show_page(self.running_page)
        self.poll()
        self.poll_timer.start()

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
        search, was_watched = self.running_search, self.page is self.running_page
        assert search is not None
        self._end_search()
        if report is not None:
            self.reports[search.form.key] = report
        self.ended_unseen, self.failure = search.form.key, failure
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
        if report.designs:
            self.compare_page.show_report(report)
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
        if self.search is None or design is None:
            return
        curve, failed = self.curves.curve_of(design), self.curves.has_failed(design)
        for view in (self.compare_page.pane.curve, self.close_page.curve):
            view.show_curve(curve, failed)
        self.curves.want(design, self.search.curve)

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
        if self.search is not None and key:
            try:
                design, versions = self.search.design(key), self.search.versions(key)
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
        if self.search is None or self.report is None or len(keys) < 2:
            return
        try:
            states = [self.search.design(key) for key in keys]
            versions = [self.search.versions(key) for key in keys]
        except ValueError as problem:  # it was made for a bench that is no longer there
            self.message.setText(str(problem))
            return
        names = compared_names(self.report, keys)
        compared = []
        for key, (name, note), state, others in zip(keys, names, states, versions):
            # The bench with a scan mirror has one colour; the version beside it has them all
            benches = [state, *(each.state for each in others)]
            colours = len({light.wavelength_nm for each in benches for light in each.fields})
            figures = compared_figures(self.report, key, colours)
            compared.append(ComparedDesign(name, note, state, figures))
        self.comparison.open(compared, self.search.form.name)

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
        """The user comes back to the window, maybe from the bench: a form may ask for what is there."""
        super().changeEvent(event)
        if (
            event is not None
            and event.type() == QEvent.Type.ActivationChange
            and self.isActiveWindow()
            and self.values_page is not None
        ):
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

    def closeEvent(self, event: QCloseEvent | None) -> None:
        """Only hide: a search under way goes on, and is there when the window is shown again. The
        main window calls ``cancel`` when the program ends."""
        self.searched_button.setChecked(False)
        super().closeEvent(event)
        self.closed.emit()
