"""Designs of the user's own in the search window (#609): "Add your own design…", and having them judged.

``OwnDesignButton`` offers the design on the bench, each named design and a project file. On the page
that shows while a search runs it stands in an ``OwnDesignPanel``, which lists what was added.
``OwnDesigns`` has them judged one after the other, once the search has ended, each by a job of its
own (``Search.judge``), and puts them at the end of the report: the designs found, and what is said of
them, stay as they are. A design added to a result goes the same way. A bench is copied when it is
added, so later changes to it do not count.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PyQt6.QtCore import QObject, Qt, QTimer, pyqtSignal
from PyQt6.QtWidgets import (
    QFileDialog,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.project_file import ProjectFileError, read_project
from raycrafter.core.search_report import RunningJudge, SearchReport
from raycrafter.core.state import OpticalState
from raycrafter.gui.elided_label import ElidedLabel
from raycrafter.gui.tool_icons import delete_icon

if TYPE_CHECKING:
    from raycrafter.core.saved_searches import SavedSearch
    from raycrafter.gui.search_window import SearchWindow, ShownResult

ADD_WORDS = "Add your own design\u2026"
ADD_TIP = "Compare a design of yours with those found"
ON_THE_BENCH, FROM_A_FILE = "The design on your bench", "From a file\u2026"
EMPTY_BENCH = "There is nothing on the bench in this file."
UNNAMED = "Your design"
PROJECT_FILES = "RayCrafter projects (*.raycrafter)"
OTHER_VERSION_STARTS = "Judged by this version of RayCrafter"
OTHER_VERSION = (
    OTHER_VERSION_STARTS + ". The search was run with {} one, so its designs' figures "
    "are not quite comparable with these."
)
CROSS_PX = 12
LINE_PX = 22  # the height of a line with a cross
JUDGE_POLL_MS = 300

# The design on the bench, and the named ones kept with it
BenchSource = Callable[[], tuple[OpticalState, Sequence[NamedDesign]]]


@dataclass(frozen=True)
class AddedDesign:
    """A design that the user added.

    Attributes
    ----------
    title : str
        That of the named design or the file; empty for the design on the bench.
    bench : OpticalState
        A copy of it.
    """

    title: str
    bench: OpticalState


def with_title(added: AddedDesign, taken: Iterable[str]) -> AddedDesign:
    """The design with a title that none of the others has: "Your design 1", or "Achromats (2)"."""
    others = set(taken)
    number = 1
    if not added.title:
        while f"{UNNAMED} {number}" in others:
            number += 1
        return replace(added, title=f"{UNNAMED} {number}")
    title = added.title
    while title in others:
        number += 1
        title = f"{added.title} ({number})"
    return replace(added, title=title)


def cross_button(tip: str) -> QToolButton:
    """A small cross, to take something out again."""
    cross = QToolButton()
    cross.setIcon(delete_icon(CROSS_PX))
    cross.setAutoRaise(True)
    cross.setFixedSize(LINE_PX, LINE_PX)
    cross.setToolTip(tip)
    cross.setAccessibleName(tip)
    return cross


class OwnDesignButton(QPushButton):
    """Opens a menu of the designs that can be added.

    Signals
    -------
    added(object)
        The ``AddedDesign``.
    refused(str)
        A file could not be read; the reason.
    """

    added = pyqtSignal(object)
    refused = pyqtSignal(str)

    def __init__(self) -> None:
        super().__init__(ADD_WORDS)
        self.source: BenchSource | None = None  # the button does not show without one
        self.setAutoDefault(False)
        self.setToolTip(ADD_TIP)
        self.choices = QMenu(self)
        self.choices.aboutToShow.connect(self.fill_menu)
        self.setMenu(self.choices)
        self.hide()

    def set_source(self, source: BenchSource) -> None:
        """Where the designs come from."""
        self.source = source
        self.show()

    def fill_menu(self) -> None:
        """List the designs that there are now."""
        self.choices.clear()
        if self.source is None:
            return
        bench, named = self.source()
        on_bench = self.choices.addAction(ON_THE_BENCH)
        assert on_bench is not None
        on_bench.setEnabled(bool(bench.elements))
        on_bench.triggered.connect(lambda: self._add("", bench))
        for design in named:
            action = self.choices.addAction(design.name.replace("&", "&&"))
            assert action is not None
            action.setEnabled(bool(design.state.elements))
            action.triggered.connect(lambda _checked, each=design: self._add(each.name, each.state))
        self.choices.addSeparator()
        from_file = self.choices.addAction(FROM_A_FILE)
        assert from_file is not None
        from_file.triggered.connect(self._choose_file)

    def _add(self, title: str, bench: OpticalState) -> None:
        self.added.emit(AddedDesign(title, copy.deepcopy(bench)))

    def _choose_file(self) -> None:
        path, _filter = QFileDialog.getOpenFileName(self, ADD_WORDS, "", PROJECT_FILES)
        if path:
            self.add_file(path)

    def add_file(self, path: str) -> None:
        """Add the bench of a project file."""
        try:
            bench = read_project(path).state
        except ProjectFileError as problem:
            self.refused.emit(str(problem))
            return
        if not bench.elements:
            self.refused.emit(EMPTY_BENCH)
            return
        self._add(Path(path).stem, bench)


class OwnDesignPanel(QWidget):
    """The button, and over it the designs that were added while the search runs.

    Signals
    -------
    removed(int)
        The cross of the design at that place in the list was clicked.
    """

    removed = pyqtSignal(int)

    def __init__(self) -> None:
        super().__init__()
        self.button = OwnDesignButton()
        self.rows = QVBoxLayout()
        self.rows.setSpacing(0)
        self.crosses: list[QToolButton] = []
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)
        layout.addLayout(self.rows)
        layout.addWidget(self.button, 0, Qt.AlignmentFlag.AlignLeft)

    def show_designs(self, titles: Sequence[str]) -> None:
        """List these."""
        while (item := self.rows.takeAt(0)) is not None:
            widget = item.widget()
            if widget is not None:
                widget.deleteLater()
        self.crosses = []
        for place, title in enumerate(titles):
            line = QWidget()
            row = QHBoxLayout(line)
            row.setContentsMargins(0, 0, 0, 0)
            name = ElidedLabel()
            name.set_full_text(title)
            cross = cross_button("Take it out again")
            cross.clicked.connect(lambda _checked, place=place: self.removed.emit(place))
            row.addWidget(name, 1)
            row.addWidget(cross)
            self.rows.addWidget(line)
            self.crosses.append(cross)


class JudgingLine(QWidget):
    """Which design is being judged, with a cross that ends it, or why one was not added. It keeps its
    room while it is empty.

    Signals
    -------
    cancelled()
        The cross was clicked.
    """

    cancelled = pyqtSignal()

    def __init__(self) -> None:
        super().__init__()
        self.words = ElidedLabel()
        self.words.setObjectName("sliderLabel")
        self.cross = cross_button("Do not add it")
        self.cross.clicked.connect(self.cancelled)
        self.setFixedHeight(LINE_PX)
        row = QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(self.words, 1)
        row.addWidget(self.cross)
        self.say("", False)

    def say(self, words: str, is_judging: bool) -> None:
        """Show these words, and the cross if a design is being judged."""
        self.words.set_full_text(words)
        self.words.setToolTip(words)
        self.cross.setVisible(is_judging)


class OwnDesigns(QObject):
    """Has the user's designs judged (see the module docstring).

    Signals
    -------
    waiting_changed()
        Another design waits for the search under way to end, or one less.
    said()
        ``words_of`` a result may have changed.
    judged(object)
        A design was added to the report of this ``ShownResult``.
    """

    waiting_changed = pyqtSignal()
    said = pyqtSignal()
    judged = pyqtSignal(object)

    def __init__(self, parent: QObject | None = None) -> None:
        super().__init__(parent)
        self.waiting: list[AddedDesign] = []  # for the search under way to end
        self.queue: list[tuple[ShownResult, AddedDesign]] = []  # the first is being judged
        self.running: RunningJudge | None = None
        # Says of a result what to know of a design judged now and listed with it, or ""
        self.note_for: Callable[[ShownResult], str] = lambda _result: ""
        # Why designs were not added, with the result they were to be added to
        self.refusals: list[tuple[ShownResult, str]] = []
        self.timer = QTimer(self)
        self.timer.setInterval(JUDGE_POLL_MS)
        self.timer.timeout.connect(self.look)

    # ------------------------------------------------------------------ while a search runs

    def wait(self, added: AddedDesign) -> None:
        """Keep a design until the search under way has ended."""
        self.waiting.append(with_title(added, (each.title for each in self.waiting)))
        self.waiting_changed.emit()

    def forget(self, place: int) -> None:
        """Take one of those out again."""
        del self.waiting[place]
        self.waiting_changed.emit()

    def search_over(self, result: ShownResult | None) -> None:
        """The search has ended with this result, or with none: then there is nothing to compare them
        with."""
        waiting, self.waiting = self.waiting, []
        self.waiting_changed.emit()
        if result is not None:
            for added in waiting:
                self.add(result, added)

    # ------------------------------------------------------------------ on a result

    def add(self, result: ShownResult, added: AddedDesign) -> None:
        """Have a design judged as those of this result, and put with them."""
        taken = [design.key for design in result.report.everything]
        taken += [each.title for of, each in self.queue if of is result]
        self.refusals = [each for each in self.refusals if each[0] is not result]
        self.queue.append((result, with_title(added, taken)))
        self.timer.start()
        self.look()

    def cancel_for(self, result: ShownResult | None) -> None:
        """Do not judge the first of the designs that wait to be added to this result: the one that
        the line names."""
        place = next((at for at, (of, _added) in enumerate(self.queue) if of is result), None)
        if place is None:
            return
        if place == 0:
            self.give_way()
        del self.queue[place]
        self.said.emit()

    def give_way(self) -> bool:
        """End the judging under way, to begin it again later, as a search is to start and only so many
        may run at a time. False if there is none."""
        if self.running is None:
            return False
        self.running.cancel()
        self.running = None
        return True

    def result_in(self, file: SavedSearch) -> ShownResult | None:
        """The result kept in this file that a design is still to be added to."""
        for of, _added in self.queue:
            if of.file is not None and of.file.file == file.file:
                return of
        return None

    def stop(self) -> None:
        """End it all: RayCrafter ends."""
        self.timer.stop()
        if self.running is not None:
            self.running.cancel()
        self.running, self.queue, self.waiting = None, [], []

    def words_of(self, result: ShownResult | None) -> tuple[str, bool]:
        """What is to be said on the page of this result, and whether a design is being judged."""
        mine = [added.title for of, added in self.queue if of is result]
        if mine:
            is_first = self.queue[0][0] is result
            share = self.running.fraction() if is_first and self.running is not None else 0.0
            more = f", then {len(mine) - 1} more" if len(mine) > 1 else ""
            return f"{mine[0]} is being judged: {100.0 * share:.0f} %{more}", True
        return " ".join(words for of, words in self.refusals if of is result), False

    def look(self) -> None:
        """Take what is ready, and start on the next."""
        if not self.queue:
            self.timer.stop()
            return
        result, added = self.queue[0]
        if self.running is None:
            self._start(result, added)
            self.said.emit()
            return
        try:
            judged = self.running.result()
        except RuntimeError as problem:
            self._next()
            self._refuse(result, added, str(problem))
        else:
            if judged is not None:
                self._next()
                self._take(result, added, judged)
        self.said.emit()

    def _next(self) -> None:
        self.running = None
        self.queue.pop(0)

    def _start(self, result: ShownResult, added: AddedDesign) -> None:
        asked = result.asked
        assert asked is not None
        try:
            self.running = result.search.judge(
                added.bench, asked.values, asked.bench, result.report.measure.in_practice
            )
        except ValueError:
            return  # two jobs run already: it is tried again

    def _refuse(self, result: ShownResult, added: AddedDesign, why: str) -> None:
        self.refusals.append((result, f"{added.title} was not added. {why.rstrip('.')}."))

    def _take(self, result: ShownResult, added: AddedDesign, judged: Any) -> None:
        assert result.asked is not None
        design = replace(judged.design, key=added.title, title=added.title)
        if note := self.note_for(result):
            design = replace(design, notes=(note, *design.notes))
        result.search.add_own(design.key, judged, result.asked.bench)
        report: SearchReport = result.report
        result.report = replace(report, own=(*report.own, design))
        self.judged.emit(result)


def join_own_designs(window: SearchWindow, source: BenchSource | None) -> None:
    """Let the user add designs in this window, while a search runs and to its result; ``source`` is
    None where that cannot be."""
    panel, page, own = window.running_page.own_designs, window.compare_page, window.own
    if source is not None:
        panel.button.set_source(source)
        page.own_button.set_source(source)
    own.note_for = window.other_version_note
    panel.button.added.connect(own.wait)
    panel.button.refused.connect(window.message.setText)
    panel.removed.connect(own.forget)
    own.waiting_changed.connect(lambda: panel.show_designs([each.title for each in own.waiting]))
    page.own_button.added.connect(window.add_own)
    page.own_button.refused.connect(window.message.setText)
    page.judging_line.cancelled.connect(lambda: own.cancel_for(window.result))
    own.said.connect(window.say_own)
    own.judged.connect(window.own_judged)
