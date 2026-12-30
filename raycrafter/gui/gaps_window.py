"""The "Optimise several gaps" window (Optimise menu, and a gap's menu; #593).

A small form says what the design is to do (the task, and if wanted the magnification and the
longest total length), and which gaps may change. **Optimise** looks for the best lengths of them
all together (``raycrafter.core.gap_search``) in a worker process, as the agents' searches run
(``raycrafter.control.gap_search_jobs``), so the main window stays usable. The process starts when
the window opens and stands by until it closes, as it takes seconds to load the optics. **Stop** ends the
search with the best design so far. What was found stands beside the bench as it is, in one
table, with what the search says about it. **Apply** sets the gaps, as one undo step; until then
nothing on the bench changes. A result is for the bench it was found for: once that has changed it
cannot be applied, and the window says so.

The optics are the core's: what the form starts with is ``core.design_form``'s, which gaps can move
``core.gap_optimisation``'s, and whether the bench has changed ``core.design_fingerprint``'s. The form
follows the bench once a change has settled, while the window is open; never during a drag.
"""

from __future__ import annotations

import html
import math
import time
from dataclasses import asdict, dataclass, field
from typing import TYPE_CHECKING

from PyQt6.QtCore import Qt, QTimer
from PyQt6.QtGui import QResizeEvent, QShortcut, QStandardItemModel
from PyQt6.QtWidgets import (
    QCheckBox,
    QFrame,
    QGridLayout,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from raycrafter import palette
from raycrafter.control.gap_search_jobs import GapSearchJobs
from raycrafter.control.gap_search_tools import check_to_plain
from raycrafter.core.design_check import LENGTH, MAGNIFICATION
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.design_form import (
    GapChoice,
    design_now,
    gap_choices,
    likeliest_task,
    starting_magnification,
)
from raycrafter.core.design_request import (
    COLLIMATE_SOURCE,
    EXPAND,
    FOCUS_TO_SPOT,
    GOAL_OF_TASK,
    RELAY,
    SMALLEST_GAP_MM,
    DesignRequest,
    checked_request,
    task_problem,
)
from raycrafter.core.gap_optimisation import COLLIMATE, FOCUS
from raycrafter.core.gap_search import GapChange
from raycrafter.core.gaps import SOURCE_GAP_INDEX
from raycrafter.core.state import OpticalState, state_to_dict
from raycrafter.gui.bar_controls import drop_down, number_box
from raycrafter.gui.gap_optimiser import format_merit
from raycrafter.gui.scrolling_dialog import ScrollingDialog
from raycrafter.gui.undo_keys import leave_undo_keys_to_window

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

MENU_ENTRY = "Optimise several gaps\u2026"  # in a gap's menu
OPTIMISE_ENTRY = "Gaps\u2026"  # in the Optimise menu
TASK_NAMES = {
    EXPAND: "Expand a beam",
    RELAY: "Relay an image",
    FOCUS_TO_SPOT: "Focus to a spot",
    COLLIMATE_SOURCE: "Collimate a source",
}
MAGNIFICATION_TIPS = {
    EXPAND: "Beam width out over beam width in",
    RELAY: "Image size over object size",
}
QUALITY_NAMES = {COLLIMATE: "RMS angle of the light out", FOCUS: "RMS spot radius"}

HINT = "Nothing on the bench changes until you press Apply."
NO_LENS = "There is no lens on the bench, so there is no gap to optimise."
STALE = (
    "The bench has changed since these gaps were found, so they cannot be applied. "
    "Press Optimise again to search from the bench as it is now."
)
STARTING = "Starting. Loading the optics takes some seconds."
STOPPING = "Stopping, and checking the best design so far"
STOPPED_EARLY = "Stopped before anything was found."
MUCH_LONGER = 2.0  # times the length of the bench as it is
MUCH_LONGER_HINT = "This is more than twice as long as now: a longest total length would limit it."
NOW, BEFORE = "Now", "Before"  # what the column of the bench is headed
NOTHING = "\u2014"  # in the table where there is no value

WINDOW_WIDTH_PX = 590
NAME_GAP_PX = 10  # between a tick box and its name, and a little over
BOX_WIDTH_PX = 110
TASK_WIDTH_PX = 170
VALUE_WIDTH_PX = 112
TABLE_HEIGHT_PX = 320  # room for five gaps or so; more are scrolled to
MESSAGE_HEIGHT_PX = 116  # room for the longest usual notes; more are scrolled to
POLL_MS = 100
PROGRESS_STEPS = 1000


class _NameTick(QCheckBox):
    """The tick box of a gap, with as much of its name as there is room for beside the values."""

    def __init__(self, name: str) -> None:
        super().__init__()
        self.setAttribute(Qt.WidgetAttribute.WA_LayoutUsesWidgetRect)  # as ``style.check_box``
        self.name = name
        self.setToolTip(name)
        # It takes the room there is, and asks for none.
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Fixed)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Shorten the name to the new width, in the middle: both its ends name a part."""
        super().resizeEvent(event)
        self.setText("")
        room_px = self.width() - self.sizeHint().width() - NAME_GAP_PX
        name = self.fontMetrics().elidedText(self.name, Qt.TextElideMode.ElideMiddle, room_px)
        self.setText(name.replace("&", "&&"))


@dataclass
class _GapRow:
    """One gap's widgets in the table."""

    choice: GapChoice
    tick: _NameTick
    now: QLabel
    found: QLabel


@dataclass
class GapsSearch:
    """A search as agents are told of it (``raycrafter.gui.open_searches``), whatever the form and
    the table show by then.

    Attributes
    ----------
    asked : str
        What was asked, in one line.
    values : dict
        The ``DesignRequest``.
    result : dict or None
        ``gap_search_tools.result_to_plain``'s, once there is one.
    failure : str
        Why it failed, if it did.
    applied : str
        The fingerprint of the bench with the gaps that were found, once they are set there.
    ended_at : float
        When, in seconds since 1970.
    """

    asked: str
    values: dict
    result: dict | None = None
    failure: str = ""
    applied: str = ""
    ended_at: float = field(default_factory=time.time)


class GapsWindow(ScrollingDialog):
    """The form, the search and its result (see the module docstring).

    Parameters
    ----------
    window : MainWindow
        The window whose bench is optimised.
    """

    def __init__(self, window: MainWindow) -> None:
        super().__init__(window)
        self.main_window = window
        self.setWindowTitle("Optimise several gaps")
        # Its worker process, which takes seconds to load the optics, stands by while this is open.
        self.jobs = GapSearchJobs()
        self.job_id: str | None = None  # of the search under way
        self.asked: DesignRequest | None = None  # what the search, or its result, is for
        self.result: dict | None = None  # ``gap_search_tools.result_to_plain``'s
        self.under_way: GapsSearch | None = None  # the search under way
        self.last_found: GapsSearch | None = None  # the last one with a result
        self.last_failed: GapsSearch | None = None  # that failed, until the next one starts
        self.last_words = ""  # how the last search or Apply ended, where there is no result
        self.words_are_new = False  # they hold until the bench changes after it next settles
        self.design = ""  # the fingerprint of the bench the form was filled from
        self.measured = ""  # that of the bench ``now`` is of
        self.magnification_is_the_users = False  # typed, so it does not follow the bench
        self.now: dict | None = None  # the bench as it is, ``check_to_plain``'s
        self.rows: list[_GapRow] = []
        self.table_task = ""  # the task the table was made for
        self.shared_reason: str | None = None  # why no gap can move, if it is one reason
        self.poll_timer = QTimer(self)
        self.poll_timer.setInterval(POLL_MS)
        self.poll_timer.timeout.connect(self.poll)
        self._build_widgets()

    # ------------------------------------------------------------------ setup

    def _build_widgets(self) -> None:
        self.task_box = drop_down(TASK_WIDTH_PX)
        for task, name in TASK_NAMES.items():
            self.task_box.addItem(name, task)
        self.task_box.setToolTip("What the design is to do")
        self.magnification_label = QLabel("Magnification")
        self.magnification_box = number_box(BOX_WIDTH_PX, (0.0, 10000.0), 3, "x")
        self.magnification_box.setSpecialValueText("any")
        self.longest_box = number_box(BOX_WIDTH_PX, (0.0, 100000.0), 1, " mm")
        self.longest_box.setSpecialValueText("no limit")
        self.smallest_box = number_box(BOX_WIDTH_PX, (0.0, 1000.0), 2, " mm")
        self.smallest_box.setValue(SMALLEST_GAP_MM)
        self.smallest_box.setToolTip("Least air between two parts, where they come closest")
        for widget in (self.magnification_label, self.magnification_box):
            policy = widget.sizePolicy()
            policy.setRetainSizeWhenHidden(True)  # nothing moves as the task changes
            widget.setSizePolicy(policy)
        self.form = QWidget()
        form = QGridLayout(self.form)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(8)
        for row, column, label, box in (
            (0, 0, QLabel("Task"), self.task_box),
            (0, 3, self.magnification_label, self.magnification_box),
            (1, 0, QLabel("Longest total length"), self.longest_box),
            (1, 3, QLabel("Smallest gap"), self.smallest_box),
        ):
            form.addWidget(label, row, column)
            form.addWidget(box, row, column + 1, Qt.AlignmentFlag.AlignLeft)
        form.setColumnMinimumWidth(2, 24)
        form.setColumnStretch(5, 1)

        self.table = QScrollArea()
        self.table.setObjectName("gapsTable")
        self.table.setWidgetResizable(True)
        self.table.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.table.setFixedHeight(TABLE_HEIGHT_PX)

        self.message = QLabel()
        self.message.setWordWrap(True)
        self.message.setAlignment(Qt.AlignmentFlag.AlignTop | Qt.AlignmentFlag.AlignLeft)
        self.message.setTextFormat(Qt.TextFormat.RichText)
        self.message_area = message_area = QScrollArea()
        message_area.setObjectName("gapsMessage")
        message_area.setWidgetResizable(True)
        message_area.setFrameShape(QFrame.Shape.NoFrame)
        message_area.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        message_area.setFixedHeight(MESSAGE_HEIGHT_PX)
        message_area.setWidget(self.message)

        self.progress = QProgressBar()
        self.progress.setObjectName("gapsBar")
        self.progress.setRange(0, PROGRESS_STEPS)
        self.progress.setTextVisible(False)
        self.progress.setFixedHeight(10)
        policy = self.progress.sizePolicy()
        policy.setRetainSizeWhenHidden(True)
        self.progress.setSizePolicy(policy)
        self.progress.hide()

        self.optimise_button = QPushButton("Optimise again")  # its longest text, for its width
        self.stop_button = QPushButton("Stop")
        self.stop_button.setToolTip("End the search with the best so far")
        self.apply_button = QPushButton("Apply")
        self.apply_button.setToolTip("Set the gaps on the bench")
        self.close_button = QPushButton("Close")
        self.optimise_button.setMinimumWidth(self.optimise_button.sizeHint().width() + 20)
        buttons = QHBoxLayout()
        for button in (self.optimise_button, self.stop_button):
            buttons.addWidget(button)
        buttons.addStretch(1)
        for button in (self.apply_button, self.close_button):
            buttons.addWidget(button)
        for button in (
            self.optimise_button,
            self.stop_button,
            self.apply_button,
            self.close_button,
        ):
            button.setAutoDefault(False)  # Enter ends the typing of a number, and no more

        layout = QVBoxLayout()
        layout.setSpacing(10)
        layout.addWidget(self.form)
        layout.addWidget(self.table)
        layout.addWidget(message_area)
        footer = QVBoxLayout()
        footer.setSpacing(10)
        footer.addWidget(self.progress)
        footer.addLayout(buttons)
        self.lay_out(layout, footer, (9, 9, 9, 9), spacing=10)
        self.scroller.widget().setFixedWidth(WINDOW_WIDTH_PX - 18)
        # On a low screen it is wider by the bar that scrolls it, and never by more
        bar_px = self.scroller.verticalScrollBar().sizeHint().width()
        self.setMaximumWidth(WINDOW_WIDTH_PX + bar_px)

        self.task_box.currentIndexChanged.connect(self._task_chosen)
        self.magnification_box.valueChanged.connect(self._magnification_typed)
        line = self.magnification_box.lineEdit()
        assert line is not None
        line.textEdited.connect(self._magnification_edited)  # also to the number there was
        self.longest_box.valueChanged.connect(self._form_changed)
        self.smallest_box.valueChanged.connect(self._form_changed)
        self.optimise_button.clicked.connect(self.optimise)
        self.stop_button.clicked.connect(self.stop_early)
        self.apply_button.clicked.connect(self.apply)
        self.close_button.clicked.connect(self.reject)
        # The main window's own keys do not reach this one.
        for box in (self.magnification_box, self.longest_box, self.smallest_box):
            leave_undo_keys_to_window(box)
        window = self.main_window
        for action, step in ((window.undo_action, window.undo), (window.redo_action, window.redo)):
            for keys in action.shortcuts():
                QShortcut(keys, self, activated=step)

    @property
    def _state(self) -> OpticalState:
        return self.main_window.model.state

    @property
    def is_running(self) -> bool:
        """True while a search is under way."""
        return self.job_id is not None

    # --------------------------------------------------------- the form and the bench

    def open_on_bench(self, element_index: int | None = None) -> None:
        """Show the window. Unless it was filled in for the bench as it is, it starts anew. The gap
        behind ``element_index``, whose menu opened it, is ticked."""
        self.main_window.finish_pending_redraw()
        if not self.is_running and self.design != design_fingerprint(self._state):
            self._start_anew()
        for row in self.rows if not self.is_running else []:
            if row.choice.index == element_index and row.choice.problem is None:
                row.tick.setChecked(True)
        self.show()
        self.raise_()
        self.activateWindow()
        self.jobs.keep_ready()

    def _start_anew(self) -> None:
        """Fill the form in for the bench as it is, with nothing left of what was typed."""
        self.result, self.last_words = None, ""
        self.magnification_is_the_users = False
        self._set_quietly(self.longest_box, 0.0)
        self._set_quietly(self.smallest_box, SMALLEST_GAP_MM)
        self._read_bench(choose_task=True)

    def _is_another_bench(self) -> bool:
        """True if none of the parts the form lists are on the bench, and others are."""
        listed = {row.choice.front_id for row in self.rows} - {""}
        there = {element.element_id for element in self._state.elements}
        return bool(listed) and bool(there) and not listed & there

    def bench_settled(self) -> None:
        """A change of the bench has settled: show it, or that the result is no longer for it. For
        another bench (another file was opened) the form starts anew."""
        if not self.isVisible() or self.is_running:
            return
        if self._is_another_bench():
            self._start_anew()
            return
        design = design_fingerprint(self._state)
        if self.words_are_new:
            self.words_are_new = False
        elif design != self.design:
            self.last_words = ""
        if self.result is None:
            self._read_bench()
        else:
            self._follow_with_magnification()
            self._show_state()

    def _follow_with_magnification(self) -> None:
        """Beside a result, which stays as it is: start the magnification from the bench as it is
        now, for the next search."""
        if design_fingerprint(self._state) != self.measured:
            self._measure_now()

    def _read_bench(self, choose_task: bool = False) -> None:
        """Fill the form's gaps, and the bench's own values, from the bench as it is. The gaps
        that were ticked, and what was typed, stay."""
        state = self._state
        has_lens = bool(state.focusing_elements)
        task = self.task
        if has_lens and (choose_task or task_problem(state, task) is not None):
            task = likeliest_task(state)
            self._set_task(task)
        self._grey_impossible_tasks()
        design = design_fingerprint(state)
        if design != self.measured or task != self.table_task or choose_task:
            self._measure_now()
        self.design = design
        keep = {} if choose_task else {row.choice.front_id: row.tick for row in self.rows}
        ticked = {front_id: tick.isChecked() for front_id, tick in keep.items() if tick.isEnabled()}
        choices = gap_choices(state, task) if has_lens else []
        if choose_task or self.table_task != task or choices != [row.choice for row in self.rows]:
            self._build_table(choices, ticked)
            self.table_task = task
        self._show_state()

    def _measure_now(self) -> None:
        """Measure what the bench does as it is, and start the magnification from that unless the
        user gave one."""
        self.measured = design_fingerprint(self._state)
        try:
            has_lens = bool(self._state.focusing_elements)
            check = design_now(self._state, self.task) if has_lens else None
        except ValueError:  # it cannot be measured as it is
            check = None
        self.now = None if check is None else check_to_plain(check)
        if not self.magnification_is_the_users:
            start = None if check is None else starting_magnification(check)
            self._set_quietly(self.magnification_box, start or 0.0)  # 0: any
        has_magnification = self.task in MAGNIFICATION_TIPS
        self.magnification_label.setVisible(has_magnification)
        self.magnification_box.setVisible(has_magnification)
        self.magnification_box.setToolTip(MAGNIFICATION_TIPS.get(self.task, ""))
        ends = "object" if self._state.has_finite_object else "first part"
        last = "image plane" if GOAL_OF_TASK[self.task] == FOCUS else "last part"
        self.longest_box.setToolTip(f"From the {ends} to the {last}")

    @staticmethod
    def _set_quietly(box, value: float) -> None:
        box.blockSignals(True)
        box.setValue(value)
        box.blockSignals(False)

    @property
    def task(self) -> str:
        """The task chosen."""
        return self.task_box.currentData()

    def _set_task(self, task: str) -> None:
        self.task_box.blockSignals(True)
        self.task_box.setCurrentIndex(self.task_box.findData(task))
        self.task_box.blockSignals(False)

    def _grey_impossible_tasks(self) -> None:
        """Grey the tasks that this bench's light rules out, with the reason."""
        entries = self.task_box.model()
        assert isinstance(entries, QStandardItemModel)
        for row in range(self.task_box.count()):
            problem = task_problem(self._state, self.task_box.itemData(row))
            item = entries.item(row)
            assert item is not None
            item.setEnabled(problem is None)
            item.setToolTip(problem or "")

    def _task_chosen(self) -> None:
        """Another task: other gaps can move for it, and other things are measured."""
        self.design = self.measured = ""  # what was measured was for the other task
        self._form_changed()

    def _magnification_edited(self) -> None:
        self.magnification_is_the_users = True

    def _magnification_typed(self) -> None:
        self.magnification_is_the_users = True
        self._form_changed()

    def _form_changed(self) -> None:
        """What is asked has changed, so a result no longer answers it."""
        self.last_words = ""
        self.result = None
        if self.design != design_fingerprint(self._state):
            self._read_bench()
        else:
            self._show_state()

    def request(self) -> DesignRequest:
        """What the form asks."""
        magnification = self.magnification_box.value() if self.task in MAGNIFICATION_TIPS else 0.0
        return DesignRequest(
            task=self.task,
            gap_indices=tuple(row.choice.index for row in self.rows if row.tick.isChecked()),
            magnification=magnification or None,
            longest_mm=self.longest_box.value() or None,
            smallest_gap_mm=self.smallest_box.value(),
        )

    # -------------------------------------------------------------------- the table

    def _build_table(self, choices: list[GapChoice], ticked: dict[str, bool]) -> None:
        """List the gaps, and under them what the design does, each now and as found."""
        content = QWidget()
        content.setObjectName("gapsTableContent")
        grid = QGridLayout(content)
        grid.setContentsMargins(12, 8, 12, 8)
        grid.setHorizontalSpacing(8)
        grid.setVerticalSpacing(5)
        grid.setColumnStretch(0, 1)
        for column in (1, 2):
            grid.setColumnMinimumWidth(column, VALUE_WIDTH_PX)

        def add_heading(row: int, texts: tuple[str, ...]) -> list[QLabel]:
            headings = []
            for column, text in enumerate(texts):
                heading = QLabel(text)
                heading.setObjectName("gapsHeading")
                heading.setIndent(0)  # in line with the values: a bordered label is set in
                side = Qt.AlignmentFlag.AlignRight if column else Qt.AlignmentFlag.AlignLeft
                heading.setAlignment(side | Qt.AlignmentFlag.AlignVCenter)
                grid.addWidget(heading, row, column)  # it fills its column, whatever it says
                headings.append(heading)
            return headings

        def add_values(row: int) -> tuple[QLabel, QLabel]:
            values = QLabel(NOTHING), QLabel(NOTHING)
            for column, value in enumerate(values, start=1):
                side = Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop
                grid.addWidget(value, row, column, side)
            return values

        self.now_heading = add_heading(0, ("Gaps that may change", NOW, "Best found"))[1]
        self.rows = []
        reasons = {choice.problem for choice in choices}
        self.shared_reason = reasons.pop() if len(reasons) == 1 else None  # said once, below
        row = 1
        for choice in choices:
            tick = _NameTick(choice.name)
            tick.setEnabled(choice.problem is None)
            tick.setChecked(
                choice.problem is None and ticked.get(choice.front_id, choice.suggested)
            )
            tick.toggled.connect(self._form_changed)
            grid.addWidget(tick, row, 0)
            now, found = add_values(row)
            now.setText(f"{choice.length_mm:.3f} mm")
            now.setEnabled(choice.problem is None)
            self.rows.append(_GapRow(choice, tick, now, found))
            row += 1
            if choice.problem is not None and self.shared_reason is None:
                reason = QLabel(choice.problem)
                reason.setObjectName("hintLabel")
                reason.setWordWrap(True)
                reason.setContentsMargins(20, 0, 0, 2)
                grid.addWidget(reason, row, 0, 1, 3)
                row += 1

        rule = QFrame()
        rule.setObjectName("gapsRule")
        rule.setFixedHeight(1)
        grid.addWidget(rule, row, 0, 1, 3)
        add_heading(row + 1, ("The design",))
        self.design_values: dict[str, tuple[QLabel, QLabel]] = {}
        names = [("quality", QUALITY_NAMES[GOAL_OF_TASK[self.task]], "Over all the fields")]
        if self.task in MAGNIFICATION_TIPS:
            names.append((MAGNIFICATION, "Magnification", MAGNIFICATION_TIPS[self.task]))
        names.append((LENGTH, "Total length", self.longest_box.toolTip()))
        names.append(("light", "Light through", "Share of the rays that get through"))
        for number, (key, name, tip) in enumerate(names, start=row + 2):
            label = QLabel(name)
            label.setToolTip(tip)
            grid.addWidget(label, number, 0)
            self.design_values[key] = add_values(number)
        grid.setRowStretch(row + 2 + len(names), 1)
        # The last one may hold the box whose click has led here, so it is not deleted at once.
        old = self.table.takeWidget()
        if old is not None:
            old.deleteLater()
        self.table.setWidget(content)
        # The new boxes come after the table for the Tab key, not after the window's last button.
        before: QWidget = self.table
        for each in self.rows:
            self.setTabOrder(before, each.tick)
            before = each.tick
        self.setTabOrder(before, self.message_area)

    def _show_design(self, check: dict | None, column: int) -> None:
        """Write what a design does in one column (0: now, 1: as found)."""
        for key, labels in self.design_values.items():
            labels[column].setText(NOTHING if check is None else _value_text(check, key))
            missed = check is not None and any(
                target["name"] == key and not target["met"] for target in check["targets"]
            )
            labels[column].setStyleSheet(
                f"color: {palette.WARNING_TEXT};" if missed and column == 1 else ""
            )

    # --------------------------------------------------------------- what is shown

    def _show_state(self) -> None:
        """Bring the table, the message and the buttons up to date with where things stand."""
        running, result = self.is_running, self.result
        self._show_design(result["before"] if result is not None else self.now, 0)
        self._show_design(result["after"] if result is not None else None, 1)
        found = {} if result is None else {gap["element_index"]: gap for gap in result["gaps"]}
        for row in self.rows:
            gap = found.get(row.choice.index)
            row.found.setText(NOTHING if gap is None else f"{gap['after_mm']:.3f} mm")
            row.tick.setEnabled(row.choice.problem is None and not running)
        self.form.setEnabled(not running and bool(self.rows))
        self.progress.setVisible(running)
        self.stop_button.setEnabled(running)
        self.optimise_button.setText("Optimise" if result is None else "Optimise again")
        stale = result is not None and result["design"] != design_fingerprint(self._state)
        self.apply_button.setEnabled(result is not None and result["improved"] and not stale)
        if self.rows:  # the column is of the bench that the result is for
            self.now_heading.setText(BEFORE if stale else NOW)
        if running:
            self.optimise_button.setEnabled(False)
            return  # the message is the progress's
        problem = None if stale else self._problem()
        self.optimise_button.setEnabled(problem is None)
        if problem is not None:
            self._say(problem)
        elif result is None:
            self._say(self.last_words or HINT)
        else:
            self._show_notes(result, stale)

    def _problem(self) -> str | None:
        """Why the search cannot start, or None if it can."""
        if not self.rows:
            return NO_LENS
        if all(row.choice.problem is not None for row in self.rows):
            return f"No gap can be moved. {self.shared_reason or ''}"
        try:
            checked_request(self._state, self.request())
        except ValueError as error:
            return str(error)
        return None

    def _say(self, text: str) -> None:
        self.message.setText(html.escape(text))

    def _show_notes(self, result: dict, stale: bool) -> None:
        """Show what the search says of its result, what matters most first."""
        lines = []
        if stale:
            lines.append((STALE, True))
        missed = {target["text"] for target in result["after"]["targets"] if not target["met"]}
        for note in result["notes"]:
            lines.append((f"{note}.", any(note.endswith(text) for text in missed)))
        if not missed and not stale:
            lines.insert(0, ("Every target is met.", False))
        if not stale and result["improved"]:
            before_mm, after_mm = (result[when]["length_mm"] for when in ("before", "after"))
            if self.longest_box.value() == 0.0 and after_mm > MUCH_LONGER * before_mm:
                lines.append((MUCH_LONGER_HINT, False))
            last = HINT
            if (
                GOAL_OF_TASK[result["task"]] == FOCUS
                and self.main_window.lock_focus_button.isChecked()
            ):
                last += " That also turns Lock focus off, as it would move the image plane."
            lines.append((last, False))
        self.message.setText(
            "".join(
                f'<p style="margin: 0 0 3px 0;'
                f'{f" color: {palette.WARNING_TEXT};" if warns else ""}">{html.escape(text)}</p>'
                for text, warns in lines
            )
        )

    # ------------------------------------------------------------------ the search

    def optimise(self) -> None:
        """Start the search on the bench as it is."""
        self._finish_typing()
        if self.is_running:
            return
        self.main_window.finish_pending_redraw()
        self.result, self.last_words = None, ""
        self._read_bench()
        if self._problem() is not None:  # the bench has changed; the window says what is wrong
            return
        self.asked = self.request()
        names = {row.choice.index: row.choice.name for row in self.rows}
        self.job_id = self.jobs.start(state_to_dict(self._state), self.asked, names)
        gaps = ", ".join(names[index] for index in self.asked.gap_indices)
        self.under_way = GapsSearch(f"{TASK_NAMES[self.task]}: {gaps}", asdict(self.asked))
        self.last_failed = None
        self.progress.setValue(0)
        self._say(STARTING)
        had_keyboard = self.optimise_button.hasFocus()
        self._show_state()
        if had_keyboard:
            self.stop_button.setFocus()
        self.poll_timer.start()

    def _finish_typing(self) -> None:
        """Take a number that is still being typed: on a Mac a click on a button does not take the
        keyboard from its box, which is what ends the typing elsewhere."""
        for box in (self.magnification_box, self.longest_box, self.smallest_box):
            box.interpretText()

    def poll(self) -> None:
        """Show how far the search is, and its result once there is one."""
        if self.job_id is None:
            self.poll_timer.stop()
            return
        status = self.jobs.status(self.job_id)
        if status["state"] == "running":
            self.progress.setValue(round(status["progress_percent"] / 100.0 * PROGRESS_STEPS))
            if self.stop_button.isEnabled():
                begun = status["progress_percent"] > 0.0
                self._say(status["doing"] if begun else STARTING)
            return
        ended = self.under_way
        assert ended is not None
        ended.ended_at = time.time()
        if status["state"] == "done":
            self.result = ended.result = self.jobs.result(self.job_id)
            self.last_found = ended
        else:
            self.last_words = ended.failure = status.get("error", "")
            self.last_failed = ended
        self._search_ended()

    def _search_ended(self) -> None:
        self.job_id = self.under_way = None
        self.poll_timer.stop()
        # Greyed out, Stop would hand the keyboard on to Close, where the space bar loses the result.
        had_keyboard = self.focusWidget() in (self.stop_button, self.message_area)
        if self._is_another_bench():  # another file was opened meanwhile
            self._start_anew()
        elif self.result is None:
            self._read_bench()  # it may have changed meanwhile
        else:
            self._follow_with_magnification()
            self._show_state()
        if had_keyboard:
            self.optimise_button.setFocus()

    def stop_early(self) -> None:
        """End the search with the best design so far, or with nothing if it has hardly begun."""
        if self.job_id is None:
            return
        if self.jobs.status(self.job_id)["progress_percent"] == 0.0:
            self.stop()
            self.jobs.keep_ready()  # another one: that search's has ended with it
            self.last_words = STOPPED_EARLY
            self._show_state()
            return
        self.jobs.finish_early(self.job_id)
        if self.focusWidget() is self.stop_button:
            self.message_area.setFocus()  # until the result is there (``_search_ended``)
        self.stop_button.setEnabled(False)
        self._say(STOPPING)

    def stop(self) -> None:
        """End the search under way at once, with nothing, and its process."""
        if self.job_id is not None:
            self.jobs.cancel(self.job_id)
            self._search_ended()

    def leave_no_process(self) -> None:
        """End the search and every process: this window or RayCrafter closes."""
        self.jobs.let_go()
        self.stop()

    def done(self, code: int) -> None:
        """Closed, by its button, its frame or Escape: a search under way ends with it."""
        self.leave_no_process()
        super().done(code)

    def apply(self) -> None:
        """Set the gaps that were found, as one undo step."""
        self._finish_typing()  # which changes what is asked, so that the result is gone
        result, asked = self.result, self.asked
        if result is None or asked is None:
            return
        window = self.main_window
        window.finish_pending_redraw()  # an earlier change is a step of its own
        changes = [
            GapChange(gap["element_index"], _front_id(gap), gap["before_mm"], gap["after_mm"])
            for gap in result["gaps"]
        ]
        try:
            window.model.apply_optimised_gaps(asked, changes, result["design"])
        except ValueError as error:
            self._show_state()
            self._say(str(error))
            return
        if asked.goal == FOCUS:  # the gaps are for the image plane where they put it
            window.lock_focus_button.setChecked(False)
        window.request_update()
        if self.last_found is not None and self.last_found.result is result:
            self.last_found.applied = design_fingerprint(self._state)
        before, after = (_value_text(result[when], "quality") for when in ("before", "after"))
        self.last_words = (
            f"The gaps are set. {QUALITY_NAMES[asked.goal]}: {before} before, {after} now. "
            "Edit > Undo puts them back."
        )
        self.words_are_new = True
        self.result = None
        self._read_bench()


def _value_text(check: dict, key: str) -> str:
    """One value of ``check_to_plain``, with its unit."""
    if key == "quality":
        quality = check["quality"]
        text = format_merit(math.nan if quality is None else quality)
        return text if quality is None else f"{text} {check['quality_unit']}"
    if key == "light":
        through, launched = sum(check["rays_through"]), sum(check["rays_launched"])
        if through == launched:
            return "100 %"
        return f"{min(100.0 * through / launched, 99.9):.1f} %"  # 100 % means all of it
    if key == MAGNIFICATION:
        value = check["magnification"]
        return NOTHING if value is None else f"{value:.4g}x"
    value = check["length_mm"]
    return NOTHING if value is None else f"{value:.2f} mm"


def _front_id(gap: dict) -> str:
    """``GapChange.front_id`` of a gap of ``result_to_plain``."""
    return "" if gap["element"] == SOURCE_GAP_INDEX else gap["element"]
