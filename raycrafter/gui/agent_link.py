"""Lets an AI agent (through the MCP server) or a Python script control the window's design.

Scripts connect with ``raycrafter.api.Bench.connect()``; they use the same calls as agents,
plus ``LINK_ONLY_TOOL_NAMES``.

A web page may also ask the window to open a design from the evaluation site
(``open_from_browser``, #292; the link server's ``GET /open``): the download happens on the
server thread, and only the opening is handed to the GUI thread.

``AgentLink`` runs a ``LinkServer`` (``raycrafter.control.link``) that receives tool calls on
a background thread. Qt widgets and the model may only be touched from the GUI thread, so each
call is handed to the GUI thread with a signal; the server thread waits there for the answer.
After a call that edits the design, the window redraws, so the user watches the agent work.

While a menu or a dialog of the window is open, what the user chooses in it is still to act on
the element it was opened for, so calls that edit wait until it is closed (#516), and those
behind them wait their turn. So they do while the user is dragging something (#531). Calls that
only read the design run meanwhile.

A design an agent opens takes the place of the one on the bench as with File > Open: it is
listed under Open Recent, and it ends a lesson (#531). No dialog asks about it, as the agent
waits for the answer: the tool refuses to throw away unsaved work unless told to, and so it is
for the user's own design that the lesson had set aside.

"Lock focus" is the window's, so the tools (``raycrafter.control``) know nothing of it (#515).
A tool that places the image plane itself says so (``DesignTools.image_plane_placed``), and the
lock is then switched off. After any other edit the image plane is put back in focus before the
answer goes out, so that the answer describes what the window shows.

The GUI thread can do nothing else while it runs a call, so the analyses that can take long
(``BACKGROUND_TOOL_NAMES``) are not run there. The GUI thread only takes a copy of the design;
the server thread then waits while a separate process works on the copy
(``raycrafter.control.tool_process``), and the status bar says so (``g.agent_activity``).
That process runs one call at a time, so the tools that take minutes (``OWN_WORKER_TOOL_NAMES``,
a tolerance analysis) have a second one, and the other analyses are not kept waiting.
"""

from __future__ import annotations

import copy
import threading
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path
from typing import cast

from PyQt6.QtCore import QObject, QTimer, pyqtSignal
from PyQt6.QtWidgets import QApplication

from raycrafter.control.design_download import check_repository_path, download_design
from raycrafter.control.link import EXTRA_TIMEOUTS_S, LinkServer
from raycrafter.control.tool_names import (
    BACKGROUND_TOOL_NAMES,
    EDITING_TOOL_NAMES,
    LINK_ONLY_TOOL_NAMES,
    OWN_WORKER_TOOL_NAMES,
    TOOL_NAMES,
)
from raycrafter.control.tool_process import ToolProcess, design_snapshot
from raycrafter.control.tools import DesignTools
from raycrafter.gui.open_searches import open_searches
from raycrafter.gui.safety_net import run_part_guarded

# The tools that do what File > New, Open and Import do: the design then counts as saved.
DESIGN_REPLACING_TOOL_NAMES = {"new_design", "load_project", "load_zmx"}
FILE_OPENING_TOOL_NAMES = {"load_project", "load_zmx"}  # which Open Recent then lists
# The tools that add, rename or remove saved parts, which the custom parts drawer lists.
USER_PART_TOOL_NAMES = {
    "save_user_part",
    "rename_user_part",
    "delete_user_part",
    "make_singlet_part",
    "make_mirror_part",
    "make_tunable_lens_part",
}
REQUEST_TIMEOUT_S = 100.0  # shorter than the client's wait, so the client gets a clear answer
STATUS_MESSAGE_MS = 3000
LOCK_FOCUS_OFF_NOTE = "Lock focus was on: switched off"
LOCK_FOCUS_ON_NOTE = "Lock focus is back on: it would not move this design's image plane"
LESSON_ENDED_NOTE = "The user was in a lesson: this design has ended it"
RETRY_INTERVAL_MS = 50  # how often to look whether what is in the way of an edit has gone

# What an edit waits for, in the words of the error if it waits too long.
MENU_OR_DIALOG = "a menu or dialog is open in the RayCrafter window. Ask the user to close it"
DRAG = "the user is dragging something in the RayCrafter window. Ask them to let go of it"


def menu_or_dialog_is_open() -> bool:
    """True while the window waits for the user in a menu, a drop-down's list or a dialog.

    A native file or colour dialog of macOS counts too: Qt keeps its own dialog, unseen, as
    the active modal widget while the system's is shown.
    """
    return (
        QApplication.activePopupWidget() is not None or QApplication.activeModalWidget() is not None
    )


class _Request:
    """One piece of work waiting for the GUI thread.

    Parameters
    ----------
    action : callable
        The work; what it returns is the answer.
    only_reads : bool
        True if it changes nothing, so that it may run while a menu or dialog is open, or
        something is dragged.
    """

    def __init__(self, action: Callable[[], object], only_reads: bool = False) -> None:
        self.action = action
        self.only_reads = only_reads
        self.finished = threading.Event()
        self.held_back_by = ""  # what was in the way when it was last looked at
        self.result: object = None
        self.error: Exception | None = None
        # The GUI thread starts it or the caller gives it up, whichever comes first.
        self._lock = threading.Lock()
        self._started = False
        self.abandoned = False

    def abandon(self) -> bool:
        """The caller stops waiting. True if the work had not started, and so never will."""
        with self._lock:
            self.abandoned = not self._started
            return self.abandoned

    def run(self) -> None:
        """Do the work and hand the result, or the error, back; nothing if it was given up."""
        with self._lock:
            if self.abandoned:
                return
            self._started = True
        try:
            self.result = self.action()
        except Exception as error:  # reported to the agent; the window carries on
            self.error = error
        finally:
            self.finished.set()


class AgentLink(QObject):
    """Receives agent tool calls and runs them on the window's model, or, for the slow
    analyses, on a copy of its design in another process.

    Parameters
    ----------
    window : MainWindow
        The window whose design the agent controls.
    endpoint_path : Path, optional
        Where to write the endpoint file; the usual place if omitted.
    sender : str
        Who is calling, as the status bar names it.
    """

    _request_received = pyqtSignal(object)
    _background_started = pyqtSignal(str)
    _background_finished = pyqtSignal(str)

    def __init__(self, window, endpoint_path: Path | None = None, sender: str = "Agent") -> None:
        super().__init__(window)
        self.window = window
        self.sender_name = sender
        self.tools = DesignTools(window.model)
        self.tools.report_source = lambda: window.tolerancing.report_snapshot()  # #295
        self.tools.search_source = lambda: open_searches(window)  # #608
        self.tools.image_plane_placed = self._note_image_plane_placed
        self._image_plane_placed = False  # by the edit under way
        self._state_before = window.model.state  # a copy from before the edit under way
        self.tool_process = ToolProcess()  # starts its process when first used
        self.long_tool_process = ToolProcess()  # for OWN_WORKER_TOOL_NAMES alone
        self.server = LinkServer(
            self._handle_on_server_thread, endpoint_path, open_handler=self.open_from_browser
        )
        self._waiting: deque[_Request] = deque()  # in the order they came
        self._running = False  # a request is being carried out
        self._retry_timer = QTimer(self)
        self._retry_timer.setSingleShot(True)
        self._retry_timer.setInterval(RETRY_INTERVAL_MS)
        self._retry_timer.timeout.connect(self._run_waiting_requests)
        # Emitted from a server thread and received here (the GUI thread), so Qt queues them.
        self._request_received.connect(self._run_on_gui_thread)
        self._background_started.connect(self._show_background_started)
        self._background_finished.connect(self._show_background_finished)

    def start(self) -> None:
        """Start listening."""
        self.server.start()
        # Help > Comparison with Zemax (web) needs the port and the browser token
        self.window.agent_link = self

    def stop(self) -> None:
        """Stop listening, remove the endpoint file and stop any analysis under way."""
        self.server.stop()
        self.tool_process.close()
        self.long_tool_process.close()

    # ------------------------------------------------------------------ on a server thread

    def _handle_on_server_thread(self, tool_name: str, arguments: dict) -> object:
        """Run one call and return its result (runs on a server thread)."""
        if tool_name not in TOOL_NAMES + LINK_ONLY_TOOL_NAMES:
            raise ValueError(f"Unknown tool {tool_name!r}")
        if tool_name in BACKGROUND_TOOL_NAMES:
            return self._run_in_background(tool_name, arguments)
        return self._wait_for_gui_thread(
            lambda: self._run_on_model(tool_name, arguments),
            only_reads=tool_name not in EDITING_TOOL_NAMES,
        )

    def _run_in_background(self, tool_name: str, arguments: dict) -> object:
        """Run a slow analysis in the worker process, on the design as it is now."""
        # For the copy and the analysis; a tolerance analysis may take much longer.
        deadline = time.monotonic() + REQUEST_TIMEOUT_S + EXTRA_TIMEOUTS_S.get(tool_name, 0.0)
        design = cast(
            dict,
            self._wait_for_gui_thread(lambda: design_snapshot(self.window.model), only_reads=True),
        )
        self._background_started.emit(tool_name)
        try:
            time_left_s = max(deadline - time.monotonic(), 0.0)
            return self.process_for(tool_name).call(tool_name, arguments, design, time_left_s)
        finally:
            self._background_finished.emit(tool_name)

    def process_for(self, tool_name: str) -> ToolProcess:
        """The worker process a background tool runs in (see the module docstring)."""
        if tool_name in OWN_WORKER_TOOL_NAMES:
            return self.long_tool_process
        return self.tool_process

    def _wait_for_gui_thread(
        self, action: Callable[[], object], only_reads: bool = False
    ) -> object:
        """Hand some work to the GUI thread and wait for its result."""
        request = _Request(action, only_reads)
        self._request_received.emit(request)
        if not request.finished.wait(REQUEST_TIMEOUT_S):
            if request.abandon() and request.held_back_by:
                raise ValueError(f"Nothing was done: {request.held_back_by}, then try again")
            raise ValueError(
                "The RayCrafter window did not answer in time: it is busy, or still working "
                "on the request"
            )
        if request.error is not None:
            raise request.error
        return request.result

    def open_from_browser(self, file: str) -> str:
        """Download repository file ``file`` and open it in the window (runs on a server thread).

        Returns the sentence the browser tab shows; raises ValueError with the reason if the
        design is refused, cannot be downloaded or is not opened.
        """
        file = check_repository_path(file)
        data = download_design(file)  # here, so the window is not held up by the network
        name = file.rsplit("/", 1)[-1]
        return cast(str, self._wait_for_gui_thread(lambda: self._open_design(data, name)))

    # ------------------------------------------------------------------ on the GUI thread

    def _open_design(self, data: bytes, name: str) -> str:
        """Open downloaded bytes as a design, and bring the window to the front."""
        if self.window.isMinimized():
            self.window.showNormal()
        else:
            self.window.show()
        self.window.raise_()
        self.window.activateWindow()
        return self.window.files.open_downloaded_design(data, name)

    def _run_on_gui_thread(self, request: _Request) -> None:
        """Do one piece of work, after those that came before it."""
        self._waiting.append(request)
        self._run_waiting_requests()

    def _run_waiting_requests(self) -> None:
        """Do the waiting work in order, as far as what the user is doing allows."""
        in_the_way = self._what_is_in_the_way()
        for request in self._waiting:
            request.held_back_by = in_the_way
        if self._running:
            return  # inside a dialog that a request opened: that call goes on with the rest
        self._running = True
        try:
            while self._waiting:
                request = self._waiting[0]
                if not (request.only_reads or request.abandoned) and self._what_is_in_the_way():
                    self._retry_timer.start()
                    return
                self._waiting.popleft()
                request.run()
        finally:
            self._running = False

    def _what_is_in_the_way(self) -> str:
        """What an edit has to wait for, for its error message; "" if nothing."""
        if menu_or_dialog_is_open():
            return MENU_OR_DIALOG
        return DRAG if self.window.is_dragging() else ""

    def _run_on_model(self, tool_name: str, arguments: dict) -> object:
        """Run one tool on the window's model and, if it edited the design, redraw."""
        tool_before = self.window.tools.tool  # the palette's
        if tool_name in EDITING_TOOL_NAMES:
            # So that each edit is an undo step of its own, however quickly they come.
            self.window.finish_pending_redraw()
        self._image_plane_placed = False
        if tool_name in DESIGN_REPLACING_TOOL_NAMES:
            self._check_set_aside_design(arguments)
        if tool_name in EDITING_TOOL_NAMES:
            self._state_before = copy.deepcopy(self.window.model.state)
        try:
            result = getattr(self.tools, tool_name)(**arguments)
        except Exception:
            if tool_name in EDITING_TOOL_NAMES and self._bench_changed():
                self._show_edited_bench()  # it failed part way: show what it did
            raise
        if tool_name in DESIGN_REPLACING_TOOL_NAMES:
            result = self._end_lesson(cast(dict, result))
        if tool_name in FILE_OPENING_TOOL_NAMES:
            self.window.files.remember(arguments["file_path"])
        if tool_name in EDITING_TOOL_NAMES:
            result = self._show_edit(tool_name, result)
        if tool_name in USER_PART_TOOL_NAMES:  # the custom drawer may list them
            self.window.tools.custom_parts.parts_changed(tool_before)
        if tool_name in TOOL_NAMES:  # not for a script quietly copying the design
            self._show_tool_name(tool_name)
        return result

    def _check_set_aside_design(self, arguments: dict) -> None:
        """Refuse to replace the design during a lesson if that would lose unsaved changes to
        the user's own, set aside for the lesson; the tool itself sees only the lesson's."""
        session = self.window.lessons.session
        if session.set_aside_has_unsaved_changes() and not arguments.get("discard_unsaved"):
            raise ValueError(
                "The user is in a lesson, and their own design, set aside meanwhile, has unsaved "
                "changes. Ask them to end the lesson and save it, or pass discard_unsaved=true "
                "to throw the changes away."
            )

    def _end_lesson(self, result: dict) -> dict:
        """End any lesson, as the design just put on the bench has replaced its step's. Returns
        the tool's ``result``, with a note if there was one."""
        if not self.window.lessons.session.active:
            return result
        self.window.lessons.end_lesson(bring_back_design=False)
        return {**result, "notes": [*result.get("notes", []), LESSON_ENDED_NOTE]}

    def _note_image_plane_placed(self) -> None:
        self._image_plane_placed = True

    def _show_edit(self, tool_name: str, result: object) -> object:
        """Redraw after an edit, settle where the image plane is, and return the tool's
        ``result`` brought up to date with that, with a note if "Lock focus" was switched."""
        window = self.window
        was_locked = window.lock_focus_button.isChecked()
        if tool_name in DESIGN_REPLACING_TOOL_NAMES:
            window.files.show_replaced_design()
        elif tool_name == "choose_design":
            window.design_bar.show_chosen_design(window.model.current_design())
        else:
            if self._image_plane_placed:
                window.lock_focus_button.setChecked(False)
            self._show_edited_bench()

        # Now, not with the redraw that is due, as the answer goes out before that.
        run_part_guarded(window, window.apply_focus_locks)
        if tool_name in DESIGN_REPLACING_TOOL_NAMES:
            window.model.mark_saved()  # any refocus is part of opening it
        locked = window.lock_focus_button.isChecked()
        if isinstance(result, dict):
            is_whole_design = "elements" in result and "image_z_mm" in result
            if is_whole_design and (was_locked or locked):
                result = {**result, **self.tools.get_design()}
            if was_locked != locked:
                note = LOCK_FOCUS_ON_NOTE if locked else LOCK_FOCUS_OFF_NOTE
                result = {**result, "notes": [*result.get("notes", []), note]}
        return result

    def _bench_changed(self) -> bool:
        """True if the edit under way changed the design, other than which field is selected."""
        state = self.window.model.state
        self._state_before.selected_field_index = state.selected_field_index
        return state != self._state_before

    def _show_edited_bench(self) -> None:
        """Redraw after an edit. One that changed nothing on the bench (a save, another field
        selected) leaves a gap being typed and a lens being placed as they are (#519)."""
        window = self.window
        selected_before = self._state_before.selected_field_index
        if self._bench_changed():
            window.show_new_design()
        else:
            window.design_bar.refresh()  # it may have kept or renamed a named design
            if window.model.state.selected_field_index != selected_before:
                window.field_editor.refresh()
            window.request_update()
        window.files.update_title()  # a save changes the title too

    def _show_background_started(self, tool_name: str) -> None:
        self.window.agent_activity.started(tool_name)

    def _show_background_finished(self, tool_name: str) -> None:
        self.window.agent_activity.finished(tool_name)
        self._show_tool_name(tool_name)

    def _show_tool_name(self, tool_name: str) -> None:
        self.window.statusBar().showMessage(f"{self.sender_name}: {tool_name}", STATUS_MESSAGE_MS)
