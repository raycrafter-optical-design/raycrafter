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

The GUI thread can do nothing else while it runs a call, so the analyses that can take long
(``BACKGROUND_TOOL_NAMES``) are not run there. The GUI thread only takes a copy of the design;
the server thread then waits while a separate process works on the copy
(``raycrafter.control.tool_process``), and the status bar says so (``g.agent_activity``).
That process runs one call at a time, so the tools that take minutes (``OWN_WORKER_TOOL_NAMES``,
a tolerance analysis) have a second one, and the other analyses are not kept waiting.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import cast

from PyQt6.QtCore import QObject, pyqtSignal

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

# The tools that add, rename or remove saved parts, which the custom parts drawer lists.
# The tools that put a different design on the bench, rather than edit the one there.
DESIGN_REPLACING_TOOL_NAMES = {"new_design", "load_project", "load_zmx", "choose_design"}
USER_PART_TOOL_NAMES = {
    "save_user_part",
    "rename_user_part",
    "delete_user_part",
    "make_singlet_part",
    "make_mirror_part",
}
REQUEST_TIMEOUT_S = 100.0  # shorter than the client's wait, so the client gets a clear answer
STATUS_MESSAGE_MS = 3000


class _Request:
    """One piece of work waiting for the GUI thread."""

    def __init__(self, action: Callable[[], object]) -> None:
        self.action = action
        self.finished = threading.Event()
        self.abandoned = False  # set if the caller gave up, so the GUI thread skips it
        self.result: object = None
        self.error: Exception | None = None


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
        self.tool_process = ToolProcess()  # starts its process when first used
        self.long_tool_process = ToolProcess()  # for OWN_WORKER_TOOL_NAMES alone
        self.server = LinkServer(
            self._handle_on_server_thread, endpoint_path, open_handler=self.open_from_browser
        )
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
        return self._wait_for_gui_thread(lambda: self._run_on_model(tool_name, arguments))

    def _run_in_background(self, tool_name: str, arguments: dict) -> object:
        """Run a slow analysis in the worker process, on the design as it is now."""
        # For the copy and the analysis; a tolerance analysis may take much longer.
        deadline = time.monotonic() + REQUEST_TIMEOUT_S + EXTRA_TIMEOUTS_S.get(tool_name, 0.0)
        design = cast(dict, self._wait_for_gui_thread(lambda: design_snapshot(self.window.model)))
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

    def _wait_for_gui_thread(self, action: Callable[[], object]) -> object:
        """Hand some work to the GUI thread and wait for its result."""
        request = _Request(action)
        self._request_received.emit(request)
        if not request.finished.wait(REQUEST_TIMEOUT_S):
            request.abandoned = True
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
        """Do one piece of work and hand the result, or the error, back."""
        if request.abandoned:
            return
        try:
            request.result = request.action()
        except Exception as error:  # reported to the agent; the window carries on
            request.error = error
        finally:
            request.finished.set()

    def _run_on_model(self, tool_name: str, arguments: dict) -> object:
        """Run one tool on the window's model and, if it edited the design, redraw."""
        tool_before = self.window.tools.tool  # the palette's
        result = getattr(self.tools, tool_name)(**arguments)
        if tool_name in EDITING_TOOL_NAMES:
            if tool_name in DESIGN_REPLACING_TOOL_NAMES:
                self.window.docked.frame_next_scene()  # the 3D camera was for the design before
            self.window.show_new_design()
            self.window.files.update_title()  # a save or load changes the title too
        if tool_name in USER_PART_TOOL_NAMES:  # the custom drawer may list them
            self.window.tools.custom_parts.parts_changed(tool_before)
        if tool_name in TOOL_NAMES:  # not for a script quietly copying the design
            self._show_tool_name(tool_name)
        return result

    def _show_background_started(self, tool_name: str) -> None:
        self.window.agent_activity.started(tool_name)

    def _show_background_finished(self, tool_name: str) -> None:
        self.window.agent_activity.finished(tool_name)
        self._show_tool_name(tool_name)

    def _show_tool_name(self, tool_name: str) -> None:
        self.window.statusBar().showMessage(f"{self.sender_name}: {tool_name}", STATUS_MESSAGE_MS)
