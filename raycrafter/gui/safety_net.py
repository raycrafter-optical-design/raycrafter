"""A safety net for the window's update path (#277).

A bench the optics cannot trace (a bug, or a state no rule refuses yet) used to make the
update slot raise inside Qt's event loop: the drawing froze and nothing said why (#268, #270).
``MainWindow.recompute_and_redraw`` and ``update_slow_plots`` now run through ``run_guarded``,
and ``raycrafter.gui.app.main`` installs ``install_excepthook`` for any other slot.

On an error: the traceback goes to the log (``raycrafter.gui``, so to the terminal), the last
drawing stays, and the status bar says the bench cannot be drawn, with a way back (undo).
The window stays usable: the next change tries again.

Tests must still fail on a bug, so ``MainWindow.reraise_errors`` (False in the app) makes
``run_guarded`` log and show the message but then re-raise; the GUI tests' ``conftest`` sets it.
The excepthook is installed only by ``main``, never by the tests.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from types import TracebackType
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from raycrafter.gui.main_window import MainWindow

logger = logging.getLogger("raycrafter.gui")

ERROR_MESSAGE_MS = 15000


def failure_message(error: BaseException) -> str:
    """The status-bar text for an error: short, with the way back."""
    detail = str(error).splitlines()[0] if str(error) else ""
    reason = f"{type(error).__name__}: {detail}" if detail else type(error).__name__
    return f"This design cannot be traced or drawn ({reason}). Undo (Ctrl+Z) to go back."


def report_failure(window: MainWindow, error: BaseException) -> None:
    """Log the traceback and tell the user in the status bar."""
    logger.error(
        "The window could not update its drawing",
        exc_info=(type(error), error, error.__traceback__),
    )
    window.statusBar().showMessage(failure_message(error), ERROR_MESSAGE_MS)


def run_guarded(window: MainWindow, update: Callable[[], None]) -> None:
    """Run ``update``; if it raises, report it and keep the last drawing.

    Re-raises when ``window.reraise_errors`` is set (the tests).
    """
    try:
        update()
    except Exception as error:
        report_failure(window, error)
        if window.reraise_errors:
            raise


def install_excepthook(window: MainWindow) -> None:
    """Route an exception that escapes any slot to the log and the status bar, not the void.

    PyQt calls ``sys.excepthook`` for an exception in a slot; without one Qt aborts or the
    error vanishes. The previous hook still runs, so the terminal keeps its usual output.
    """
    previous = sys.excepthook

    def hook(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        if issubclass(kind, Exception):
            error.__traceback__ = trace
            report_failure(window, error)
        else:
            previous(kind, error, trace)

    sys.excepthook = hook
