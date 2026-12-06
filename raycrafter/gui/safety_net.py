"""A safety net for the window's update path (#277).

A bench the optics cannot trace (a bug, or a state no rule refuses yet) used to make the
update slot raise inside Qt's event loop: the drawing froze and nothing said why (#268, #270).
``MainWindow.recompute_and_redraw`` and ``update_slow_plots`` now run through ``run_guarded``,
and ``raycrafter.gui.app.main`` installs ``install_excepthook`` for any other slot.

On an error: the traceback goes to the log (``raycrafter.gui``, so to the terminal), the last
drawing stays, and the status bar says what failed. For the update path that is "this design
cannot be traced or drawn", with the way back (Edit > Undo); for any other slot (a menu action,
a button) it only says that something went wrong, as the design may be fine. The window stays
usable: the next change tries again.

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


def error_summary(error: BaseException) -> str:
    """The error's type and the first line of its message, e.g. "ValueError: no rays"."""
    detail = str(error).splitlines()[0] if str(error) else ""
    return f"{type(error).__name__}: {detail}" if detail else type(error).__name__


def failure_message(error: BaseException) -> str:
    """The status-bar text for an error in the update path: short, with the way back."""
    return (
        f"This design cannot be traced or drawn ({error_summary(error)}). Edit > Undo to go back."
    )


def slot_failure_message(error: BaseException) -> str:
    """The status-bar text for an error in any other slot (a menu action, a button): it says
    nothing about the design, which may be fine."""
    return f"Something went wrong ({error_summary(error)}). The details are in the log."


def report_failure(window: MainWindow, error: BaseException, message: str) -> None:
    """Log the traceback and show ``message`` in the status bar."""
    logger.error("RayCrafter hit an error", exc_info=(type(error), error, error.__traceback__))
    window.statusBar().showMessage(message, ERROR_MESSAGE_MS)


def run_guarded(window: MainWindow, update: Callable[[], None]) -> None:
    """Run ``update``; if it raises, report it and keep the last drawing.

    Re-raises when ``window.reraise_errors`` is set (the tests).
    """
    try:
        update()
    except Exception as error:
        report_failure(window, error, failure_message(error))
        if window.reraise_errors:
            raise


def install_excepthook(window: MainWindow) -> None:
    """Route an exception that escapes any slot to the log and the status bar, not the void.

    PyQt calls ``sys.excepthook`` for an exception in a slot; with Python's own hook PyQt
    aborts the program. An ``Exception`` is logged (with its traceback, so the terminal still
    shows it) instead of being passed to the previous hook, which would print it a second time.
    Anything else (``KeyboardInterrupt``, ``SystemExit``), or an error once the window is gone,
    goes to the previous hook.
    """
    previous = sys.excepthook

    def hook(kind: type[BaseException], error: BaseException, trace: TracebackType | None) -> None:
        if not issubclass(kind, Exception):
            previous(kind, error, trace)
            return
        error.__traceback__ = trace
        try:
            report_failure(window, error, slot_failure_message(error))
        except RuntimeError:  # the window's C++ object has been deleted (closing down)
            previous(kind, error, trace)

    sys.excepthook = hook
