"""A safety net for the window's update path (#277).

A bench the optics cannot trace (a bug, or a state no rule refuses yet) used to make the
update slot raise inside Qt's event loop: the drawing froze and nothing said why (#268, #270).
``MainWindow.recompute_and_redraw`` now runs through ``run_guarded``, and
``raycrafter.gui.app.main`` installs ``install_excepthook`` for any other slot.

On an error: the traceback goes to the log (``raycrafter.gui``, so to the terminal), the last
drawing stays, and the status bar says what failed. For the update path that is "this design
cannot be traced or drawn", with the way back (Edit > Undo); for any other slot (a menu action,
a button) it only says that something went wrong, as the design may be fine. The window stays
usable: the next change tries again.

The slow path is many parts (the readouts, the plot in front of each pane), so each part runs
through ``run_part_guarded``: one that fails leaves the others to update (#517). However many
parts of one update fail, there is one message in the status bar (``collected_failures``), and
each different error is logged once. It speaks of the design only if the design's own redraw
failed.

Tests must still fail on a bug, so ``MainWindow.reraise_errors`` (False in the app) makes
these log and show the message but then re-raise (the first error, once every part has
run); the GUI tests' ``conftest`` sets it. The excepthook is installed only by ``main``, never by the tests.
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable, Iterator
from contextlib import contextmanager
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


def reason_in_words(error: BaseException) -> str:
    """The first line of the error's message, for the place where the result would be; its
    type if it has no message."""
    return str(error).splitlines()[0] if str(error) else type(error).__name__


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


def part_failure_message(error: BaseException) -> str:
    """The status-bar text when part of the slow path fails on a design that was drawn: only
    that part is out of date."""
    return (
        f"Some results could not be worked out ({error_summary(error)}). "
        "The details are in the log."
    )


@contextmanager
def collected_failures(window: MainWindow) -> Iterator[None]:
    """Report the parts that fail inside this block (``run_part_guarded``) together, at its end.

    Inside another such block it does nothing: the outer one reports. Re-raises the first error
    when ``window.reraise_errors`` is set (the tests).
    """
    if window.part_failures is not None:
        yield
        return
    failures: list[Exception] = []
    with keeping_failures(window, failures):
        yield
    report_together(window, failures)


@contextmanager
def keeping_failures(window: MainWindow, failures: list[Exception]) -> Iterator[None]:
    """Add the parts that fail inside this block to ``failures``, and report nothing: for an update
    done in several turns, which ends with ``report_together``."""
    window.part_failures = failures
    try:
        yield
    finally:
        window.part_failures = None


def report_together(window: MainWindow, failures: list[Exception]) -> None:
    """Log each different error once, with one message in the status bar for them all. Re-raises
    the first when ``window.reraise_errors`` is set (the tests)."""
    different = {error_summary(error): error for error in failures}
    message = failure_message if window.redraw_failed else part_failure_message
    for error in different.values():
        report_failure(window, error, message(failures[0]))
    if failures and window.reraise_errors:
        raise failures[0]


def run_part_guarded(window: MainWindow, update: Callable[[], object]) -> Exception | None:
    """Run one part of an update; if it raises, report it (see ``collected_failures``).

    Returns
    -------
    Exception or None
        What went wrong, so that the caller can say so where the result would be.
    """
    with collected_failures(window):
        try:
            update()
        except Exception as error:
            assert window.part_failures is not None  # set by collected_failures
            window.part_failures.append(error)
            return error
    return None


def run_guarded(window: MainWindow, update: Callable[[], None]) -> None:
    """Run the redraw of the design; if it raises, report it and keep the last drawing.

    Re-raises when ``window.reraise_errors`` is set (the tests).
    """
    window.redraw_failed = True  # until it has succeeded
    try:
        with collected_failures(window):
            update()
            window.redraw_failed = False
    except Exception as error:
        if not window.redraw_failed:  # a part failed, which is already reported
            raise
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
