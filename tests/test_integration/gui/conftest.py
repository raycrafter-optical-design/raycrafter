"""Fixtures for the GUI tests: build windows off screen and drive them from code."""

import gc
import os
import sys
from pathlib import Path

import pytest

if sys.platform == "darwin":
    # Qt's pretend screen is 800 px wide, so windows open too narrow for the Mac's context bar,
    # which has larger text and room for the window buttons, and its last controls are hidden.
    # On Linux the bar fits, and GitHub's tests set the plain "offscreen" themselves.
    screen_file = Path(__file__).with_name("offscreen_screen.json")
    os.environ.setdefault("QT_QPA_PLATFORM", f"offscreen:configfile={screen_file}")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
if sys.platform == "win32":
    # Off screen, Qt does not ask Windows for its fonts. Without any, all text is measured wrong.
    windows_folder = os.environ.get("SystemRoot", r"C:\Windows")
    os.environ.setdefault("QT_QPA_FONTDIR", os.path.join(windows_folder, "Fonts"))

from PyQt6.QtCore import QSettings, Qt  # noqa: E402
from PyQt6.QtGui import QGuiApplication, QWindow  # noqa: E402
from PyQt6.QtTest import QTest  # noqa: E402
from PyQt6.QtWidgets import QApplication, QMessageBox  # noqa: E402

from raycrafter.gui import (  # noqa: E402
    analysis_modes,
    file_actions,
    main_window,
    recent_files,
    redraw_budget,
)
from raycrafter.gui.main_window import MainWindow  # noqa: E402


@pytest.fixture(scope="module")
def application():
    """One QApplication for all GUI tests (Qt allows only one per process)."""
    return QApplication.instance() or QApplication([])


@pytest.fixture(autouse=True)
def release_held_modifiers():
    """Let no test leave Shift, Ctrl or Alt held for the next one (#251).

    ``QTest.keyClick(widget, key, modifiers)`` leaves the modifiers in the application's
    keyboard state, which a widget-level release does not clear. A later test then sees them:
    ``QTreeWidget.setCurrentItem`` extends the selection when Shift is held, so the bench
    viewer test found two rows selected and its Delete did nothing, but only in a run where
    a test using Shift (the redo keys) came before it. A release sent to a window clears them.
    """
    yield
    if QGuiApplication.keyboardModifiers() != Qt.KeyboardModifier.NoModifier:
        QTest.keyRelease(QWindow(), Qt.Key.Key_Shift)


@pytest.fixture(autouse=True)
def redraws_are_never_too_slow(monkeypatch):
    """Measure every spot in the redraw itself, however busy the machine (``redraw_budget``)."""
    monkeypatch.setattr(redraw_budget, "BUDGET_MS", 1e9)


@pytest.fixture(autouse=True)
def errors_fail_tests(monkeypatch):
    """The window's safety net re-raises, so a bug in the update path fails the test (#277)."""
    monkeypatch.setattr(MainWindow, "reraise_errors", True)


@pytest.fixture(autouse=True)
def simulated_drags_are_held(monkeypatch):
    """Count a mouse button as down: a test simulates a drag by setting what is held, with no
    real button, and the window would take that for a drag whose release was lost (#519).
    Returns the real check, for tests of a lost release."""
    real_check = main_window.mouse_button_is_down
    monkeypatch.setattr(main_window, "mouse_button_is_down", lambda: True)
    return real_check


@pytest.fixture(autouse=True)
def private_recent_files(monkeypatch, tmp_path):
    """Keep each test's File > Open Recent list to itself, and out of the user's own."""
    list_path = tmp_path / "recent_files.json"
    monkeypatch.setenv(recent_files.RECENT_FILES_VARIABLE, str(list_path))
    return list_path


@pytest.fixture(autouse=True)
def private_window_settings(monkeypatch, tmp_path):
    """Keep each test's window settings (the analysis mode, #345) to itself, out of the user's
    own: every window of a test starts as after a fresh install, in Summary. Returns the
    settings' file."""
    settings_path = tmp_path / "window_settings.ini"
    monkeypatch.setattr(
        analysis_modes,
        "window_settings",
        lambda: QSettings(str(settings_path), QSettings.Format.IniFormat),
    )
    return settings_path


@pytest.fixture(autouse=True)
def discard_unsaved_changes(monkeypatch):
    """Answer "Discard" to "Save your changes?", which would otherwise block a headless test.

    Closing a window with unsaved changes asks this, and most tests change the bench.
    Returns the list of questions asked, for tests that check one was.
    """
    questions = []

    def answer(_parent, text):
        questions.append(text)
        return QMessageBox.StandardButton.Discard

    monkeypatch.setattr(file_actions, "_ask_to_save", answer)
    monkeypatch.setattr(
        QMessageBox, "question", lambda parent, title, text, *args: answer(parent, text)
    )
    return questions


@pytest.fixture(autouse=True)
def modal_messages(monkeypatch):
    """Record the window's notices instead of showing them, as each would block a headless test.

    ``QMessageBox.information``, ``warning`` and ``critical`` open a modal box and wait for a
    click that never comes off screen, so the whole run would hang. Exporting the default design
    to ZMX, for one, says "Exported with parts left out". A test that checks a notice patches it
    itself, or reads this list of (title, text).
    """
    shown = []

    def record(_parent, title, text, *_args, **_kwargs):
        shown.append((title, text))
        return QMessageBox.StandardButton.Ok

    for name in ("information", "warning", "critical"):
        monkeypatch.setattr(QMessageBox, name, record)
    return shown


# Every window a test opens, held until the test process ends.
OPENED_WINDOWS: list[MainWindow] = []


@pytest.fixture(scope="session", autouse=True)
def keep_windows_alive():
    """Stop Python's garbage collector destroying the windows of finished tests.

    It would do so at an arbitrary moment, often while Qt still had events queued for a
    window's plots, and the whole test process then crashed with a segmentation fault.
    Deleting the windows after each test crashed too, inside the destructors of their plots.
    The application has one window, which lives until it exits, so neither happens there.
    """
    original_init = MainWindow.__init__

    def init_and_keep(window, *args, **kwargs):
        original_init(window, *args, **kwargs)
        OPENED_WINDOWS.append(window)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(MainWindow, "__init__", init_and_keep)
        yield


@pytest.fixture(scope="module", autouse=True)
def free_what_tests_leave():
    """Free what a file's tests leave behind, once they are done.

    Objects that refer to each other, with their rays and pictures, are freed only when Python looks
    through all objects. The more there are, the less often it does, and ``OPENED_WINDOWS`` makes them
    many: a process then grew to 13 GB, and GitHub's machines stopped without a word.
    """
    yield
    gc.collect()
