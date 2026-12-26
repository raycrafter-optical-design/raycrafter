"""Bringing RayCrafter to the front on Windows (#113), with Windows' calls replaced by a fake, so
that this runs on every system."""

from __future__ import annotations

import os

import pytest

from raycrafter.gui import window_switching

OURS, BROWSER, OUR_DIALOG = (
    0x1_0000_0001,
    0x1_0000_0002,
    0x1_0000_0003,
)  # wider than 32 bits, as a handle can be
OUR_THREAD, BROWSER_THREAD = 11, 22


class FakeWindows:
    """Windows with RayCrafter's window behind the browser's. It lets a program take the front
    only while its thread shares the input of the one in front, as the real one does."""

    def __init__(self, in_front=BROWSER, answers=True, fails_at=None, obeys=True):
        self.in_front, self.answers, self.fails_at, self.obeys = in_front, answers, fails_at, obeys
        self.joined, self.minimised, self.calls = False, False, []

    def _note(self, name):
        self.calls.append(name)
        if name == self.fails_at:
            raise OSError(name)

    def GetForegroundWindow(self):
        return self.in_front

    def GetWindowThreadProcessId(self, handle, process_id):
        if process_id is not None:
            process_id._obj.value = os.getpid() + (handle == BROWSER)
        return BROWSER_THREAD if handle == BROWSER else OUR_THREAD

    def GetLastActivePopup(self, handle):
        assert handle == OURS
        return OUR_DIALOG

    def SendMessageTimeoutW(self, handle, message, _w, _l, _flags, limit_ms, _answer):
        assert handle == self.in_front and message == window_switching.WM_NULL and limit_ms <= 500
        self._note("ask")
        return int(self.answers)

    def AttachThreadInput(self, ours, theirs, join):
        assert (ours, theirs) == (OUR_THREAD, BROWSER_THREAD)
        self.joined = join
        self._note("join" if join else "let go")
        return 1

    def BringWindowToTop(self, handle):
        self._note("top")
        return 1

    def SetForegroundWindow(self, handle):
        if self.joined and self.obeys:
            self.in_front = handle
        self._note("front")
        return int(self.in_front == handle)

    def SetActiveWindow(self, _handle):
        self._note("active")

    def IsIconic(self, _handle):
        return self.minimised

    def ShowWindow(self, _handle, command):
        assert command == window_switching.SW_RESTORE
        self.minimised = False
        self._note("restore")


class FakeWindow:
    """What ``bring_to_front`` uses of a ``QWidget``."""

    def __init__(self, handle=OURS, minimised=False):
        self.handle, self.minimised, self.calls = handle, minimised, []

    def winId(self):
        return self.handle

    def isMinimized(self):
        return self.minimised

    def showNormal(self):
        self.calls.append("showNormal")

    def raise_(self):
        self.calls.append("raise")

    def activateWindow(self):
        self.calls.append("activate")


@pytest.fixture
def on_windows(monkeypatch):
    """Make the module think it runs on Windows; return a function that sets the fake Windows,
    and the list of windows whose taskbar button was made to flash."""
    flashed = []
    monkeypatch.setattr(window_switching.sys, "platform", "win32")
    monkeypatch.setattr(window_switching.QGuiApplication, "platformName", lambda: "windows")
    monkeypatch.setattr(window_switching.QApplication, "activeModalWidget", lambda: None)
    monkeypatch.setattr(window_switching.QApplication, "alert", flashed.append)

    def use(fake):
        monkeypatch.setattr(window_switching, "_windows_calls", lambda: fake)
        return fake

    return use, flashed


def test_the_window_comes_forward_while_the_browsers_input_is_shared(on_windows):
    use, flashed = on_windows
    windows = use(FakeWindows())
    window_switching.bring_to_front(FakeWindow())
    assert windows.calls == ["ask", "join", "top", "front", "active", "let go"]
    assert windows.in_front == OURS and not windows.joined and flashed == []


@pytest.mark.parametrize("fails_at", ["top", "front", "active"])
def test_the_browsers_input_is_let_go_after_an_error_which_the_user_does_not_see(
    on_windows, fails_at
):
    use, flashed = on_windows
    windows = use(FakeWindows(fails_at=fails_at))
    window = FakeWindow()
    window_switching.bring_to_front(window)
    assert windows.calls[-1] == "let go" and not windows.joined and flashed == [window]


def test_the_taskbar_button_flashes_if_windows_refuses(on_windows):
    use, flashed = on_windows
    use(FakeWindows(obeys=False))
    window = FakeWindow()
    window_switching.bring_to_front(window)
    assert flashed == [window]


def test_a_browser_that_hangs_is_not_joined(on_windows):
    use, flashed = on_windows
    windows = use(FakeWindows(answers=False))
    window = FakeWindow()
    window_switching.bring_to_front(window)
    assert windows.calls == ["ask", "top", "front", "active"] and flashed == [window]


def test_nothing_is_done_if_raycrafter_is_in_front_already(on_windows):
    use, flashed = on_windows
    windows = use(FakeWindows(in_front=OURS))
    window_switching.bring_to_front(FakeWindow())
    assert windows.calls == [] and flashed == []


def test_with_no_window_in_front_nothing_is_joined(on_windows):
    use, _ = on_windows
    windows = use(FakeWindows(in_front=None))
    window_switching.bring_to_front(FakeWindow())
    assert windows.calls == ["top", "front", "active"]


def test_a_minimised_window_is_restored_as_it_was_before(on_windows):
    use, _ = on_windows
    windows = use(FakeWindows())
    windows.minimised = True
    window = FakeWindow(minimised=True)
    window_switching.bring_to_front(window)
    assert windows.calls[0] == "restore" and windows.in_front == OURS
    assert window.calls == []  # not showNormal, which would undo "maximised"


def test_an_open_dialog_comes_forward_instead_of_the_window_it_blocks(on_windows, monkeypatch):
    use, flashed = on_windows
    windows = use(FakeWindows())
    monkeypatch.setattr(window_switching.QApplication, "activeModalWidget", FakeWindow)
    window_switching.bring_to_front(FakeWindow())
    assert windows.in_front == OUR_DIALOG and flashed == []


@pytest.mark.parametrize("platform", ["darwin", "linux"])
def test_other_systems_are_asked_through_qt_as_before(on_windows, monkeypatch, platform):
    _, flashed = on_windows
    monkeypatch.setattr(window_switching.sys, "platform", platform)
    monkeypatch.setattr(window_switching, "_windows_calls", lambda: pytest.fail("not Windows"))
    shown, minimised = FakeWindow(), FakeWindow(minimised=True)
    window_switching.bring_to_front(shown)
    window_switching.bring_to_front(minimised)
    assert shown.calls == ["raise", "activate"]
    assert minimised.calls == ["showNormal", "raise", "activate"] and flashed == []


@pytest.mark.skipif(os.name != "nt", reason="calls Windows itself")
def test_the_real_calls_take_a_window_handle_of_64_bits():
    calls = window_switching._windows_calls()
    assert not calls.IsWindow(0x7FFF_FFFF_FFFF)  # no OverflowError, and no such window
    assert calls.GetWindowThreadProcessId.argtypes is not None
