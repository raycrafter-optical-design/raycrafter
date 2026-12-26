"""Moving between RayCrafter's window and another program's, for the lessons' "Switch to
RayCrafter" and "Switch to lesson" buttons.

On a small screen the lesson's web page and RayCrafter cannot both be in view. So when the
page asks something of the window, the program in front (the web browser) is noted
(``frontmost_other_program``), and "Switch to lesson" brings that program forward again
(``switch_to_program``). Going the other way, ``bring_to_front`` raises RayCrafter.

Noting and switching to another program is done for macOS and Windows only; elsewhere the
caller opens the page's address instead. Tried on macOS, and on Windows 11 with Chrome (#113).
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import sys
from typing import Any

from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QApplication, QWidget

# Windows' own numbers (winuser.h)
SW_RESTORE = 9  # show a minimised window as it was before, maximised or not
WM_NULL = 0  # a message that asks nothing
SMTO_BLOCK_ABORT_IF_HUNG = 0x0001 | 0x0002
ANSWER_WITHIN_MS = 200  # how long the window in front may take to answer; RayCrafter waits for it


def bring_to_front(window: QWidget) -> None:
    """Show ``window`` in front of other programs' windows and give it the keyboard.

    Windows does not let a program in the background take the front just by asking, so there it
    is done in steps of its own (``_take_the_front``). If Windows still refuses, the taskbar
    button flashes.
    """
    if sys.platform == "win32" and QGuiApplication.platformName() == "windows":
        if not _bring_to_front_on_windows(window):
            QApplication.alert(window)
        return
    if window.isMinimized():
        window.showNormal()
    window.raise_()
    window.activateWindow()


def frontmost_other_program() -> str | int | None:
    """What is in front, if it is not RayCrafter: an application's bundle identifier on
    macOS, a window handle on Windows. None if it cannot be told (e.g. on Linux)."""
    if sys.platform == "darwin" and QGuiApplication.platformName() == "cocoa":
        return _mac_frontmost_bundle_identifier()
    if sys.platform == "win32":
        user32 = _windows_calls()
        handle = user32.GetForegroundWindow()
        return handle if handle and not _is_ours(user32, handle) else None
    return None


def switch_to_program(program: str | int) -> bool:
    """Bring what ``frontmost_other_program`` returned to the front again; False if that
    was not possible (e.g. it has since quit)."""
    if sys.platform == "darwin" and isinstance(program, str):
        # "open -b" brings a running application forward without opening anything in it.
        try:
            finished = subprocess.run(["open", "-b", program], capture_output=True, timeout=5)
        except (OSError, subprocess.TimeoutExpired):  # an unhandled error would end the app
            return False
        return finished.returncode == 0
    if sys.platform == "win32" and isinstance(program, int):
        user32 = _windows_calls()
        if not user32.IsWindow(program):
            return False
        if user32.IsIconic(program):  # minimised
            user32.ShowWindow(program, SW_RESTORE)
        return bool(user32.SetForegroundWindow(program))
    return False


def _windows_calls() -> Any:
    """Windows' ``user32`` library with the types of the calls used here.

    A window handle is as wide as a pointer; ctypes would otherwise cut it to 32 bits.
    """
    from ctypes import wintypes

    user32 = ctypes.WinDLL("user32")  # type: ignore[attr-defined]
    handle, number, yes_or_no = wintypes.HWND, wintypes.DWORD, wintypes.BOOL
    types: dict[str, tuple[Any, list[Any]]] = {
        "GetForegroundWindow": (handle, []),
        "GetWindowThreadProcessId": (number, [handle, ctypes.POINTER(number)]),
        "GetLastActivePopup": (handle, [handle]),
        "IsWindow": (yes_or_no, [handle]),
        "IsIconic": (yes_or_no, [handle]),
        "ShowWindow": (yes_or_no, [handle, ctypes.c_int]),
        "AttachThreadInput": (yes_or_no, [number, number, yes_or_no]),
        "BringWindowToTop": (yes_or_no, [handle]),
        "SetForegroundWindow": (yes_or_no, [handle]),
        "SetActiveWindow": (handle, [handle]),
        "SendMessageTimeoutW": (
            ctypes.c_ssize_t,
            [handle, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM, wintypes.UINT, wintypes.UINT]
            + [ctypes.POINTER(ctypes.c_size_t)],
        ),
    }
    for name, (result_type, argument_types) in types.items():
        call = getattr(user32, name)
        call.restype, call.argtypes = result_type, argument_types
    return user32


def _is_ours(user32: Any, handle: int) -> bool:
    """Whether a window on Windows belongs to this process."""
    process_id = ctypes.c_ulong()
    user32.GetWindowThreadProcessId(handle, ctypes.byref(process_id))
    return process_id.value == os.getpid()


def _bring_to_front_on_windows(window: QWidget) -> bool:
    """Bring ``window``, or the dialog that is open over it, to the front on Windows; False if
    it is not there afterwards. An error of Windows' never reaches the user."""
    try:
        user32 = _windows_calls()
        main_handle = int(window.winId())
        if user32.IsIconic(main_handle):
            # Not ``showNormal``, which would make a maximised window small. Its dialogs come
            # back with it.
            user32.ShowWindow(main_handle, SW_RESTORE)
        handle = main_handle
        if QApplication.activeModalWidget() is not None:
            # Asked of Windows, as its own Open and Save boxes are no windows of Qt's.
            handle = user32.GetLastActivePopup(main_handle) or main_handle
        return _take_the_front(user32, handle)
    except (OSError, AttributeError):
        return False


def _take_the_front(user32: Any, handle: int) -> bool:
    """Make ``handle`` the window in front, as Qt's own ``AlwaysActivateWindow`` does (which
    PyQt does not offer), and return whether a window of ours is in front afterwards.

    Windows obeys ``SetForegroundWindow`` only from the program that has the user's input. So
    this thread shares the input of the window in front (``AttachThreadInput``) while it asks,
    and always lets go again. A window that hangs would hang RayCrafter with it, so one that
    does not answer is not joined.
    """
    in_front = user32.GetForegroundWindow()
    if in_front and in_front == handle:
        return True
    our_thread = user32.GetWindowThreadProcessId(handle, None)
    their_thread = user32.GetWindowThreadProcessId(in_front, None) if in_front else 0
    joined = False
    try:
        if their_thread and their_thread != our_thread and _answers(user32, in_front):
            joined = bool(user32.AttachThreadInput(our_thread, their_thread, True))
        user32.BringWindowToTop(handle)
        user32.SetForegroundWindow(handle)
        user32.SetActiveWindow(handle)
    finally:
        if joined:
            user32.AttachThreadInput(our_thread, their_thread, False)
    in_front = user32.GetForegroundWindow()
    return bool(in_front) and _is_ours(user32, in_front)


def _answers(user32: Any, handle: int) -> bool:
    """Whether the program of a window answers within ``ANSWER_WITHIN_MS``."""
    answer = ctypes.c_size_t()
    return bool(
        user32.SendMessageTimeoutW(
            handle, WM_NULL, 0, 0, SMTO_BLOCK_ABORT_IF_HUNG, ANSWER_WITHIN_MS, ctypes.byref(answer)
        )
    )


def _mac_frontmost_bundle_identifier() -> str | None:
    """The bundle identifier of the macOS application in front, unless it is this process.

    Asked of ``NSWorkspace`` through the Objective-C runtime, as Qt offers no such call.
    ``objc_msgSend`` is called through prototypes of the exact types of each message: on
    Apple silicon a call with the wrong prototype passes its arguments wrongly.
    """
    library_path = ctypes.util.find_library("objc")
    if library_path is None:
        return None
    objc = ctypes.cdll.LoadLibrary(library_path)
    objc.objc_getClass.restype = ctypes.c_void_p
    objc.objc_getClass.argtypes = [ctypes.c_char_p]
    objc.sel_registerName.restype = ctypes.c_void_p
    objc.sel_registerName.argtypes = [ctypes.c_char_p]
    address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
    if address is None:
        return None

    def send(result_type, receiver, message: bytes):
        prototype = ctypes.CFUNCTYPE(result_type, ctypes.c_void_p, ctypes.c_void_p)
        return prototype(address)(receiver, objc.sel_registerName(message))

    workspace_class = objc.objc_getClass(b"NSWorkspace")
    if not workspace_class:
        return None
    workspace = send(ctypes.c_void_p, workspace_class, b"sharedWorkspace")
    application = send(ctypes.c_void_p, workspace, b"frontmostApplication")
    if not application or send(ctypes.c_int, application, b"processIdentifier") == os.getpid():
        return None
    identifier = send(ctypes.c_void_p, application, b"bundleIdentifier")
    if not identifier:
        return None
    return send(ctypes.c_char_p, identifier, b"UTF8String").decode("utf-8")
