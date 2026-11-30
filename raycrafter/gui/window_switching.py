"""Moving between RayCrafter's window and another program's, for the lessons' "Switch to
RayCrafter" and "Switch to lesson" buttons.

On a small screen the lesson's web page and RayCrafter cannot both be in view. So when the
page asks something of the window, the program in front (the web browser) is noted
(``frontmost_other_program``), and "Switch to lesson" brings that program forward again
(``switch_to_program``). Going the other way, ``bring_to_front`` raises RayCrafter.

Noting and switching to another program is done for macOS and Windows only; elsewhere the
caller opens the page's address instead. Tested by hand on macOS; the Windows calls have not
been tried on a Windows machine.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import sys

from PyQt6.QtGui import QGuiApplication
from PyQt6.QtWidgets import QWidget


def bring_to_front(window: QWidget) -> None:
    """Show ``window`` in front of other programs' windows and give it the keyboard.

    Windows may only flash the taskbar button instead, as it does not let a program in the
    background take the front.
    """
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
        user32 = ctypes.windll.user32
        handle = user32.GetForegroundWindow()
        process_id = ctypes.c_ulong()
        user32.GetWindowThreadProcessId(handle, ctypes.byref(process_id))
        return handle if handle and process_id.value != os.getpid() else None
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
        user32 = ctypes.windll.user32
        if not user32.IsWindow(program):
            return False
        if user32.IsIconic(program):  # minimised
            user32.ShowWindow(program, 9)  # SW_RESTORE
        return bool(user32.SetForegroundWindow(program))
    return False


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
