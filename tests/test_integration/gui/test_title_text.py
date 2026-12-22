"""macOS's own title text stays hidden: it would be drawn over the context bar."""

import os
import subprocess
import sys

import pytest

# Run in a process of its own on the real macOS platform, since the other tests draw off-screen.
# The window is fully transparent, so nothing is seen.
SCRIPT = """
import ctypes, ctypes.util, sys
from PyQt6.QtCore import QSettings
from PyQt6.QtWidgets import QApplication
app = QApplication([])
from raycrafter.gui import analysis_modes
from raycrafter.gui.docked_views import DockedView
from raycrafter.gui.main_window import MainWindow

analysis_modes.window_settings = lambda: QSettings(sys.argv[1], QSettings.Format.IniFormat)

objc = ctypes.cdll.LoadLibrary(ctypes.util.find_library("objc"))
objc.sel_registerName.restype = ctypes.c_void_p
objc.sel_registerName.argtypes = [ctypes.c_char_p]
address = ctypes.cast(objc.objc_msgSend, ctypes.c_void_p).value
send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(address)

def check(after):
    for _ in range(20):
        app.processEvents()
    native = send(int(window.winId()), objc.sel_registerName(b"window"))
    assert send(native, objc.sel_registerName(b"titleVisibility")) == 1, "title shown " + after

window = MainWindow()
window.setWindowOpacity(0)
window.show()
check("on first show")
window.setWindowTitle("another name[*]")
check("after a new title")
window.docked.show_view(DockedView.VIEW_3D)  # Qt makes a new native window here
check("after the 3D view opened")
"""


@pytest.mark.skipif(sys.platform != "darwin", reason="only macOS puts the bar in the title bar")
def test_the_system_title_stays_hidden(tmp_path):
    # A settings file of its own, so that the view chosen here is not remembered in the user's
    # settings (macOS keeps those by user, whatever HOME says).
    settings_path = str(tmp_path / "window_settings.ini")
    environment = {**os.environ, "QT_QPA_PLATFORM": "cocoa"}
    done = subprocess.run(
        [sys.executable, "-c", SCRIPT, settings_path],
        env=environment,
        capture_output=True,
        text=True,
        timeout=120,
    )
    assert "docked" in (tmp_path / "window_settings.ini").read_text()  # it used its own
    assert done.returncode == 0, done.stderr[-2000:]
