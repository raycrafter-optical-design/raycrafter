"""The iPython prompt itself (#227): a console widget with a Python of its own behind it.

The commands run in a second Python process (an IPython kernel), not in the window's, so a long
loop leaves the window responsive, Ctrl+C can stop it and a crash does not take the design with
it. In that process ``rc`` is a ``raycrafter.Bench`` connected to the window through a link like
the agents' (``raycrafter.control.link``), so every edit shows in the window as it happens.

Importing this module loads qtconsole, which is slow: ``gui.ipython_mode`` does so only when
the prompt is first shown.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_API", "pyqt6")  # tells qtconsole (through qtpy) which Qt we use

import zmq  # noqa: E402
from jupyter_client.kernelspec import KernelSpec  # noqa: E402
from PyQt6.QtCore import QEvent, QObject, Qt  # noqa: E402
from PyQt6.QtGui import QFont, QFontDatabase  # noqa: E402
from qtconsole.manager import QtKernelManager  # noqa: E402
from qtconsole.rich_jupyter_widget import RichJupyterWidget  # noqa: E402

from raycrafter import palette  # noqa: E402
from raycrafter.gui.undo_keys import is_undo_or_redo  # noqa: E402

# Small, so that about 75 characters fit in a third of the window. A Mac's points are smaller.
FONT_SIZE_PT = 11 if sys.platform == "darwin" else 9
FIGURE_SIZE_INCHES = (4.4, 2.5)  # a matplotlib figure that fits the console without scrolling

BANNER = """\
rc is this window's bench (raycrafter.Bench); np and plt are imported.
The window follows every change rc makes. help(rc) lists what it can do.
Example:  rc.autofocus(); rc.psf().strehl
"""

STYLE_SHEET = f"""
QPlainTextEdit, QTextEdit {{
    background-color: {palette.PAPER}; color: {palette.TEXT};
    selection-background-color: {palette.ACCENT}; selection-color: {palette.PAPER};
}}
.in-prompt {{ color: {palette.ACCENT_DARK}; }}
.in-prompt-number {{ font-weight: bold; }}
.out-prompt {{ color: {palette.STOP}; }}
.out-prompt-number {{ font-weight: bold; }}
.error {{ color: {palette.GHOST_BLOCKED}; }}
"""


def startup_lines(endpoint_path: Path) -> list[str]:
    """What the prompt's Python runs before the first command."""
    return [
        "%matplotlib inline",
        "import numpy as np",
        "import matplotlib.pyplot as plt",
        f"plt.rcParams['figure.figsize'] = {FIGURE_SIZE_INCHES}",
        "from raycrafter import Bench",
        f"rc = Bench.connect({str(endpoint_path)!r})",
    ]


class _ThisPythonKernelManager(QtKernelManager):
    """Starts the kernel with the Python that runs RayCrafter, whatever kernels Jupyter has
    registered on this computer."""

    @property
    def kernel_spec(self) -> KernelSpec:
        return KernelSpec(
            argv=[sys.executable, "-m", "ipykernel_launcher", "-f", "{connection_file}"],
            display_name="RayCrafter",
            language="python",
            metadata={"supported_encryption": "curve"},  # ipykernel can encrypt the channels
        )


class _KeepTypingKeys(QObject):
    """Event filter that keeps the window's shortcuts off the keys typed at the prompt.

    Without it, Escape would act on the bench, and Cmd/Ctrl+Z would undo the design rather
    than the typing. Other Cmd/Ctrl shortcuts (Save, and the one that closes the prompt) are
    left to the window.
    """

    def eventFilter(self, watched, event) -> bool:
        """Claim a ShortcutOverride for the prompt if the key is one for typing."""
        if event.type() != QEvent.Type.ShortcutOverride:
            return False
        command_key = event.modifiers() & Qt.KeyboardModifier.ControlModifier
        if command_key and not is_undo_or_redo(event):
            return False
        event.accept()
        return True


class IPythonConsole(RichJupyterWidget):
    """An IPython prompt whose ``rc`` drives the window that serves ``endpoint_path``.

    Parameters
    ----------
    endpoint_path : Path
        The endpoint file of the window's link for this prompt.
    """

    def __init__(self, endpoint_path: Path) -> None:
        # Paging inside the widget and completion in a list under the line suit a narrow panel.
        super().__init__(gui_completion="droplist", paging="inside")
        self.banner = BANNER
        font = QFontDatabase.systemFont(QFontDatabase.SystemFont.FixedFont)
        self.font = QFont(font.family(), FONT_SIZE_PT)
        self.style_sheet = STYLE_SHEET
        self.syntax_style = "default"  # Pygments colours for a light background

        self._keep_typing_keys = _KeepTypingKeys(self)
        # qtconsole offers no public handle on its two text boxes.
        for text_box in (self._control, self._page_control):
            if text_box is not None:
                text_box.installEventFilter(self._keep_typing_keys)

        manager = _ThisPythonKernelManager()
        # Encrypt the channels to the kernel where jupyter_client and ZeroMQ can.
        if manager.has_trait("transport_encryption") and zmq.has("curve"):
            manager.transport_encryption = "auto"
        # As arguments, not typed commands, so a restarted kernel runs them again.
        manager.start_kernel(
            extra_arguments=[
                f"--IPKernelApp.exec_lines={line}" for line in startup_lines(endpoint_path)
            ]
        )
        client = manager.client()
        client.start_channels()  # before the widget is given the client, which needs them
        self.kernel_manager = manager
        self.kernel_client = client

    def focus_prompt(self) -> None:
        """Put the keyboard at the prompt."""
        self._control.setFocus()

    def shut_down(self) -> None:
        """Stop the kernel process. The widget is of no further use."""
        if self.kernel_client is None:
            return
        self.kernel_client.stop_channels()
        self.kernel_manager.shutdown_kernel(now=True)
        self.kernel_client = None
