"""Analyse > iPython console (#227): an iPython prompt to the right of the side view.

``IPythonMode`` holds the menu item and the top row of the window, which is the side view
alone, or the side view and the prompt, and any panel shown beside the view (the aberrations
panel, ``add_beside_view``). While the prompt is shown the side view fits its z axis closely to
the design, so that it shrinks no more than it must; hiding the prompt puts back the view as it
was. A panel beside the view leaves its axis alone: there must be room to place lenses.

The prompt is ``gui.ipython_console.IPythonConsole``, made when first shown and then kept, so
that its variables survive being hidden. It reaches the window through a link of its own, in a
private folder: it works with ``--no-agent-link`` too, and always drives this window, even with
several open.
"""

from __future__ import annotations

import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from PyQt6.QtGui import QAction, QKeySequence
from PyQt6.QtWidgets import QHBoxLayout, QMenu, QSizePolicy, QWidget

from raycrafter.gui.agent_link import AgentLink

if TYPE_CHECKING:
    from raycrafter.gui.ipython_console import IPythonConsole
    from raycrafter.gui.main_window import MainWindow

IPYTHON_KEY = "Ctrl+Shift+I"  # Cmd+Shift+I on a Mac
# How the top row is shared while the prompt is shown, in percent.
VIEW_SHARE, PROMPT_SHARE = 65, 35


class IPythonMode:
    """Shows or hides the iPython prompt beside the side view.

    Parameters
    ----------
    window : MainWindow
        The window whose design the prompt drives; ``row`` goes where the side view was.
    view : QWidget
        What fills the top row: the side view (or the folded one in its place).
    """

    def __init__(self, window: MainWindow, view: QWidget) -> None:
        self.window = window
        self.row = QWidget()
        self.layout = QHBoxLayout(self.row)
        self.layout.setContentsMargins(0, 0, 0, 0)
        self.layout.addWidget(view, stretch=VIEW_SHARE)
        self.console: IPythonConsole | None = None  # made on first use, then kept
        self.link: AgentLink | None = None
        self.link_folder: str | None = None
        self.action: QAction | None = None
        self.beside_view: list[QWidget] = []  # panels between the view and the prompt

    def add_beside_view(self, panel: QWidget) -> None:
        """Put a panel at the right of the side view (left of the prompt), at its own width;
        the view shrinks while it is shown."""
        self.layout.insertWidget(1 + len(self.beside_view), panel)
        self.beside_view.append(panel)

    def add_menu_action(self, menu: QMenu) -> QAction:
        """Add the checkable item to a menu (Analyse) and return it."""
        self.action = menu.addAction("iPython console")
        self.action.setCheckable(True)
        self.action.setShortcut(QKeySequence(IPYTHON_KEY))
        self.action.setToolTip(
            "A Python prompt beside the side view, in which rc is this window's bench"
        )
        self.action.toggled.connect(self._show)
        return self.action

    def is_shown(self) -> bool:
        """True while the prompt is shown."""
        return self.console is not None and not self.console.isHidden()

    def stop(self) -> None:
        """Stop the prompt's Python and its link, e.g. as the window closes."""
        if self.action is not None:
            self.action.setChecked(False)
        if self.console is not None:
            self.console.shut_down()
            self.layout.removeWidget(self.console)
            self.console.deleteLater()
            self.console = None
        if self.link is not None:
            self.link.stop()
            self.link = None
        if self.link_folder is not None:
            shutil.rmtree(self.link_folder, ignore_errors=True)
            self.link_folder = None

    def _show(self, shown: bool) -> None:
        """Show the prompt (starting it the first time) or hide it."""
        if shown and self.console is None:
            try:
                self._start()
            except Exception as error:  # a broken installation, or no process to be had
                self.stop()
                self.window.statusBar().showMessage(
                    f"Could not start iPython: {type(error).__name__} {error}", 10000
                )
                return
        if self.console is None:
            return
        self.console.setVisible(shown)
        self.window.side_view.set_fit_closely(shown)
        if shown:
            self.console.focus_prompt()
        else:
            self.window.side_view.setFocus()

    def _start(self) -> None:
        """Make the link and the console, and add the console to the top row."""
        # Imported on first use: loading qtconsole would slow every start-up.
        from raycrafter.gui.ipython_console import IPythonConsole

        self.link_folder = tempfile.mkdtemp(prefix="raycrafter_ipython_")
        endpoint_path = Path(self.link_folder) / "link.json"
        self.link = AgentLink(self.window, endpoint_path, sender="iPython")
        self.link.start()
        self.console = IPythonConsole(endpoint_path)
        # Its preferred width must not decide the shares of the row.
        self.console.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self.layout.addWidget(self.console, stretch=PROMPT_SHARE)
