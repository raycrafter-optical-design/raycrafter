"""Start the RayCrafter GUI. Installed as the ``raycrafter`` command."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:  # Qt is imported only once the user has been told it is being loaded
    from PyQt6.QtCore import QRect
    from PyQt6.QtWidgets import QWidget

TITLE_BAR_ALLOWANCE_PX = 30  # the window's own title bar, above the size it is given


def resize_within_screen(window: QWidget, width_px: int, height_px: int) -> None:
    """Give a window that is not shown yet this size, or as much of it as its screen has."""
    screen = window.screen()
    if screen is not None:
        room = screen.availableGeometry()
        width_px = min(width_px, room.width())
        height_px = min(height_px, room.height() - TITLE_BAR_ALLOWANCE_PX)
    window.resize(width_px, height_px)


def fit_to_screen(window: QWidget, available: QRect) -> None:
    """Shrink a window that would open larger than ``available``, the usable part of the
    screen, and put it inside that part: centred across, its title bar just below the top.

    ``MainWindow`` calls this before it builds its menus. On macOS ``menuBar()`` creates the
    native window; at Qt's default place, (0, 0), its title bar was above the screen and Qt
    warned "Window position ... outside any known screen".
    """
    width = min(window.width(), available.width())
    height = min(window.height(), available.height() - TITLE_BAR_ALLOWANCE_PX)
    window.resize(width, height)
    window.move(
        available.x() + (available.width() - width) // 2,
        available.y() + TITLE_BAR_ALLOWANCE_PX,
    )


def log_without_console(log_file: Path | None = None) -> None:
    """Send what would be printed to a log file when there is no console to print to.

    Started from a shortcut (``pythonw``, ``raycrafter.shortcuts``) Python has no ``sys.stdout``
    or ``sys.stderr``, and a library that writes to either would fail. The log is in
    ``~/.raycrafter``, which is also where the agent link's file is.
    """
    if sys.stdout is not None and sys.stderr is not None:
        return
    log_file = log_file or Path.home() / ".raycrafter" / "raycrafter.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    stream = open(log_file, "a", buffering=1, encoding="utf-8")  # noqa: SIM115  (kept open)
    sys.stdout = sys.stdout or stream
    sys.stderr = sys.stderr or stream


def main() -> None:
    """Create the Qt application, show the main window and run until it is closed.

    Start-up can be slow, so progress is printed to the terminal. The heavy imports are done
    inside this function, each after a message, so the user sees what is being waited for
    instead of a silent pause.
    """
    if sys.argv[1:2] == ["connect-claude-desktop"]:  # a terminal job, no window (#340)
        from raycrafter import claude_connect

        sys.exit(claude_connect.main())
    if sys.argv[1:2] == ["connect-codex"]:  # the same for OpenAI's Codex (#512)
        from raycrafter import codex_connect

        sys.exit(codex_connect.main())
    log_without_console()
    import raycrafter
    from raycrafter.gui.splash import StartupProgress

    progress = StartupProgress(raycrafter.__version__)
    progress.message("Starting RayCrafter: loading the GUI toolkit (Qt)...")
    from PyQt6.QtCore import Qt
    from PyQt6.QtWidgets import QApplication

    # Else moving the 3D view to a window of its own would lose its OpenGL buffers and shaders
    # (gui.docked_views). Must be set before the application is made.
    QApplication.setAttribute(Qt.ApplicationAttribute.AA_ShareOpenGLContexts)
    app = QApplication(sys.argv)  # Qt ignores the options it does not know, e.g. --no-agent-link
    app.setApplicationName("RayCrafter")
    from raycrafter.gui.app_icon import make_app_icon

    # Set before the slow imports below, or the macOS Dock shows Python's plain icon meanwhile.
    app.setWindowIcon(make_app_icon())
    progress.show()  # a desktop icon has no terminal to show the messages in

    progress.message("Loading the interface toolkit and numerics...")
    from raycrafter.gui.compile_notice import announce_numba_compilation
    from raycrafter.gui.style import app_palette, force_light_colour_scheme

    # Importing Optiland (via the core model) is by far the slowest import, typically several
    # seconds and much longer on a cold disk cache, so it gets its own message.
    progress.message("Loading the optics library (Optiland)...")
    import raycrafter.core.model  # noqa: F401  (the slow import, so that it gets its message)
    from raycrafter.core.compiled_trace import (
        compile_plain_trace,
        load_asphere_trace,
        start_compiling_aspheres,
    )

    progress.message("Loading the rest of the interface...")
    from raycrafter.gui.main_window import MainWindow

    force_light_colour_scheme(app)
    app.setPalette(app_palette())

    # The first ray trace can make numba compile the optics code, which takes minutes. It does so
    # only when the compiled code is not already cached on disk, so only then is the user told.
    progress.message("Setting up the optical system...")
    with announce_numba_compilation(progress.message):
        compile_plain_trace()
        asphere_trace_is_ready = load_asphere_trace()
        window = MainWindow()  # a fresh start opens the packaged default design, as saved
    window.show()
    progress.finish(window)
    if not asphere_trace_is_ready:  # after an install: half a minute, for the next start
        app.aboutToQuit.connect(start_compiling_aspheres().kill)
    from raycrafter.gui.safety_net import install_excepthook

    install_excepthook(window)  # an error in any slot reaches the log and the status bar (#277)

    # An AI agent can drive this window through the MCP server (raycrafter-mcp), unless the
    # user opts out. Done last, so the endpoint file only appears once the window is ready.
    if "--no-agent-link" not in sys.argv:
        from raycrafter.gui.agent_link import AgentLink

        agent_link = AgentLink(window)
        agent_link.start()
        app.aboutToQuit.connect(agent_link.stop)
    # Tell the user of a newer release (not in a development build; see raycrafter.updates).
    from raycrafter import updates

    if updates.is_release_build():
        from raycrafter.gui.update_notice import UpdateChecker

        update_checker = UpdateChecker(window)
        update_checker.add_menu_entries(window.help_menu)
        update_checker.start()
    failed_log = os.environ.pop(updates.FAILED_ENVIRONMENT, None)
    if failed_log:  # reopened by an update or install that failed (updates.update_script)
        from PyQt6.QtCore import QTimer
        from PyQt6.QtWidgets import QMessageBox

        QTimer.singleShot(
            0,
            lambda: QMessageBox.warning(
                window,
                "Update failed",
                f"The update did not complete; RayCrafter is unchanged.\n\nDetails: {failed_log}",
            ),
        )
    progress.message("Ready.")
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
