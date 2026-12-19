"""What File > Export > Export STEP does when the optional CAD library is not installed (#329).

It offers to install the library and restart RayCrafter, using the same close, run and reopen
route as the update button (``raycrafter.gui.update_notice.close_and_run``). Where the window
cannot run an install (``uvx``, a development checkout), it gives the command to type.
"""

from __future__ import annotations

from PyQt6.QtWidgets import QMainWindow, QMessageBox

from raycrafter import updates
from raycrafter.gui.update_notice import close_and_run

TITLE = "Export STEP"
DOWNLOAD_TEXT = "STEP export needs the CAD library, a download of about 60 MB."


def offer_cad_install(window: QMainWindow) -> bool:
    """Tell the user the CAD library is missing and, if they agree, install it and restart.

    Returns True if RayCrafter is on its way out to install it (the export is then not made).
    """
    kind = updates.detect_install()
    command = updates.cad_install_command(kind)
    if command is None:
        QMessageBox.information(
            window,
            TITLE,
            f"{DOWNLOAD_TEXT}\n\nClose RayCrafter, run this, and open RayCrafter again:\n\n"
            f"{updates.cad_install_text(kind)}",
        )
        return False
    answer = QMessageBox.question(
        window,
        TITLE,
        f"{DOWNLOAD_TEXT}\n\nInstall it now? RayCrafter will close, install it and open again "
        "(after asking whether to save any changes). Then File > Export > Export STEP will work.",
        QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        QMessageBox.StandardButton.Yes,
    )
    if answer != QMessageBox.StandardButton.Yes:
        return False
    return close_and_run(window, command, "Installing the CAD library")
