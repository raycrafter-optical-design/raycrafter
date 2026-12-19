"""Help > "Create desktop and Start menu shortcuts" (Windows only, #329).

Draws the app icon into an ``.ico`` file (the shortcuts point at it) and has
``raycrafter.shortcuts`` make the shortcuts.
"""

from __future__ import annotations

import io
from pathlib import Path

from PyQt6.QtCore import QBuffer, QIODevice
from PyQt6.QtWidgets import QMainWindow, QMessageBox

from raycrafter import shortcuts
from raycrafter.gui.app_icon import make_app_icon

ICON_SIZES_PX = (16, 24, 32, 48, 64, 128, 256)  # the sizes Windows picks from


def write_icon_file(icon_file: Path) -> None:
    """Save the app icon, which is drawn in code, as a multi-size ``.ico`` file."""
    from PIL import Image  # Pillow, imported only here: it is needed only for this

    largest = max(ICON_SIZES_PX)
    buffer = QBuffer()
    buffer.open(QIODevice.OpenModeFlag.WriteOnly)
    make_app_icon().pixmap(largest, largest).save(buffer, "PNG")
    image = Image.open(io.BytesIO(bytes(buffer.data())))
    icon_file.parent.mkdir(parents=True, exist_ok=True)
    image.save(icon_file, format="ICO", sizes=[(size, size) for size in ICON_SIZES_PX])


def create_shortcuts(window: QMainWindow, icon_file: Path = shortcuts.ICON_FILE) -> bool:
    """Make the shortcuts and tell the user where they are, or why they could not be made."""
    try:
        write_icon_file(icon_file)
        made = shortcuts.create_shortcuts(icon_file)
    except (shortcuts.ShortcutError, OSError) as error:
        QMessageBox.critical(window, "Shortcuts", f"Could not make the shortcuts:\n{error}")
        return False
    QMessageBox.information(
        window,
        "Shortcuts",
        "RayCrafter now has an icon on the desktop and in the Start menu.\n\n" + "\n".join(made),
    )
    return True
