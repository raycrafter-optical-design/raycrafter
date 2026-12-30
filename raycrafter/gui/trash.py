"""The system's Trash (the Recycle Bin on Windows), for files of the user's that they remove.

``THERE_IS_ONE`` is False on Linux, where not every desktop has one: ask there before deleting a file.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from PyQt6.QtCore import QFile

logger = logging.getLogger(__name__)

THERE_IS_ONE = sys.platform in ("darwin", "win32")
TRASH_NAME = "Recycle Bin" if sys.platform == "win32" else "Trash"


def move_to_trash(path: Path) -> bool:
    """Move a file to the Trash; True if it is there now, or was gone already."""
    if not path.exists():
        return True
    moved, _where = QFile.moveToTrash(str(path))
    if not moved:
        logger.warning("%s could not be moved to the %s", path, TRASH_NAME)
    return moved
