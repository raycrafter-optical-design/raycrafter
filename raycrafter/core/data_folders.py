"""Where RayCrafter keeps what the user saves to use in any design: user parts and
mounts. It has no Qt code and imports nothing else of RayCrafter's."""

from __future__ import annotations

import os
import sys
from pathlib import Path


def default_data_folder(name: str) -> Path:
    """A folder of RayCrafter's in the usual place for application data.

    ``~/Library/Application Support/RayCrafter/<name>`` on macOS,
    ``%APPDATA%/RayCrafter/<name>`` on Windows and ``$XDG_DATA_HOME/raycrafter/<name>`` (by
    default ``~/.local/share/raycrafter/<name>``) elsewhere.
    """
    if sys.platform == "darwin":
        return Path.home() / "Library" / "Application Support" / "RayCrafter" / name
    if sys.platform == "win32":
        app_data = os.environ.get("APPDATA") or str(Path.home() / "AppData" / "Roaming")
        return Path(app_data) / "RayCrafter" / name
    data_home = os.environ.get("XDG_DATA_HOME") or str(Path.home() / ".local" / "share")
    return Path(data_home) / "raycrafter" / name
