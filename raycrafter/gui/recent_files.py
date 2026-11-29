"""The files listed under File > Open Recent, kept between runs.

The list is the last ``MAX_RECENT_FILES`` files used, newest first, in
``~/.raycrafter/recent_files.json`` (``RECENT_FILES_VARIABLE`` overrides the place, e.g. for
tests). It is read from disk every time, so two windows running at once share one list. A
list that cannot be read counts as empty, and one that cannot be written is passed over:
the list is a convenience, never a reason to stop a file being opened or saved. It has no
Qt code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

RECENT_FILES_VARIABLE = "RAYCRAFTER_RECENT_FILES"
MAX_RECENT_FILES = 5


def recent_files_path() -> Path:
    """The file the list is kept in."""
    override = os.environ.get(RECENT_FILES_VARIABLE)
    return Path(override) if override else Path.home() / ".raycrafter" / "recent_files.json"


def read_recent_files() -> list[Path]:
    """The listed files, newest first, whether or not they still exist."""
    try:
        data = json.loads(recent_files_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    if not isinstance(data, list):
        return []
    return [Path(entry) for entry in data if isinstance(entry, str)][:MAX_RECENT_FILES]


def add_recent_file(file_path: str | Path) -> None:
    """Put a file at the top of the list, dropping the oldest if the list is then too long."""
    # Absolute, so the entry still works if RayCrafter is next started from another folder.
    newest = Path(os.path.abspath(file_path))
    others = [path for path in read_recent_files() if path != newest]
    _write_recent_files([newest, *others][:MAX_RECENT_FILES])


def remove_missing_files() -> list[Path]:
    """Drop the files that no longer exist from the list.

    Returns
    -------
    list of Path
        The files still listed, newest first.
    """
    listed = read_recent_files()
    # os.path.isfile is False, rather than an error, for a file we are not allowed to see.
    existing = [path for path in listed if os.path.isfile(path)]
    if existing != listed:
        _write_recent_files(existing)
    return existing


def _write_recent_files(paths: list[Path]) -> None:
    target = recent_files_path()
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps([str(path) for path in paths], indent=2), encoding="utf-8")
    except OSError:
        pass
