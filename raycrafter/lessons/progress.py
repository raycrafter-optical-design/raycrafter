"""Where the student has got to in each lesson, kept by RayCrafter between runs (#92).

The lesson page is served from a new address on every run, so the browser's own storage
would forget it; RayCrafter keeps it in ``~/.raycrafter/lessons.json`` instead
(``PROGRESS_FILE_VARIABLE`` overrides the place, e.g. for tests). For each lesson: the step
last shown, and the steps seen so far. It has no Qt code.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

PROGRESS_FILE_VARIABLE = "RAYCRAFTER_LESSON_PROGRESS"


def progress_path() -> Path:
    """The file the progress is kept in."""
    override = os.environ.get(PROGRESS_FILE_VARIABLE)
    return Path(override) if override else Path.home() / ".raycrafter" / "lessons.json"


def read_progress() -> dict[str, dict]:
    """Every lesson's progress: {lesson name: {"step": N, "seen": [N, ...]}}; empty if none
    is kept or the file cannot be read."""
    try:
        data = json.loads(progress_path().read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return data if isinstance(data, dict) else {}


def lesson_progress(name: str) -> dict:
    """One lesson's progress; step 1 and nothing seen if it was never started."""
    entry = read_progress().get(name)
    if not isinstance(entry, dict) or not isinstance(entry.get("step"), int):
        return {"step": 1, "seen": []}
    return {"step": entry["step"], "seen": sorted(set(entry.get("seen", [])))}


def record_step(name: str, number: int) -> None:
    """Note that step ``number`` of a lesson is being shown. A file that cannot be written is
    passed over: progress is a convenience, never a reason to stop the lesson."""
    progress = read_progress()
    entry = lesson_progress(name)
    progress[name] = {"step": number, "seen": sorted(set(entry["seen"]) | {number})}
    path = progress_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(progress, indent=2), encoding="utf-8")
    except OSError:
        pass
