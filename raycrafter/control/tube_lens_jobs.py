"""Searches for a tube lens among catalogue lenses (``core.tube_lens_search``, #593) as
background jobs (``background_jobs``), each run by ``tube_lens_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import contextlib
import json
import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Any

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.core.search_limits import SearchLimits
from raycrafter.core.tube_lens_request import checked
from raycrafter.core.tube_lens_result import made_folder

TEMPORARY_FILES_NOTE = (
    "The designs' project files are in a temporary folder that is removed when this server ends. "
    "To keep a design, open it with load_project and save it elsewhere with save_project"
)
FOUND_TIMES_FILE = "as_found.json"  # beside the projects: when each was written, in ns


def note_times_when_found(folder: Path, file_paths: list[Path]) -> None:
    """Write down when each project file was written, so that one changed later can be told."""
    times = {file_path.name: file_path.stat().st_mtime_ns for file_path in file_paths}
    (folder / FOUND_TIMES_FILE).write_text(json.dumps(times))


def _times_when_found(folder: Path) -> dict[str, int] | None:
    """What ``note_times_when_found`` wrote; None if it has not."""
    try:
        return json.loads((folder / FOUND_TIMES_FILE).read_text())
    except (OSError, ValueError):  # the search did not get that far
        return None


def remove_unless_saved_again(folder: Path) -> None:
    """Remove the temporary folder of a kind of search (a folder of projects for each search,
    and stop files), but for any project saved again since ``note_times_when_found``."""
    for stop_file in folder.glob("*.stop"):
        stop_file.unlink(missing_ok=True)
    for search_folder in folder.iterdir():
        as_found = _times_when_found(search_folder)
        if as_found is None:  # stopped before its designs were all saved
            shutil.rmtree(search_folder, ignore_errors=True)
            continue
        for file_path in search_folder.iterdir():
            if as_found.get(file_path.name) == file_path.stat().st_mtime_ns:
                file_path.unlink()
        (search_folder / FOUND_TIMES_FILE).unlink()
    for emptied in (*folder.iterdir(), folder):
        with contextlib.suppress(OSError):  # a design was kept there
            emptied.rmdir()


class TubeLensJobs(BackgroundJobs):
    """Starts, follows and stops searches for a tube lens. Thread-safe.

    A job's ``result`` is ``TubeLensResult.to_plain``'s, each design saved as a project file.
    Another search of the same kind says so in ``KIND`` (its name in words, in tool names and in
    its worker's) and ``_checked`` (``scan_lens_jobs``).
    """

    KIND = "tube lens"

    def __init__(self) -> None:
        words = self.KIND.replace(" ", "_")
        super().__init__(
            f"raycrafter.control.{words}_worker",
            f"{self.KIND} search",
            f"{self.KIND} searches",
            f"{words}_search_status",
            f"cancel_{words}_search",
        )
        self._temporary: Path | None = None  # made for the first search, removed by ``close``
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists
        self._save_folders: dict[str, Path] = {}  # by job

    def _checked(self, request: Any) -> Any:
        """The request with every value filled in; ``ValueError`` if it makes no sense."""
        return checked(request)

    def start(self, request: SearchLimits, save_folder: str | None = None) -> str:
        """Start a search and return its job id. The designs it finds are saved as projects in
        ``save_folder``, or in a temporary folder that ``close`` removes.

        Raises
        ------
        ValueError
            If the request makes no sense, ``save_folder`` cannot be made, or
            ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        request = self._checked(request)  # what cannot be done is refused at once
        name = uuid.uuid4().hex[:8]
        temporary = self._temporary_folder()
        stop_file = temporary / f"{name}.stop"
        folder = made_folder(save_folder) if save_folder else temporary / name
        asked = {
            "request": asdict(request),
            "save_folder": str(folder),
            "is_temporary": not save_folder,
            "stop_file": str(stop_file),
        }
        job_id = self.start_job(asked, {})  # it starts from no design
        self._stop_files[job_id], self._save_folders[job_id] = stop_file, folder
        return job_id

    def result(self, job_id: str) -> dict:
        """As ``BackgroundJobs.result``, with where the designs were saved, and for how long."""
        found = super().result(job_id)
        folder = self._save_folders[job_id]
        if self._temporary is not None and folder.is_relative_to(self._temporary):
            kept = TEMPORARY_FILES_NOTE
        else:
            kept = "The designs' project files stay in this folder"
        return {**found, "save_folder": str(folder), "save_note": kept}

    def close(self) -> None:
        """Cancel every running search and remove the temporary folder, but for any design in it
        that was saved again since, as someone who opened it there may have done."""
        super().close()
        folder, self._temporary = self._temporary, None
        if folder is not None and folder.exists():
            remove_unless_saved_again(folder)

    def _temporary_folder(self) -> Path:
        with self._lock:
            if self._temporary is None or not self._temporary.exists():  # cleared by the system
                self._temporary = Path(
                    tempfile.mkdtemp(prefix=f"raycrafter_{self.KIND.replace(' ', '_')}_")
                )
            return self._temporary

    def finish_early(self, job_id: str) -> dict:
        """Have a running search end soon with the best designs so far (its ``result`` follows
        within seconds, without the quality as built of designs not yet judged), and return its
        status. A file is the signal, as for the gap search.

        Raises
        ------
        ValueError
            If there is no such job.
        """
        status = self.status(job_id)
        if status["state"] == "running":
            self._stop_files[job_id].touch()
        return status
