"""Light collection searches (``core.collection_search``, #593) as background jobs
(``background_jobs``), each run by ``collection_search_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.control.tube_lens_jobs import TEMPORARY_FILES_NOTE, remove_unless_saved_again


class CollectionSearchJobs(BackgroundJobs):
    """Starts, follows and stops light collection searches. Thread-safe.

    A job's ``result`` is ``core.collection_results.result_to_plain``'s, each design saved as a
    project file in a temporary folder that ``close`` removes.
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.collection_search_worker",
            "light collection search",
            "light collection searches",
            "collection_search_status",
            "cancel_collection_search",
        )
        self._temporary: Path | None = None  # made for the first search, removed by ``close``
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, scene: dict, threads: int = 1, time_limit_s: float | None = None) -> str:
        """Start a search for a scene (``core.collection_scene.scene_to_plain`` data) and return
        its job id.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        name = uuid.uuid4().hex[:8]
        temporary = self._temporary_folder()
        stop_file = temporary / f"{name}.stop"
        asked = {
            "scene": scene,
            "threads": threads,
            "time_limit_s": time_limit_s,
            "stop_file": str(stop_file),
            "designs_folder": str(temporary / name),
        }
        job_id = self.start_job(asked, {})
        self._stop_files[job_id] = stop_file
        return job_id

    def result(self, job_id: str) -> dict:
        """As ``BackgroundJobs.result``, with a note on how long the project files last."""
        return {**super().result(job_id), "save_note": TEMPORARY_FILES_NOTE}

    def close(self) -> None:
        """Cancel every running search and remove the temporary folder, but for any design in it
        that was saved again since."""
        super().close()
        folder, self._temporary = self._temporary, None
        if folder is not None and folder.exists():
            remove_unless_saved_again(folder)

    def _temporary_folder(self) -> Path:
        with self._lock:
            if self._temporary is None or not self._temporary.exists():  # cleared by the system
                self._temporary = Path(tempfile.mkdtemp(prefix="raycrafter_collection_search_"))
            return self._temporary

    def finish_early(self, job_id: str) -> dict:
        """Have a running search end soon with the best designs so far (its ``result`` follows
        within about half a minute), and return its status. A file is the signal, as for the gap
        search.

        Raises
        ------
        ValueError
            If there is no such job.
        """
        status = self.status(job_id)
        if status["state"] == "running":
            self._stop_files[job_id].touch()
        return status
