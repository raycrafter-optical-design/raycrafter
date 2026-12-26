"""Searches for a better lens in the place of one (``core.lens_swap``, #593) as background jobs
(``background_jobs``), each run by ``lens_swap_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import shutil
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.core.lens_swap_request import LensSwapRequest


class LensSwapJobs(BackgroundJobs):
    """Starts, follows and stops searches for a better lens. Thread-safe.

    A job's ``result`` is ``lens_swap_tools.swap_result_to_plain``'s.
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.lens_swap_worker",
            "lens swap search",
            "lens swap searches",
            "lens_swap_search_status",
            "cancel_lens_swap_search",
        )
        self._temporary: Path | None = None  # made for the first search, removed by ``close``
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, state_data: dict, request: LensSwapRequest) -> str:
        """Start a search on a design (``state_to_dict`` data) and return its job id.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        stop_file = self._temporary_folder() / f"{uuid.uuid4().hex}.stop"
        asked = {"state": state_data, "request": asdict(request), "stop_file": str(stop_file)}
        job_id = self.start_job(asked, state_data)
        self._stop_files[job_id] = stop_file
        return job_id

    def status(self, job_id: str) -> dict:
        """As ``BackgroundJobs.status``; ``best_so_far`` is always there, None before the first."""
        return {"best_so_far": None, **super().status(job_id)}

    def close(self) -> None:
        """Cancel every running search and remove the temporary folder."""
        super().close()
        folder, self._temporary = self._temporary, None
        if folder is not None:
            shutil.rmtree(folder, ignore_errors=True)

    def _temporary_folder(self) -> Path:
        with self._lock:
            if self._temporary is None or not self._temporary.exists():  # cleared by the system
                self._temporary = Path(tempfile.mkdtemp(prefix="raycrafter_lens_swap_"))
            return self._temporary

    def finish_early(self, job_id: str) -> dict:
        """Have a running search end now with the best lenses so far (its ``result`` follows within
        seconds), and return its status.

        Raises
        ------
        ValueError
            If there is no such job.
        """
        status = self.status(job_id)
        if status["state"] == "running":
            stop_file = self._stop_files[job_id]
            stop_file.parent.mkdir(exist_ok=True)  # the system may have cleared it
            stop_file.touch()
        return status
