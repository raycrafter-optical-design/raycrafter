"""Searches for a better lens in the place of one (``core.lens_swap``, #593) as background jobs
(``background_jobs``), each run by ``lens_swap_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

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
        self._stop_folder = tempfile.TemporaryDirectory(prefix="raycrafter_lens_swap_")
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, state_data: dict, request: LensSwapRequest) -> str:
        """Start a search on a design (``state_to_dict`` data) and return its job id.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        stop_file = Path(self._stop_folder.name) / uuid.uuid4().hex
        asked = {"state": state_data, "request": asdict(request), "stop_file": str(stop_file)}
        job_id = self.start_job(asked, state_data)
        self._stop_files[job_id] = stop_file
        return job_id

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
            self._stop_files[job_id].touch()
        return status
