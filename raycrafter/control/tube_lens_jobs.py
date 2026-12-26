"""Searches for a tube lens among catalogue lenses (``core.tube_lens_search``, #593) as
background jobs (``background_jobs``), each run by ``tube_lens_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.core.tube_lens_request import TubeLensRequest, checked


class TubeLensJobs(BackgroundJobs):
    """Starts, follows and stops searches for a tube lens. Thread-safe.

    A job's ``result`` is ``TubeLensResult.to_plain``'s, each design saved as a project file.
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.tube_lens_worker",
            "tube lens search",
            "tube lens searches",
            "tube_lens_search_status",
            "cancel_tube_lens_search",
        )
        self._folder = tempfile.TemporaryDirectory(prefix="raycrafter_tube_lens_")
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, request: TubeLensRequest, save_folder: str | None = None) -> str:
        """Start a search and return its job id. The designs it finds are saved as projects in
        ``save_folder``, or in a temporary folder that lasts as long as this object.

        Raises
        ------
        ValueError
            If the request makes no sense, or ``background_jobs.MAX_RUNNING_JOBS`` are running
            already.
        """
        request = checked(request)  # what cannot be done is refused at once
        name = uuid.uuid4().hex[:8]
        stop_file = Path(self._folder.name) / f"{name}.stop"
        folder = Path(save_folder).expanduser() if save_folder else Path(self._folder.name) / name
        asked = {
            "request": asdict(request),
            "save_folder": str(folder),
            "stop_file": str(stop_file),
        }
        job_id = self.start_job(asked, {})  # it starts from no design
        self._stop_files[job_id] = stop_file
        return job_id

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
