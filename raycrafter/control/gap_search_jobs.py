"""Searches for the best gaps (``core.gap_search``, #593) as background jobs (``background_jobs``),
each run by ``gap_search_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import tempfile
import uuid
from collections.abc import Mapping
from dataclasses import asdict
from pathlib import Path

from raycrafter.control.background_jobs import BackgroundJobs
from raycrafter.core.design_request import DesignRequest


class GapSearchJobs(BackgroundJobs):
    """Starts, follows and stops searches for the best gaps. Thread-safe.

    A job's ``result`` is ``gap_search_tools.result_to_plain``'s.
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.gap_search_worker",
            "gap search",
            "gap searches",
            "gap_search_status",
            "cancel_gap_search",
        )
        self._stop_folder = tempfile.TemporaryDirectory(prefix="raycrafter_gap_search_")
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(
        self,
        state_data: dict,
        request: DesignRequest,
        gap_names: Mapping[int, str] | None = None,
    ) -> str:
        """Start a search on a design (``state_to_dict`` data) and return its job id.
        ``gap_names`` has what the result's notes call the gaps, by the element in front.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        stop_file = Path(self._stop_folder.name) / uuid.uuid4().hex
        asked = {
            "state": state_data,
            "request": asdict(request),
            "gap_names": None if gap_names is None else dict(gap_names),
            "stop_file": str(stop_file),
        }
        job_id = self.start_job(asked, state_data)
        self._stop_files[job_id] = stop_file
        return job_id

    def finish_early(self, job_id: str) -> None:
        """Have a running search end now with the best design so far: its ``result`` follows."""
        self._stop_files[job_id].touch()
