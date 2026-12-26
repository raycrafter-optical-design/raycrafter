"""Light collection searches (``core.collection_search``, #593) as background jobs
(``background_jobs``), each run by ``collection_search_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from raycrafter.control.background_jobs import BackgroundJobs


class CollectionSearchJobs(BackgroundJobs):
    """Starts, follows and stops light collection searches. Thread-safe.

    A job's ``result`` is ``core.collection_results.result_to_plain``'s, each design with the
    ``project_file`` it was saved as (in a folder that lasts as long as this object).
    """

    def __init__(self) -> None:
        super().__init__(
            "raycrafter.control.collection_search_worker",
            "light collection search",
            "light collection searches",
            "collection_search_status",
            "cancel_collection_search",
        )
        self._folder = tempfile.TemporaryDirectory(prefix="raycrafter_collection_search_")
        self._stop_files: dict[str, Path] = {}  # by job; a search ends once its file exists

    def start(self, scene: dict, processes: int = 1, time_limit_s: float | None = None) -> str:
        """Start a search for a scene (``core.collection_scene.scene_to_plain`` data) and return
        its job id.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        name = uuid.uuid4().hex
        stop_file = Path(self._folder.name) / f"{name}.stop"
        asked = {
            "scene": scene,
            "processes": processes,
            "time_limit_s": time_limit_s,
            "stop_file": str(stop_file),
            "designs_folder": str(Path(self._folder.name) / name),
        }
        job_id = self.start_job(asked, {})
        self._stop_files[job_id] = stop_file
        return job_id

    def finish_early(self, job_id: str) -> None:
        """Have a running search end now with the best designs so far: its ``result`` follows."""
        self._job(job_id)  # ValueError for a job that is not known
        self._stop_files[job_id].touch()

    def project_file(self, job_id: str, number: int) -> str:
        """The project file of one design of a finished search: ``number`` from 1, in the
        result's order; 0 is the person's first try.

        Raises
        ------
        ValueError
            If the job has no result, or no design of that number.
        """
        result = self.result(job_id)
        designs = [result["first_try"], *result["designs"]]
        if not 0 <= number < len(designs) or designs[number] is None:
            raise ValueError(f"The search has no design {number}: it has 1 to {len(designs) - 1}")
        return designs[number]["project_file"]
