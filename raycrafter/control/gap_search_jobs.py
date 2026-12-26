"""Searches for the best gaps (``core.gap_search``, #593) as background jobs (``background_jobs``),
each run by ``gap_search_worker``. No Qt, no MCP library.
"""

from __future__ import annotations

from dataclasses import asdict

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

    def start(self, state_data: dict, request: DesignRequest) -> str:
        """Start a search on a design (``state_to_dict`` data) and return its job id.

        Raises
        ------
        ValueError
            If ``background_jobs.MAX_RUNNING_JOBS`` are running already.
        """
        return self.start_job({"state": state_data, "request": asdict(request)}, state_data)
