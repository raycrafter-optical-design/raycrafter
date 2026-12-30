"""Searches for a collimator (``core.collimator_adapter``, #618) as background
jobs: ``tube_lens_jobs`` with another request and another worker (``collimator_worker``). No Qt, no MCP
library.
"""

from __future__ import annotations

from typing import Any

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.collimator_adapter import check_collimator


class CollimatorJobs(TubeLensJobs):
    """Starts, follows and stops searches for a collimator. Thread-safe.

    ``start`` takes a ``CollimatorRequest``; a job's ``result`` is ``TubeLensResult.to_plain``'s, each
    design saved as a project file.
    """

    KIND = "collimator"

    def _checked(self, request: Any) -> Any:
        check_collimator(request)
        return request  # the search fills it in itself
