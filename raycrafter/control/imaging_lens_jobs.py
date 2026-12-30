"""Searches for imaging lenses (``core.imaging_search``, #618) as background
jobs: ``tube_lens_jobs`` with another request and another worker (``imaging_lens_worker``). No Qt, no MCP
library.
"""

from __future__ import annotations

from typing import Any

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.imaging_request import checked_imaging


class ImagingLensJobs(TubeLensJobs):
    """Starts, follows and stops searches for imaging lenses. Thread-safe.

    ``start`` takes an ``ImagingRequest``; a job's ``result`` is ``TubeLensResult.to_plain``'s, each
    design saved as a project file.
    """

    KIND = "imaging lens"

    def _checked(self, request: Any) -> Any:
        checked_imaging(request)
        return request  # the search fills it in itself
