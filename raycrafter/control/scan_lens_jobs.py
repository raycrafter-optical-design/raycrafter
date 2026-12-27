"""Searches for a scan lens among catalogue lenses (``core.scan_lens_search``, #593) as
background jobs: ``tube_lens_jobs`` with another request and another worker
(``scan_lens_worker``). No Qt, no MCP library.
"""

from __future__ import annotations

from typing import Any

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.scan_lens_request import checked_scan


class ScanLensJobs(TubeLensJobs):
    """Starts, follows and stops searches for a scan lens. Thread-safe.

    ``start`` takes a ``ScanLensRequest``; a job's ``result`` is ``ScanLensResult.to_plain``'s,
    each design saved as a project file.
    """

    KIND = "scan lens"

    def _checked(self, request: Any) -> Any:
        checked_scan(request)
        return request  # the search fills it in itself
