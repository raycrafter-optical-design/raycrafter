"""Searches for a scan lens and a tube lens together (``core.relay_search``, #593) as background
jobs: ``tube_lens_jobs`` with another request and another worker (``scan_relay_worker``). No Qt, no
MCP library.
"""

from __future__ import annotations

from typing import Any

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.relay_request import checked_relay


class ScanRelayJobs(TubeLensJobs):
    """Starts, follows and stops searches for a scan relay. Thread-safe.

    ``start`` takes a ``RelayRequest``; a job's ``result`` is ``RelayResult.to_plain``'s, each
    design saved as a project file.
    """

    KIND = "scan relay"

    def _checked(self, request: Any) -> Any:
        checked_relay(request)
        return request  # the search fills it in itself
