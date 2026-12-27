"""Searches for a beam expander among catalogue lenses (``core.expander_search``, #593) as
background jobs: ``tube_lens_jobs`` with another request and another worker
(``beam_expander_worker``). No Qt, no MCP library.
"""

from __future__ import annotations

from typing import Any

from raycrafter.control.tube_lens_jobs import TubeLensJobs
from raycrafter.core.expander_request import checked_expander


class BeamExpanderJobs(TubeLensJobs):
    """Starts, follows and stops searches for a beam expander. Thread-safe.

    ``start`` takes a ``ExpanderRequest``; a job's ``result`` is ``BeamExpanderResult.to_plain``'s,
    each design saved as a project file.
    """

    KIND = "beam expander"

    def _checked(self, request: Any) -> Any:
        checked_expander(request)
        return request  # the search fills it in itself
