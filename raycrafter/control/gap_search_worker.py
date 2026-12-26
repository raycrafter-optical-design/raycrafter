"""The worker process of one background search for the best gaps (#593): ``python -m`` runs it.

Used by ``raycrafter.control.gap_search_jobs``. It is fed one line of JSON, the design (as
``state_to_dict`` data) and the request, and answers with progress lines
(``worker_process.progress_line``) and then the result (``gap_search_tools.result_to_plain``).
Once the file named as ``stop_file`` exists, the search ends with the best design so far. (A file,
as a thread waiting for word on standard input can hang the loading of libraries on Windows.)
"""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from raycrafter.control.gap_search_tools import result_to_plain
from raycrafter.core.design_request import DesignRequest
from raycrafter.core.gap_search import optimise_gaps
from raycrafter.core.state import state_from_dict
from raycrafter.worker_process import answer_requests, progress_line, run_worker


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one search, sending progress lines, and reply with its result."""

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    state = state_from_dict(request["state"])
    asked = request["request"]
    asked = DesignRequest(**{**asked, "gap_indices": tuple(asked["gap_indices"])})
    stop_file = Path(request["stop_file"])
    names = request["gap_names"]
    gap_names = None if names is None else {int(index): name for index, name in names.items()}
    try:
        result = optimise_gaps(state, asked, progress, stop_file.exists)
    except ValueError as error:  # it cannot be done; the message says why
        return {"refused": str(error)}
    return {"result": result_to_plain(result, gap_names)}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
