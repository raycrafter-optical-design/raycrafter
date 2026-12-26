"""The worker process of one background search for a better lens (#593): ``python -m`` runs it.

Used by ``raycrafter.control.lens_swap_jobs``. It is fed one line of JSON, the design (as
``state_to_dict`` data) and the request, and answers with progress lines
(``worker_process.progress_line``) and then the result (``lens_swap_tools.swap_result_to_plain``).
Once the file named as ``stop_file`` exists, the search ends with the best lenses so far.
"""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from raycrafter.control.lens_swap_tools import (
    best_so_far_to_plain,
    request_from_plain,
    swap_result_to_plain,
)
from raycrafter.core.lens_swap import find_better_lenses
from raycrafter.core.lens_swap_result import BestSoFar
from raycrafter.core.state import state_from_dict
from raycrafter.worker_process import answer_requests, progress_line, run_worker


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one search, sending progress lines, and reply with its result."""

    news: dict[str, dict] = {}

    def on_best(best: BestSoFar) -> None:
        news["best_so_far"] = best_so_far_to_plain(best)

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text, **news))
        replies.flush()

    state = state_from_dict(request["state"])
    stop_file = Path(request["stop_file"])
    try:
        result = find_better_lenses(
            state,
            request_from_plain(request["request"]),
            progress,
            stop_file.exists,
            on_best=on_best,
        )
    except ValueError as error:  # it cannot be done; the message says why
        return {"refused": str(error)}
    return {"result": swap_result_to_plain(result)}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
