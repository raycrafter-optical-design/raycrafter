"""The worker process of one background search for a tube lens (#593): ``python -m`` runs it.

Used by ``raycrafter.control.tube_lens_jobs``. It is fed one line of JSON (the request, the
folder to save the designs in and the name of the stop file), and answers with progress lines
(``worker_process.progress_line``) and then the result (``TubeLensResult.to_plain``). Once the
stop file exists, the search ends with the best designs so far.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any, TextIO

from raycrafter.control.tube_lens_jobs import note_times_when_found
from raycrafter.core.tube_lens_request import TubeLensRequest
from raycrafter.core.tube_lens_search import find_tube_lenses
from raycrafter.worker_process import answer_requests, progress_line, run_worker


def request_from_plain(asked: dict, kind: type = TubeLensRequest) -> Any:
    """A request from its ``dataclasses.asdict`` data (JSON turns its tuples into lists)."""
    tuples = ("wavelengths_nm", "suppliers", "leave_out")
    values: dict[str, Any] = {
        name: tuple(value) if name in tuples else value for name, value in asked.items()
    }
    return kind(**values)


def answer_search(
    request: dict, replies: TextIO, kind: type = TubeLensRequest, find: Callable = find_tube_lenses
) -> dict:
    """Run one search (``find``, of a request of this ``kind``), sending progress lines, and
    reply with its result."""

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    stop_file = Path(request["stop_file"])
    try:
        result = find(
            request_from_plain(request["request"], kind), progress=progress, stop=stop_file.exists
        )
    except ValueError as error:  # it cannot be done; the message says why
        return {"refused": str(error)}
    saved = result.save_projects(request["save_folder"])
    if request["is_temporary"]:
        note_times_when_found(Path(request["save_folder"]), saved)
    return {"result": result.to_plain()}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: answer_search(request, replies))


if __name__ == "__main__":
    run_worker(serve)
