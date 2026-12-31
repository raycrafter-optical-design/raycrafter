"""The worker process of one background light collection search (#593): ``python -m`` runs it.

Used by ``raycrafter.control.collection_search_jobs``. It is fed one line of JSON (the scene, how
many threads may trace, a time limit, the file whose appearance stops the search, and a folder
for the designs) and answers with progress lines (``worker_process.progress_line``) and then the
result (``collection_results.result_to_plain``), each design saved as a project file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from raycrafter.control.tube_lens_jobs import note_times_when_found
from raycrafter.core.collection_results import finish, result_to_plain, save_projects
from raycrafter.core.collection_scene import scene_from_plain
from raycrafter.core.collection_search import search_collection
from raycrafter.worker_process import answer_requests, progress_line, run_worker

SEARCH_SHARE = 0.9  # of the progress bar; the rest is tuning and checking the leaders


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one search, sending progress lines, and reply with its result."""

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    try:
        outcome = search_collection(
            scene_from_plain(request["scene"]),
            lambda fraction, text: progress(SEARCH_SHARE * fraction, text),
            Path(request["stop_file"]).exists,
            int(request.get("threads") or 1),
            request.get("time_limit_s"),
        )
    except ValueError as error:  # it cannot be served; the message says why
        return {"refused": str(error)}
    result = finish(
        outcome,
        lambda fraction, text: progress(SEARCH_SHARE + 0.1 * fraction, text),
        threads=int(request.get("threads") or 1),
        stop=Path(request["stop_file"]).exists,
    )
    folder = Path(request["designs_folder"])
    note_times_when_found(folder, save_projects(result, folder))
    return {"result": result_to_plain(result)}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
