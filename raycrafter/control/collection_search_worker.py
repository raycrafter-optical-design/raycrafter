"""The worker process of one background light collection search (#593): ``python -m`` runs it.

Used by ``raycrafter.control.collection_search_jobs``. It is fed one line of JSON (the scene, how
many threads may trace, a time limit, the file whose appearance stops the search, and a folder
for the designs) and answers with progress lines (``worker_process.progress_line``) and then the
result (``collection_results.result_to_plain``), each design saved as a project file.
"""

from __future__ import annotations

from pathlib import Path
from typing import TextIO

from raycrafter.core import project_file
from raycrafter.core.collection_results import CollectionSearchResult, finish, result_to_plain
from raycrafter.core.collection_scene import scene_from_plain
from raycrafter.core.collection_search import search_collection
from raycrafter.worker_process import answer_requests, progress_line, run_worker

SEARCH_SHARE = 0.9  # of the progress bar; the rest is tuning and checking the leaders


def result_with_files(result: CollectionSearchResult, folder: Path) -> dict:
    """A result as plain data, each design saved in ``folder`` and named as ``project_file``."""
    folder.mkdir(parents=True, exist_ok=True)
    plain = result_to_plain(result)
    pairs = list(zip(plain["designs"], result.designs))
    if result.first_try is not None:
        pairs.append((plain["first_try"], result.first_try))
    for entry, design in pairs:
        assert design.state is not None
        target = folder / f"design_{entry['number']}{project_file.FILE_EXTENSION}"
        project_file.save_project(design.state, target)
        entry["project_file"] = str(target)
    return plain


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
    )
    return {"result": result_with_files(result, Path(request["designs_folder"]))}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
