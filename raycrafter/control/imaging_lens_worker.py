"""The worker process of one background search for imaging lenses (#618): ``python -m`` runs it.

Used by ``raycrafter.control.imaging_lens_jobs``. It is ``tube_lens_worker`` with another search.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.control.tube_lens_worker import answer_search
from raycrafter.core.imaging_request import ImagingRequest
from raycrafter.core.imaging_search import find_imaging_lenses
from raycrafter.worker_process import answer_requests, run_worker


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(
        requests,
        replies,
        lambda request: answer_search(request, replies, ImagingRequest, find_imaging_lenses),
    )


if __name__ == "__main__":
    run_worker(serve)
