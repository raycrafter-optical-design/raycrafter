"""The worker process of one background search for a collimator (#618): ``python -m`` runs it.

Used by ``raycrafter.control.collimator_jobs``. It is ``tube_lens_worker`` with another search.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.control.tube_lens_worker import answer_search
from raycrafter.core.collimator_adapter import find_collimators
from raycrafter.core.collimator_request import CollimatorRequest
from raycrafter.worker_process import answer_requests, run_worker


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(
        requests,
        replies,
        lambda request: answer_search(request, replies, CollimatorRequest, find_collimators),
    )


if __name__ == "__main__":
    run_worker(serve)
