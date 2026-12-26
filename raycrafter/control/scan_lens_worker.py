"""The worker process of one background search for a scan lens (#593): ``python -m`` runs it.

Used by ``raycrafter.control.scan_lens_jobs``. It is ``tube_lens_worker`` with another search.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.control.tube_lens_worker import answer_search
from raycrafter.core.scan_lens_request import ScanLensRequest
from raycrafter.core.scan_lens_search import find_scan_lenses
from raycrafter.worker_process import answer_requests, run_worker


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(
        requests,
        replies,
        lambda request: answer_search(request, replies, ScanLensRequest, find_scan_lenses),
    )


if __name__ == "__main__":
    run_worker(serve)
