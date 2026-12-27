"""The worker process of one background search for a scan lens and a tube lens together (#593):
``python -m`` runs it.

Used by ``raycrafter.control.scan_relay_jobs``. It is ``tube_lens_worker`` with another search.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.control.tube_lens_worker import answer_search
from raycrafter.core.relay_request import RelayRequest
from raycrafter.core.relay_search import find_scan_relays
from raycrafter.worker_process import answer_requests, run_worker


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(
        requests,
        replies,
        lambda request: answer_search(request, replies, RelayRequest, find_scan_relays),
    )


if __name__ == "__main__":
    run_worker(serve)
