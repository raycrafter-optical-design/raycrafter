"""The worker process of one background tolerance analysis (#256): ``python -m`` runs it.

Used by ``raycrafter.control.tolerance_jobs``. It is fed one line of JSON, the design (as
``state_to_dict`` data), and answers with progress lines (``worker_process.progress_line``)
and then the analysis's numbers (``tolerance_advice.result_and_advice``). Unlike
``raycrafter.report.tolerance_process`` it writes no report.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.control.tolerance_report_view import without_builds
from raycrafter.core.state import state_from_dict
from raycrafter.core.tolerance_advice import result_and_advice
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.worker_process import answer_requests, progress_line, run_worker


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one analysis, sending progress lines, and reply with its numbers."""

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    state = state_from_dict(request["state"])
    try:
        result = run_tolerance_analysis(state, progress, request["monte_carlo"])
    except ValueError as error:  # the design cannot be toleranced; the message says why
        return {"refused": str(error)}
    data = result_and_advice(result)
    return {"result": data if request["include_builds"] else without_builds(data)}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
