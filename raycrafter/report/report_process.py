"""Building reports in a separate Python process, so that the window is not slowed (#68).

A report takes a few tenths of a second to build, much of it in Python code, which is why it
is not built on a thread (see ``raycrafter.worker_process``). The design goes to the worker as
``state_to_dict`` data and the report comes back as text.
"""

from __future__ import annotations

from typing import TextIO

from raycrafter.report.comparison import build_comparison_from_data
from raycrafter.report.html_report import build_report_from_data
from raycrafter.worker_process import WorkerProcess, answer_requests, run_worker, worker_command

WORKER_COMMAND = worker_command("raycrafter.report.report_process")


class ReportProcess(WorkerProcess):
    """Builds reports in a worker process; call it with a design to get the report.

    Meant to be called from one thread at a time (``raycrafter.report.live_report`` calls it
    from its building thread). ``close`` may be called from any thread.
    """

    def __init__(self) -> None:
        super().__init__(WORKER_COMMAND, "The process that builds reports stopped")

    def __call__(self, state_data: dict) -> str:
        """The report of a design given as ``state_to_dict`` data, or the comparison page of
        ``comparison.comparison_request`` data.

        Raises
        ------
        RuntimeError
            If the report could not be built, or the worker stopped. A new worker is started
            for the next report.
        """
        reply = self.exchange(state_data)
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["report"]


def _build(request: dict) -> dict:
    """The worker's reply to one request."""
    if "comparison" in request:  # see raycrafter.report.comparison
        return {"report": build_comparison_from_data(request)}
    return {"report": build_report_from_data(request)}


def serve(designs: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``designs`` with its report, until they end."""
    answer_requests(designs, replies, _build)


if __name__ == "__main__":
    run_worker(serve)
