"""Building reports in a separate Python process, so that the window is not slowed (#68).

A report takes a few tenths of a second to build, much of it in Python code, which is why it
is not built on a thread (see ``raycrafter.worker_process``). The design goes to the worker as
``state_to_dict`` data and the report comes back as text.
"""

from __future__ import annotations

import os
from dataclasses import asdict
from typing import TextIO

from raycrafter.core.state import state_from_dict
from raycrafter.report.comparison import build_comparison_from_data
from raycrafter.report.figures import PlotChoices
from raycrafter.report.html_report import build_late_panel_from_data, build_report_from_data
from raycrafter.report.svg_figures import write_svgs
from raycrafter.worker_process import WorkerProcess, answer_requests, run_worker, worker_command

PANEL_REQUEST_KEY = "panel_of"  # the key of a request for a report's late panel (``panel``)
SVG_REQUEST_KEY = "svg_export"  # the key of a request to write SVG files (``svg_figures``)
PANEL_NICENESS = 10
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

    def panel(self, state_data: dict) -> str:
        """The part of a design's report that comes later (``html_report.LATE_PANEL_KEY``), as HTML. The
        process is ended after it: it took hundreds of MB, and is seldom asked again soon.

        Raises
        ------
        RuntimeError
            If it could not be worked out, or ``close`` was called meanwhile.
        """
        try:
            reply = self.exchange({PANEL_REQUEST_KEY: state_data})
        finally:
            self.close()
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["report"]

    def write_svgs(
        self,
        state_data: dict,
        directory: str,
        stem: str,
        kinds: list[str],
        choices: PlotChoices = PlotChoices(),
    ) -> list[str]:
        """Write the graphs ``kinds`` of a design (``state_to_dict`` data) as SVG files
        (``svg_figures.write_svgs``); the names of the files written.

        Raises
        ------
        RuntimeError
            If a file could not be written, or the worker stopped.
        """
        job = {
            "design": state_data,
            "directory": directory,
            "stem": stem,
            "kinds": kinds,
            "choices": asdict(choices),
        }
        reply = self.exchange({SVG_REQUEST_KEY: job})
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["written"]


def _build(request: dict) -> dict:
    """The worker's reply to one request."""
    if SVG_REQUEST_KEY in request:  # see ``ReportProcess.write_svgs``
        job = request[SVG_REQUEST_KEY]
        state = state_from_dict(job["design"])
        written = write_svgs(
            state,
            job["directory"],
            job["stem"],
            job["kinds"],
            choices=PlotChoices(**job["choices"]),
        )
        return {"written": [path.name for path in written]}
    if PANEL_REQUEST_KEY in request:
        if hasattr(os, "nice"):  # the window, and the report itself, come first
            os.nice(PANEL_NICENESS)
        return {"report": build_late_panel_from_data(request[PANEL_REQUEST_KEY])}
    if "comparison" in request:  # see raycrafter.report.comparison
        return {"report": build_comparison_from_data(request)}
    return {"report": build_report_from_data(request)}


def serve(designs: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``designs`` with its report, until they end."""
    answer_requests(designs, replies, _build)


if __name__ == "__main__":
    run_worker(serve)
