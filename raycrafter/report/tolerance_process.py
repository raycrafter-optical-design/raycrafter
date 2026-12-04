"""Running a tolerance analysis and its report in a separate Python process (#252).

A tolerance analysis takes minutes, so the window runs it in a worker process (see
``raycrafter.worker_process``, also for why not on a thread), which says how far it has got as
it goes. The design goes to the worker as ``state_to_dict`` data; the report comes back as
HTML, with every number of the analysis (``tolerance_advice.result_and_advice``).
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TextIO

from raycrafter.core.state import state_from_dict
from raycrafter.core.tolerance_advice import result_and_advice
from raycrafter.core.tolerance_analyses import run_tolerance_analysis
from raycrafter.report.tolerance_report import build_tolerance_report
from raycrafter.worker_process import (
    WorkerProcess,
    answer_requests,
    progress_line,
    run_worker,
    worker_command,
)

WORKER_COMMAND = worker_command("raycrafter.report.tolerance_process")


class ToleranceProcess(WorkerProcess):
    """Runs tolerance analyses in a worker process, one at a time.

    ``run`` waits for the analysis, so call it from a thread other than the window's.
    ``close`` (from any thread) stops an analysis under way.
    """

    def __init__(self) -> None:
        super().__init__(WORKER_COMMAND, "The tolerance analysis stopped")

    def run(
        self,
        state_data: dict,
        title: str,
        on_progress: Callable[[float, str], None],
        monte_carlo: bool = True,
    ) -> tuple[str, dict]:
        """The report page and the numbers of a design's tolerance analysis.

        Parameters
        ----------
        state_data : dict
            The design, as ``state_to_dict`` data; its tolerance set says what to run.
        title : str
            The design's name, for the report's heading.
        on_progress : callable
            Called with the fraction done (0 to 1) and what is being done.
        monte_carlo : bool
            False to leave out the Monte Carlo.

        Raises
        ------
        ValueError
            If the design cannot be toleranced (the message says why).
        RuntimeError
            If the worker stopped (e.g. ``close`` was called).
        """
        reply = self.exchange(
            {"state": state_data, "title": title, "monte_carlo": monte_carlo},
            on_progress=lambda line: on_progress(line["progress"], line["text"]),
        )
        if "refused" in reply:
            raise ValueError(reply["refused"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        return reply["report"], reply["result"]


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one analysis, sending progress lines as it goes, and reply with its report."""

    def progress(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    try:
        result = run_tolerance_analysis(
            state_from_dict(request["state"]), progress, request["monte_carlo"]
        )
    except ValueError as error:  # the design cannot be toleranced; the message says why
        return {"refused": str(error)}
    return {
        "report": build_tolerance_report(result, request["title"]),
        "result": result_and_advice(result),
    }


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
