"""Running a tolerance analysis and its report in a separate Python process (#252).

A tolerance analysis takes minutes, so the window runs it in a worker process (see
``raycrafter.worker_process``, also for why not on a thread), which says how far it has got as
it goes. The design goes to the worker as ``state_to_dict`` data, with the path of the report.
The worker writes the report there: first once the quick analyses and the first
``PARTIAL_EVERY_BUILDS`` builds of the Monte Carlo are done, then again every that many builds
(each such page reloads itself, ``tolerance_summary.live_banner_html``), and finally the
finished report. Each write replaces the file whole, so a browser never reads half a page. A
progress line with ``report_builds`` says each time a page has been written; the reply has
every number of the analysis (``tolerance_advice.result_and_advice``).
"""

from __future__ import annotations

import os
from collections.abc import Callable
from pathlib import Path
from typing import TextIO

from raycrafter.core.bench_tolerances import IMAGE, LIGHT, judged_by, starting_errors
from raycrafter.core.collection_build_errors import FIXED, BuildErrors
from raycrafter.core.state import state_from_dict
from raycrafter.core.tolerance_advice import result_and_advice
from raycrafter.core.tolerance_analyses import (
    PARTIAL_EVERY_BUILDS,
    ToleranceResult,
    run_tolerance_analysis,
)
from raycrafter.report.bench_tolerance import light_report, parallel_report
from raycrafter.report.tolerance_data import data_script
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
        report_path: Path,
        on_progress: Callable[[float, str], None],
        on_page: Callable[[int], None],
        monte_carlo: bool = True,
        partial_every: int = PARTIAL_EVERY_BUILDS,
        light: dict | None = None,
    ) -> dict:
        """Run a design's tolerance analysis, writing its report to ``report_path`` as it goes,
        and return every number of it.

        Parameters
        ----------
        state_data : dict
            The design, as ``state_to_dict`` data; its tolerance set says what to run.
        title : str
            The design's name, for the report's heading.
        report_path : Path
            Where the report is written (and rewritten as the Monte Carlo goes on).
        on_progress : callable
            Called with the fraction done (0 to 1) and what is being done.
        on_page : callable
            Called each time the report has been written, with how many builds it holds (0
            without a Monte Carlo); the last call is for the finished report.
        monte_carlo : bool
            False to leave out the Monte Carlo.
        partial_every : int
            How many builds between the pages written while the Monte Carlo runs.
        light : dict, optional
            For a design that collects light: its ``errors`` (``BuildErrors`` by name) and how its
            detector ``moves``.

        Raises
        ------
        ValueError
            If the design cannot be toleranced (the message says why).
        RuntimeError
            If the worker stopped (e.g. ``close`` was called).
        """

        def news(line: dict) -> None:
            on_progress(line["progress"], line["text"])
            if "report_builds" in line:
                on_page(line["report_builds"])

        reply = self.exchange(
            {
                "state": state_data,
                "title": title,
                "monte_carlo": monte_carlo,
                "path": str(report_path),
                "partial_every": partial_every,
                "light": light,
            },
            on_progress=news,
        )
        if "refused" in reply:
            raise ValueError(reply["refused"])
        if "error" in reply:
            raise RuntimeError(reply["error"])
        on_page(reply["report_builds"])
        return reply["result"]


def write_page(path: Path, page: str) -> None:
    """Write a report page in place of the file's last one, whole (a temporary file renamed
    over it), so that a browser reloading it never reads half a page."""
    partial = path.with_name(path.name + ".part")
    partial.write_text(page, encoding="utf-8")
    os.replace(partial, path)


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one analysis, writing the report as it goes and sending progress lines, and reply
    with its numbers."""
    state = state_from_dict(request["state"])
    path = Path(request["path"])
    latest: list = [0.0, ""]  # the last progress line's fraction and text

    def progress(fraction: float, text: str) -> None:
        latest[:] = [fraction, text]
        replies.write(progress_line(fraction, text))
        replies.flush()

    def partial(result: ToleranceResult) -> None:
        write_page(path, build_tolerance_report(result, request["title"], state))
        builds = 0 if result.monte_carlo is None else result.monte_carlo.builds
        replies.write(progress_line(*latest, report_builds=builds))
        replies.flush()

    kind = judged_by(state)
    if kind != IMAGE:
        try:
            if kind == LIGHT:
                asked = request.get("light") or {}
                errors = BuildErrors(**asked["errors"]) if asked else starting_errors(state)
                page, numbers = light_report(
                    state, request["title"], errors, asked.get("moves", FIXED), progress
                )
            else:
                page, numbers = parallel_report(state, request["title"], progress)
        except ValueError as error:
            return {"refused": str(error)}
        data = data_script(numbers, state, request["title"])
        before, end_of_body, after = page.rpartition("</body>")
        write_page(path, before + data + end_of_body + after)
        return {"result": numbers, "report_builds": 0}

    try:
        result = run_tolerance_analysis(
            state, progress, request["monte_carlo"], partial, request["partial_every"]
        )
    except ValueError as error:  # the design cannot be toleranced; the message says why
        return {"refused": str(error)}
    write_page(path, build_tolerance_report(result, request["title"], state))
    return {
        "result": result_and_advice(result),
        "report_builds": 0 if result.monte_carlo is None else result.monte_carlo.builds,
    }


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    run_worker(serve)
