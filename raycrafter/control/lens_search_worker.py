"""The worker process of the search window's searches (#593): ``python -m`` runs it.

Used by ``raycrafter.control.lens_search_jobs``. It is fed one line of JSON (which search, the
values of its form, the bench if the search begins with it, and the name of the stop file) and
answers with progress lines, each with the search's ``SearchProgress`` as news, and then with the
report and every design as a bench. Once the stop file exists, the search ends with the best designs
so far. A line with a bench under ``curve_of`` is answered with the points of its curve instead, and
one with a bench under ``judge`` with that design of the user's, judged as those of the search.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import asdict, replace
from pathlib import Path
from typing import TextIO

from raycrafter.core import (
    collection_adapter,
    collimator_adapter,
    expander_adapter,
    imaging_adapter,
    lens_swap_adapter,
    scan_lens_adapter,
    scan_relay_adapter,
    tube_lens_adapter,
)
from raycrafter.core.build_fingerprint import made_with_now
from raycrafter.core.named_designs import NamedDesign
from raycrafter.core.own_design_adapter import judge
from raycrafter.core.search_curve import strehl_by_angle
from raycrafter.core.search_forms import (
    BETTER_LENS,
    EXPANDER,
    MIRROR_RELAY,
    ONTO_DETECTOR,
    PHANTOM_INTO_GUIDE,
    PHANTOM_PATH,
    SCAN_AND_TUBE,
    SCAN_LENS,
    TUBE_LENS,
)
from raycrafter.core.search_report import (
    ReportedDesign,
    SearchProgress,
    SearchResult,
    design_to_plain,
    progress_to_plain,
    report_to_plain,
)
from raycrafter.core.source_forms import COLLIMATOR, IMAGING
from raycrafter.core.state import state_from_dict, state_to_dict
from raycrafter.core.work_sharing import workers_at_work
from raycrafter.worker_process import answer_requests, progress_line, run_worker

RUN: dict[str, Callable[..., SearchResult]] = {
    TUBE_LENS: tube_lens_adapter.run,
    SCAN_LENS: scan_lens_adapter.run,
    SCAN_AND_TUBE: scan_relay_adapter.run,
    MIRROR_RELAY: scan_relay_adapter.run,  # the values say which of the two it is
    EXPANDER: expander_adapter.run,
    ONTO_DETECTOR: collection_adapter.run,
    COLLIMATOR: collimator_adapter.run,
    IMAGING: imaging_adapter.run,
}
# These begin with the design on the bench
RUN_ON_BENCH: dict[str, Callable[..., SearchResult]] = {
    BETTER_LENS: lens_swap_adapter.run,
    PHANTOM_PATH: collection_adapter.run,
    PHANTOM_INTO_GUIDE: collection_adapter.run,
}


def _answer(request: dict, replies: TextIO) -> dict:
    """Run one search, sending its progress, and reply with its result, and with the code that this
    process runs: in a checkout it may be newer than that of the window."""
    if "curve_of" in request:
        return _answer_curve(request)
    if "judge" in request:
        return _answer_judge(request, replies)
    sent: list[ReportedDesign | None] = [None]  # the best design that was sent last

    def news(progress: SearchProgress) -> None:
        told = {"search": progress_to_plain(replace(progress, best=None, measure=None))}
        if progress.best is not sent[0]:  # once: a drawing is long
            told["best"] = progress_to_plain(progress)
            sent[0] = progress.best
        cores = workers_at_work()
        doing = f"{progress.doing} (on {cores} cores)" if cores else progress.doing
        replies.write(progress_line(progress.fraction, doing, news=told))
        replies.flush()

    try:
        key, values, stop = request["search"], request["values"], Path(request["stop_file"]).exists
        if "bench" in request:
            result = RUN_ON_BENCH[key](values, news, stop, state_from_dict(request["bench"]))
        else:
            result = RUN[key](values, news, stop)
    except ValueError as error:  # it cannot be done; the message says why
        return {"refused": str(error)}
    benches = {key: state_to_dict(state) for key, state in result.benches.items()}
    versions = {key: _versions_to_plain(each) for key, each in result.on_bench.items()}
    report = report_to_plain(result.report)
    made_with = asdict(made_with_now())
    result_of = {"report": report, "benches": benches, "versions": versions}
    return {"result": {**result_of, "made_with": made_with}}


def _versions_to_plain(versions: Sequence[NamedDesign]) -> list[dict]:
    return [{"name": v.name, "note": v.note, "state": state_to_dict(v.state)} for v in versions]


def _answer_judge(request: dict, replies: TextIO) -> dict:
    """A design of the user's own as the search judges its designs (``core.own_design_adapter``)."""

    def news(fraction: float, text: str) -> None:
        replies.write(progress_line(fraction, text))
        replies.flush()

    start = state_from_dict(request["bench"]) if "bench" in request else None
    try:
        judged = judge(
            request["search"],
            request["values"],
            state_from_dict(request["judge"]),
            start,
            request["in_practice"],
            news,
        )
    except ValueError as error:
        return {"refused": str(error)}
    except (
        Exception
    ) as error:  # any bench there is can be added: the user is told, not left waiting
        return {"refused": f"RayCrafter failed to judge it ({type(error).__name__}: {error})"}
    return {
        "result": {
            "design": design_to_plain(judged.design),
            "bench": state_to_dict(judged.bench),
            "versions": _versions_to_plain(judged.versions),
        }
    }


def _answer_curve(request: dict) -> dict:
    """The Strehl ratio of a design at more angles (``core.search_curve``)."""
    try:
        points = strehl_by_angle(state_from_dict(request["curve_of"]), request["largest"])
    except ValueError as error:
        return {"refused": str(error)}
    return {"result": [asdict(point) for point in points]}


def serve(requests: TextIO, replies: TextIO) -> None:
    """The worker's loop: answer each line of ``requests`` until they end."""
    answer_requests(requests, replies, lambda request: _answer(request, replies))


if __name__ == "__main__":
    made_with_now()  # read now: the files may be changed while a search runs
    run_worker(serve)
