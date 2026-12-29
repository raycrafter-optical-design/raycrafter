"""What the window tells agents of its searches for lenses (#608): the results held by the search
window (``raycrafter.gui.search_window``) and by "Optimise several gaps"
(``raycrafter.gui.gaps_window``), and what runs there. Both may be closed: they keep what they have.

``control.search_results_view`` makes the answer of it. Every search of the search window is told
of in the same way, so a new one needs nothing here.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from raycrafter.control.search_results_view import (
    WINDOW,
    FailedSearch,
    FinishedSearch,
    RunningNow,
    SearchSnapshot,
    at_time,
    in_order,
    is_another_bench,
    of_saved,
)
from raycrafter.core.design_fingerprint import design_fingerprint
from raycrafter.core.state import OpticalState

if TYPE_CHECKING:
    from raycrafter.gui.gaps_window import GapsWindow
    from raycrafter.gui.main_window import MainWindow
    from raycrafter.gui.search_window import SearchWindow, ShownResult

SEVERAL_GAPS = "several gaps"


def open_searches(window: MainWindow) -> SearchSnapshot:
    """What both windows of this main window hold; neither need have been opened."""
    now = window.model.state
    snapshots = []
    if window.lens_searches.search_window is not None:
        snapshots.append(_of_search_window(window.lens_searches.search_window, now))
    if window.gaps_window is not None:
        snapshots.append(_of_gaps_window(window.gaps_window, now))
    return SearchSnapshot(
        in_order(each for snapshot in snapshots for each in snapshot.finished),
        tuple(each for snapshot in snapshots for each in snapshot.running),
        tuple(each for snapshot in snapshots for each in snapshot.failed),
    )


def _of_search_window(window: SearchWindow, now: OpticalState) -> SearchSnapshot:
    window.poll()  # one that has just ended is told as ended, not as under way
    held = [*window.results.values(), *([window.ended] if window.ended is not None else [])]
    running, failed = [], []
    if window.running is not None and window.running_search is not None:
        form, asked = window.running_search.form, window.asked_search
        values = asked.values if asked is not None else {}
        progress = window.running.progress()
        running.append(RunningNow(form.key, form.name, window.running_asked, values, progress))
    if window.last_failure is not None:
        failure = window.last_failure
        form, asked = failure.search.form, failure.asked
        line, values = ("", {}) if asked is None else (asked.line, asked.values)
        when = at_time(failure.ended_at)
        failed.append(FailedSearch(form.key, form.name, line, values, when, failure.words))
    finished = tuple(_of_result(window, result, now) for result in held)
    return SearchSnapshot(finished, tuple(running), tuple(failed))


def _of_result(window: SearchWindow, result: ShownResult, now: OpticalState) -> FinishedSearch:
    """One result of the search window: new, or brought back from the past searches."""
    form, report, asked = result.search.form, result.report, result.asked
    is_seen = result is window.seen_result
    bench = None if asked is None else asked.bench
    stale = is_another_bench(bench, result.search.designs_as_plain(), now)
    if result.saved is not None:
        found = of_saved(result.saved, report, stale)
    else:
        found = FinishedSearch(
            search=form.key,
            name=form.name,
            asked=report.asked if asked is None else asked.line,
            values={} if asked is None else asked.values,
            finished_at=at_time(result.ended_at),
            source=WINDOW,
            report=report,
            design_count=len(report.designs),
            stopped=report.stopped,
            stale=stale,
        )
    chosen = window.compare_page.designs.chosen_key if is_seen and report.everything else None
    return replace(found, on_screen=is_seen, selected_design=chosen)


def _of_gaps_window(window: GapsWindow, now: OpticalState) -> SearchSnapshot:
    if window.is_running:
        window.poll()  # as in ``_of_search_window``
    finished, running, failed = [], [], []
    name, found, failure = window.windowTitle(), window.last_found, window.last_failed
    if found is not None and found.result is not None:
        finished.append(
            FinishedSearch(
                search=SEVERAL_GAPS,
                name=name,
                asked=found.asked,
                values=found.values,
                finished_at=at_time(found.ended_at),
                source=WINDOW,
                report=found.result,
                design_count=int(found.result["improved"]),
                stopped=found.result["stopped"],
                stale=design_fingerprint(now) not in (found.result["design"], found.applied),
                on_screen=window.isVisible() and window.result is found.result,
            )
        )
    if window.job_id is not None and window.under_way is not None:
        asked, status = window.under_way, window.jobs.status(window.job_id)
        running.append(RunningNow(SEVERAL_GAPS, name, asked.asked, asked.values, status))
    if failure is not None:
        when = at_time(failure.ended_at)
        failed.append(
            FailedSearch(SEVERAL_GAPS, name, failure.asked, failure.values, when, failure.failure)
        )
    return SearchSnapshot(tuple(finished), tuple(running), tuple(failed))
